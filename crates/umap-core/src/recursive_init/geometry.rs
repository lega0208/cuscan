//! Host-side geometry for recursive initialization.

use super::graph::HostCsr;
use crate::dense::{self, ColMat, ColRef, gemm_nn_into, gemm_nt_into, gemm_tn};
use crate::{Result, UmapError};
use rand::RngExt;
use rand::rngs::StdRng;

/// Row-major coordinates; only rows selected by `mask` contain anchor data.
pub(crate) struct Anchor {
    pub(crate) values: Vec<f32>,
    pub(crate) mask: Vec<bool>,
    pub(crate) dimensions: usize,
}

fn zeros<T: Default + Clone>(len: usize, name: &'static str) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| UmapError::Memory(format!("cannot allocate {name}")))?;
    v.resize(len, T::default());
    Ok(v)
}

fn size(a: usize, b: usize, name: &'static str) -> Result<usize> {
    a.checked_mul(b).ok_or(UmapError::Overflow(name))
}

fn matrix_bytes(rows: usize, cols: usize) -> Result<usize> {
    let bytes = size(size(rows, cols, "geometry matrix")?, 8, "geometry matrix")?;
    if bytes > isize::MAX as usize {
        return Err(UmapError::Overflow("geometry matrix"));
    }
    Ok(bytes)
}

fn sum_bytes(parts: &[usize]) -> Result<usize> {
    parts.iter().try_fold(0usize, |a, &b| {
        a.checked_add(b)
            .ok_or(UmapError::Overflow("geometry allocations"))
    })
}

/// Peak live anchor-stage allocations, excluding caller-owned input data.
pub(crate) fn anchor_allocation_bytes(
    n: usize,
    features: usize,
    dimensions: usize,
    sample_size: usize,
) -> Result<usize> {
    let s = n.min(sample_size);
    let m = s.max(features);
    let p = s.min(features);
    let width = dimensions
        .checked_add(8)
        .ok_or(UmapError::Overflow("anchor oversamples"))?;
    let k = m.min(width);
    let retained = sum_bytes(&[
        size(s, size_of::<usize>(), "anchor sample")?,
        n,
        size(features, 8, "anchor means")?,
        matrix_bytes(m, p)?,
        matrix_bytes(p, width)?,
        matrix_bytes(m, width)?,
        matrix_bytes(p, width)?,
    ])?;
    let q = matrix_bytes(m, k)?;
    let qr_peak = sum_bytes(&[
        retained,
        matrix_bytes(m, width)?,
        dense::thin_q_bytes(m, width)?,
    ])?;
    let after_q = sum_bytes(&[retained, q, matrix_bytes(k, p)?])?;
    let svd_peak = sum_bytes(&[after_q, dense::thin_svd_bytes(k, p)?])?;
    let r = k.min(p);
    let final_peak = sum_bytes(&[
        after_q,
        matrix_bytes(k, r)?,
        matrix_bytes(p, r)?,
        size(r, 8, "SVD diagonal")?,
        matrix_bytes(m, r)?,
        size(
            size(n, dimensions, "anchor coordinates")?,
            4,
            "anchor coordinates",
        )?,
    ])?;
    Ok(qr_peak.max(svd_peak).max(final_peak))
}

/// Peak live Procrustes allocations, excluding the layout and anchor.
pub(crate) fn procrustes_allocation_bytes(d: usize) -> Result<usize> {
    let mat = matrix_bytes(d, d)?;
    let means = size(d, 16, "procrustes means")?;
    let svd_peak = sum_bytes(&[means, mat, dense::thin_svd_bytes(d, d)?])?;
    let rotation_peak = sum_bytes(&[
        means,
        mat,
        mat,
        mat,
        mat,
        mat,
        mat,
        size(d, 8, "procrustes singular values")?,
        size(d, 4, "procrustes row")?,
    ])?;
    Ok(svd_peak.max(rotation_peak))
}

fn dense_anchor_factors(
    matrix: ColRef<'_>,
    omega: ColRef<'_>,
) -> Result<(ColMat, Vec<f64>, ColMat)> {
    let (m, p, width) = (matrix.nrows(), matrix.ncols(), omega.ncols());
    let mut first = ColMat::try_zeros(m, width, "anchor first")?;
    gemm_nn_into(&mut first, matrix, omega, 1.0, false);
    let mut power = ColMat::try_zeros(p, width, "anchor power")?;
    gemm_tn(matrix, first.as_ref(), &mut power);
    let mut y = ColMat::try_zeros(m, width, "anchor power iteration")?;
    gemm_nn_into(&mut y, matrix, power.as_ref(), 1.0, false);
    let q = dense::thin_q(y)?;
    let mut b = ColMat::try_zeros(q.ncols(), p, "anchor projected matrix")?;
    gemm_tn(q.as_ref(), matrix, &mut b);
    let dense::Svd { u, s, v } = dense::thin_svd(b.as_ref())?;
    let mut projected = ColMat::try_zeros(m, u.ncols(), "anchor projected scores")?;
    gemm_nn_into(&mut projected, q.as_ref(), u.as_ref(), 1.0, false);
    Ok((projected, s, v))
}

/// Construct a sampled PCA anchor. `data` is a row-major n by features matrix.
pub(crate) fn anchor_reference(
    data: &[f32],
    n: usize,
    features: usize,
    dimensions: usize,
    sample_size: usize,
    rng: &mut StdRng,
) -> Result<Anchor> {
    if n == 0
        || features == 0
        || dimensions == 0
        || sample_size == 0
        || data.len() != size(n, features, "anchor input")?
    {
        return Err(UmapError::InvalidInput(
            "invalid recursive anchor shape".into(),
        ));
    }
    let s = n.min(sample_size);
    let mut sample = zeros::<usize>(s, "anchor sample")?;
    for (i, row) in sample.iter_mut().enumerate() {
        *row = i;
    }
    for i in s..n {
        let j = rng.random_range(0..=i);
        if j < s {
            sample[j] = i;
        }
    }
    sample.sort_unstable();
    let mut mask = zeros::<bool>(n, "anchor mask")?;
    for &row in &sample {
        mask[row] = true;
    }
    let mut means = zeros::<f64>(features, "anchor means")?;
    for &row in &sample {
        for j in 0..features {
            means[j] += f64::from(data[row * features + j]);
        }
    }
    for x in &mut means {
        *x /= s as f64;
    }
    let transposed = s < features;
    let (m, p) = if transposed {
        (features, s)
    } else {
        (s, features)
    };
    let mut matrix = ColMat::try_zeros(m, p, "centered anchor sample")?;
    for i in 0..m {
        for j in 0..p {
            let (row, col) = if transposed { (j, i) } else { (i, j) };
            matrix[(i, j)] = f64::from(data[sample[row] * features + col]) - means[col];
        }
    }
    let width = dimensions
        .checked_add(8)
        .ok_or(UmapError::Overflow("anchor oversamples"))?;
    let mut omega = ColMat::try_zeros(p, width, "anchor Gaussian matrix")?;
    let mut spare = None;
    for i in 0..p {
        for j in 0..width {
            let value = match spare.take() {
                Some(x) => x,
                None => {
                    let (x, y) = super::gaussian_pair(rng);
                    spare = Some(y);
                    x
                }
            };
            omega[(i, j)] = value;
        }
    }
    // Power iteration without intermediate normalization: Y = M(Mᵀ(MΩ)).
    let (projected, singular, v) = dense_anchor_factors(matrix.as_ref(), omega.as_ref())?;
    let rank = dimensions.min(s).min(features);
    let mut values = zeros::<f32>(
        size(n, dimensions, "anchor coordinates")?,
        "anchor coordinates",
    )?;
    for axis in 0..rank {
        // sklearn svd_flip chooses the largest-magnitude entry in the left
        // singular vector before a transpose, and the right one after it.
        let len = if transposed { s } else { m };
        let mut pivot = 0;
        for i in 1..len {
            let x = if transposed {
                v[(i, axis)]
            } else {
                projected[(i, axis)]
            };
            let best = if transposed {
                v[(pivot, axis)]
            } else {
                projected[(pivot, axis)]
            };
            if x.abs() > best.abs() {
                pivot = i;
            }
        }
        let pivot_value = if transposed {
            v[(pivot, axis)]
        } else {
            projected[(pivot, axis)]
        };
        let sign = if pivot_value < 0.0 { -1.0 } else { 1.0 };
        let sigma = singular[axis];
        for (i, &row) in sample.iter().enumerate() {
            let coordinate = if transposed {
                v[(i, axis)]
            } else {
                projected[(i, axis)]
            };
            values[row * dimensions + axis] = (sign * sigma * coordinate) as f32;
            if !values[row * dimensions + axis].is_finite() {
                return Err(UmapError::Numerical(
                    "non-finite recursive PCA score".into(),
                ));
            }
        }
        let min = sample
            .iter()
            .map(|&r| values[r * dimensions + axis])
            .fold(f32::INFINITY, f32::min);
        let mut span = 0.0f32;
        for &row in &sample {
            let x = &mut values[row * dimensions + axis];
            *x -= min;
            span = span.max(*x);
        }
        if !span.is_finite() {
            return Err(UmapError::Numerical(
                "non-finite recursive anchor span".into(),
            ));
        }
        if span == 0.0 {
            span = 1.0;
        }
        for &row in &sample {
            let x = &mut values[row * dimensions + axis];
            *x /= span;
            *x *= 10.0;
        }
    }
    for &row in &sample {
        for axis in rank..dimensions {
            values[row * dimensions + axis] = rng.random_range(0.0f32..10.0);
        }
    }
    Ok(Anchor {
        values,
        mask,
        dimensions,
    })
}

/// Average sampled members of each part, retaining a mask for empty parts.
pub(crate) fn coarse_anchor(anchor: &Anchor, labels: &[i32], parts: usize) -> Result<Anchor> {
    let d = anchor.dimensions;
    let mut sums = zeros::<f64>(size(parts, d, "coarse anchor")?, "coarse anchor sums")?;
    let mut counts = zeros::<usize>(parts, "coarse anchor counts")?;
    for (row, &label) in labels.iter().enumerate() {
        let part = label as usize;
        if anchor.mask[row] {
            counts[part] += 1;
            for j in 0..d {
                sums[part * d + j] += f64::from(anchor.values[row * d + j]);
            }
        }
    }
    let mut values = zeros::<f32>(sums.len(), "coarse anchor")?;
    let mut mask = zeros::<bool>(parts, "coarse anchor mask")?;
    for p in 0..parts {
        if counts[p] > 0 {
            mask[p] = true;
            for j in 0..d {
                values[p * d + j] = (sums[p * d + j] / counts[p] as f64) as f32;
            }
        }
    }
    Ok(Anchor {
        values,
        mask,
        dimensions: d,
    })
}

/// Fill unsampled rows and apply the depth-dependent robust scaling.
pub(crate) fn base_case(graph: &HostCsr, anchor: &Anchor, depth: usize) -> Result<Vec<f32>> {
    let n = graph.n;
    let d = anchor.dimensions;
    let mut result = zeros::<f64>(size(n, d, "base layout")?, "base layout")?;
    let mut mean = zeros::<f64>(d, "anchor mean")?;
    let count = anchor.mask.iter().filter(|&&x| x).count();
    if count == 0 {
        return Err(UmapError::InvalidInput(
            "recursive anchor has no sampled rows".into(),
        ));
    }
    for row in 0..n {
        if anchor.mask[row] {
            for (j, row_mean) in mean.iter_mut().enumerate().take(d) {
                *row_mean += f64::from(anchor.values[row * d + j]);
            }
        }
    }
    for x in &mut mean {
        *x /= count as f64;
    }
    for row in 0..n {
        if anchor.mask[row] {
            for j in 0..d {
                result[row * d + j] = f64::from(anchor.values[row * d + j]);
            }
            continue;
        }
        let mut total = 0.0;
        for edge in graph.indptr[row]..graph.indptr[row + 1] {
            let neighbor = graph.indices[edge];
            if anchor.mask[neighbor] {
                let w = f64::from(graph.weights[edge]);
                total += w;
                for j in 0..d {
                    result[row * d + j] += w * f64::from(anchor.values[neighbor * d + j]);
                }
            }
        }
        for j in 0..d {
            result[row * d + j] = if total > 0.0 {
                result[row * d + j] / total
            } else {
                mean[j]
            };
        }
    }
    let mut sorted = zeros::<f64>(n, "base quantiles")?;
    let scale = (n as f64).log10() * 3.0 * ((depth + 1) as f64).log2();
    for j in 0..d {
        let avg = (0..n).map(|i| result[i * d + j]).sum::<f64>() / n as f64;
        for i in 0..n {
            result[i * d + j] -= avg;
            sorted[i] = result[i * d + j];
        }
        sorted.sort_unstable_by(f64::total_cmp);
        let quantile = |q: f64| {
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
        };
        let spread = quantile(0.95) - quantile(0.05);
        let multiplier = scale / if spread == 0.0 { 1.0 } else { spread };
        for i in 0..n {
            result[i * d + j] *= multiplier;
        }
    }
    let mut out = zeros::<f32>(result.len(), "base layout output")?;
    for (x, y) in out.iter_mut().zip(result) {
        *x = y as f32;
    }
    if !out.iter().all(|x| x.is_finite()) {
        return Err(UmapError::Numerical(
            "non-finite recursive base layout".into(),
        ));
    }
    Ok(out)
}

/// Prolongate a coarse layout and subtract its column means.
pub(crate) fn prolongate(
    graph: &HostCsr,
    labels: &[i32],
    coarse: &[f32],
    d: usize,
) -> Result<Vec<f32>> {
    let n = graph.n;
    let mut result = zeros::<f64>(size(n, d, "prolongation")?, "prolongation")?;
    for row in 0..n {
        let mut total = 0.0;
        for edge in graph.indptr[row]..graph.indptr[row + 1] {
            let w = f64::from(graph.weights[edge]);
            total += w;
            let p = labels[graph.indices[edge]] as usize;
            for j in 0..d {
                result[row * d + j] += w * f64::from(coarse[p * d + j]);
            }
        }
        for j in 0..d {
            result[row * d + j] = 0.5
                * (if total > 0.0 {
                    result[row * d + j] / total
                } else {
                    0.0
                } + f64::from(coarse[labels[row] as usize * d + j]));
        }
    }
    let mut out = zeros::<f32>(result.len(), "prolongation output")?;
    for j in 0..d {
        let mean = (0..n).map(|i| result[i * d + j]).sum::<f64>() / n as f64;
        for i in 0..n {
            out[i * d + j] = (result[i * d + j] - mean) as f32;
        }
    }
    if !out.iter().all(|x| x.is_finite()) {
        return Err(UmapError::Numerical(
            "non-finite recursive prolongation".into(),
        ));
    }
    Ok(out)
}

/// Rotate all layout rows to align sampled rows to the anchor, without reflection.
pub(crate) fn procrustes_align(layout: &mut [f32], anchor: &Anchor) -> Result<()> {
    let d = anchor.dimensions;
    let n = anchor.mask.len();
    let count = anchor.mask.iter().filter(|&&x| x).count();
    if count == 0 {
        return Err(UmapError::InvalidInput(
            "recursive anchor has no sampled rows".into(),
        ));
    }
    let mut a_mean = zeros::<f64>(d, "procrustes anchor mean")?;
    let mut x_mean = zeros::<f64>(d, "procrustes layout mean")?;
    for i in 0..n {
        if anchor.mask[i] {
            for j in 0..d {
                a_mean[j] += f64::from(anchor.values[i * d + j]);
                x_mean[j] += f64::from(layout[i * d + j]);
            }
        }
    }
    for j in 0..d {
        a_mean[j] /= count as f64;
        x_mean[j] /= count as f64;
    }
    let mut a_norm = 0.0;
    let mut x_norm = 0.0;
    for i in 0..n {
        if anchor.mask[i] {
            for j in 0..d {
                a_norm += (f64::from(anchor.values[i * d + j]) - a_mean[j]).powi(2);
                x_norm += (f64::from(layout[i * d + j]) - x_mean[j]).powi(2);
            }
        }
    }
    if a_norm == 0.0 || x_norm == 0.0 {
        return Ok(());
    }
    let scale = (a_norm * x_norm).sqrt();
    let mut covariance = ColMat::try_zeros(d, d, "procrustes covariance")?;
    for j in 0..d {
        for k in 0..d {
            covariance[(j, k)] = {
                (0..n)
                    .filter(|&i| anchor.mask[i])
                    .map(|i| {
                        (f64::from(layout[i * d + j]) - x_mean[j])
                            * (f64::from(anchor.values[i * d + k]) - a_mean[k])
                    })
                    .sum::<f64>()
                    / scale
            };
        }
    }
    let rotation = optimal_rotation(covariance.as_ref())?;
    let mut row = zeros::<f32>(d, "procrustes row")?;
    for i in 0..n {
        for j in 0..d {
            row[j] = (0..d)
                .map(|k| f64::from(layout[i * d + k]) * rotation[(k, j)])
                .sum::<f64>() as f32;
        }
        if !row.iter().all(|x| x.is_finite()) {
            return Err(UmapError::Numerical("non-finite recursive rotation".into()));
        }
        layout[i * d..(i + 1) * d].copy_from_slice(&row);
    }
    Ok(())
}

fn optimal_rotation(c: ColRef<'_>) -> Result<ColMat> {
    let d = c.nrows();
    assert_eq!(d, c.ncols());
    let dense::Svd {
        mut u,
        s: _singular,
        v,
    } = dense::thin_svd(c)?;
    let mut rotation = ColMat::try_zeros(d, d, "procrustes rotation")?;
    gemm_nt_into(&mut rotation, u.as_ref(), v.as_ref());
    // Pivoted elimination determines the sign without changing the rotation.
    let mut work = ColMat::try_zeros(d, d, "procrustes determinant")?;
    for j in 0..d {
        work.col_mut(j).copy_from_slice(rotation.col(j));
    }
    let mut determinant = 1.0;
    for j in 0..d {
        let mut pivot = j;
        for i in j + 1..d {
            if work[(i, j)].abs() > work[(pivot, j)].abs() {
                pivot = i;
            }
        }
        if pivot != j {
            for k in j..d {
                let t = work[(j, k)];
                work[(j, k)] = work[(pivot, k)];
                work[(pivot, k)] = t;
            }
            determinant = -determinant;
        }
        let diag = work[(j, j)];
        determinant *= diag;
        if diag != 0.0 {
            for i in j + 1..d {
                let factor = work[(i, j)] / diag;
                for k in j + 1..d {
                    work[(i, k)] -= factor * work[(j, k)];
                }
            }
        }
    }
    if determinant < 0.0 {
        for i in 0..d {
            u[(i, d - 1)] = -u[(i, d - 1)];
        }
        gemm_nt_into(&mut rotation, u.as_ref(), v.as_ref());
    }
    Ok(rotation)
}

#[cfg(test)]
mod sizing_tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn anchor_matches_planted_pca() {
        for n in [3000, 8] {
            let p = 12;
            let mut data = vec![0.0f32; n * p];
            for i in 0..n {
                for k in 1..n.min(p) {
                    let score = (2.0 / n as f64).sqrt()
                        * (std::f64::consts::PI * (i as f64 + 0.5) * k as f64 / n as f64).cos();
                    let j = (k * 5) % p;
                    let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
                    data[i * p + j] =
                        (j as f64 * 0.1 + sign * 10.0 * 2.0f64.powi(1 - k as i32) * score) as f32;
                }
            }
            let mut rng = StdRng::seed_from_u64(1);
            let anchor = anchor_reference(&data, n, p, 2, n, &mut rng).unwrap();
            assert!(anchor.mask.iter().all(|&x| x));
            for axis in 0..2 {
                let scores: Vec<f64> = (0..n)
                    .map(|i| {
                        (std::f64::consts::PI * (i as f64 + 0.5) * (axis + 1) as f64 / n as f64)
                            .cos()
                    })
                    .collect();
                let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut direct: f64 = 0.0;
                let mut flipped: f64 = 0.0;
                for i in 0..n {
                    let expected = 10.0 * (scores[i] - min) / (max - min);
                    let actual = f64::from(anchor.values[i * 2 + axis]);
                    direct = direct.max((actual - expected).abs());
                    flipped = flipped.max((actual - (10.0 - expected)).abs());
                }
                assert!(
                    direct.min(flipped) < 1e-4,
                    "n={n} axis={axis}: {direct} {flipped}"
                );
            }
        }
    }

    #[test]
    fn anchor_rank_deficient_and_constant() {
        let mut rng = StdRng::seed_from_u64(42);
        let a = anchor_reference(&[3.0; 96], 32, 3, 2, 32, &mut rng).unwrap();
        assert!(a.values.iter().all(|&v| v == 0.0));
        let data: Vec<f32> = (0..32)
            .flat_map(|i| [i as f32, 2.0 * i as f32, -3.0 * i as f32])
            .collect();
        let a = anchor_reference(&data, 32, 3, 2, 13, &mut rng).unwrap();
        assert_eq!(a.mask.iter().filter(|&&x| x).count(), 13);
        for i in 0..32 {
            for axis in 0..2 {
                let x = a.values[i * 2 + axis];
                assert!(x.is_finite() && (0.0..=10.0).contains(&x));
                if !a.mask[i] {
                    assert_eq!(x, 0.0);
                }
            }
        }
        let selected: Vec<usize> = (0..32).filter(|&i| a.mask[i]).collect();
        let low = selected[0] as f32;
        let high = *selected.last().unwrap() as f32;
        for i in selected {
            let expected = 10.0 * (i as f32 - low) / (high - low);
            let actual = a.values[i * 2];
            assert!(
                (actual - expected)
                    .abs()
                    .min((actual - (10.0 - expected)).abs())
                    < 1e-4
            );
        }
    }

    #[test]
    fn anchor_svd_flip_sign_rule() {
        let data: Vec<f32> = [-4.0, -1.0, 0.0, 2.0, 3.0]
            .into_iter()
            .flat_map(|x| [x, 2.0 * x])
            .collect();
        let a = anchor_reference(&data, 5, 2, 1, 5, &mut StdRng::seed_from_u64(7)).unwrap();
        assert!(a.values[0] > a.values[4]);
    }

    #[test]
    fn procrustes_applies_covariance_rotation() {
        let input = [1.0_f32, 0.0, -1.0, 0.0, 0.0, 2.0, 0.0, -2.0, 3.0, 4.0];
        let anchor = Anchor {
            values: vec![0.0, 2.0, 0.0, -2.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            mask: vec![true, true, true, true, false],
            dimensions: 2,
        };
        // Masked rows have zero means; the positive covariance scale does not alter R.
        let covariance = ColMat::try_from_fn(2, 2, "test", |j, k| {
            (0..4)
                .map(|i| f64::from(input[2 * i + j]) * f64::from(anchor.values[2 * i + k]))
                .sum()
        })
        .unwrap();
        let rotation = optimal_rotation(covariance.as_ref()).unwrap();
        let mut layout = input;
        procrustes_align(&mut layout, &anchor).unwrap();
        for i in 0..5 {
            for j in 0..2 {
                let expected = (0..2)
                    .map(|k| f64::from(input[2 * i + k]) * rotation[(k, j)])
                    .sum::<f64>();
                assert!((f64::from(layout[2 * i + j]) - expected).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn procrustes_is_proper_and_optimal() {
        for angle in [-2.1f64, -0.3, 0.0, 0.8, 2.4] {
            let (s, c) = angle.sin_cos();
            let covariance =
                ColMat::try_from_fn(2, 2, "test", |i, j| [[c, -s], [s, c]][i][j]).unwrap();
            let r = optimal_rotation(covariance.as_ref()).unwrap();
            for i in 0..2 {
                for j in 0..2 {
                    assert!((r[(i, j)] - covariance[(i, j)]).abs() < 1e-12);
                }
            }
            assert!((r[(0, 0)] * r[(1, 1)] - r[(0, 1)] * r[(1, 0)] - 1.0).abs() < 1e-12);
        }
        for d in [3, 5] {
            for reflected in [false, true] {
                for degenerate in [false, true] {
                    let mut u = ColMat::try_zeros(d, d, "test U").unwrap();
                    let mut v = ColMat::try_zeros(d, d, "test V").unwrap();
                    for i in 0..d {
                        u[(i, i)] = 1.0;
                        v[(i, i)] = 1.0;
                    }
                    let (s, c) = 0.37f64.sin_cos();
                    u[(0, 0)] = c;
                    u[(0, 1)] = -s;
                    u[(1, 0)] = s;
                    u[(1, 1)] = c;
                    let (s, c) = (-0.61f64).sin_cos();
                    v[(1, 1)] = c;
                    v[(1, 2)] = -s;
                    v[(2, 1)] = s;
                    v[(2, 2)] = c;
                    if reflected {
                        for i in 0..d {
                            u[(i, d - 1)] = -u[(i, d - 1)];
                        }
                    }
                    let sigma: Vec<f64> = (0..d)
                        .map(|k| {
                            if degenerate && k >= d - 2 {
                                0.0
                            } else {
                                (d - k) as f64
                            }
                        })
                        .collect();
                    let cov = ColMat::try_from_fn(d, d, "test covariance", |i, j| {
                        (0..d).map(|k| u[(i, k)] * sigma[k] * v[(j, k)]).sum()
                    })
                    .unwrap();
                    let expected = ColMat::try_from_fn(d, d, "test optimum", |i, j| {
                        (0..d)
                            .map(|k| {
                                u[(i, k)]
                                    * v[(j, k)]
                                    * if reflected && k == d - 1 { -1.0 } else { 1.0 }
                            })
                            .sum()
                    })
                    .unwrap();
                    let actual = optimal_rotation(cov.as_ref()).unwrap();
                    let mut objective = 0.0;
                    let mut optimum = 0.0;
                    let mut norm = 0.0;
                    for i in 0..d {
                        for j in 0..d {
                            let dot: f64 = (0..d).map(|k| actual[(k, i)] * actual[(k, j)]).sum();
                            assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
                            if !degenerate {
                                assert!((actual[(i, j)] - expected[(i, j)]).abs() < 1e-12);
                            }
                            objective += actual[(i, j)] * cov[(i, j)];
                            optimum += expected[(i, j)] * cov[(i, j)];
                            norm += cov[(i, j)] * cov[(i, j)];
                        }
                    }
                    assert!(objective >= optimum - 1e-12 * norm.sqrt());
                    let mut work: Vec<Vec<f64>> = (0..d)
                        .map(|i| (0..d).map(|j| actual[(i, j)]).collect())
                        .collect();
                    let mut det = 1.0;
                    for j in 0..d {
                        let pivot = (j..d)
                            .max_by(|&a, &b| work[a][j].abs().total_cmp(&work[b][j].abs()))
                            .unwrap();
                        if pivot != j {
                            work.swap(pivot, j);
                            det = -det;
                        }
                        let diag = work[j][j];
                        det *= diag;
                        for i in j + 1..d {
                            let f = work[i][j] / diag;
                            for k in j + 1..d {
                                work[i][k] -= f * work[j][k];
                            }
                        }
                    }
                    assert!((det - 1.0).abs() < 1e-12);
                }
            }
        }
        let anchor = Anchor {
            values: vec![0.0, 0.0, 1.0, 0.0, 2.0, 0.0],
            mask: vec![true; 3],
            dimensions: 2,
        };
        let mut layout = vec![0.0, 0.0, 0.0, 1.0, 0.0, 2.0];
        procrustes_align(&mut layout, &anchor).unwrap();
        assert!(layout.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn geometry_stays_within_planned_peak() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for (n, p, sample) in [(80, 5, 64), (20, 30, 8)] {
            let data: Vec<f32> = (0..n * p)
                .map(|i| ((i as f64 * 0.13).sin() + (i as f64 * 0.017).cos()) as f32)
                .collect();
            let mut rng = StdRng::seed_from_u64(1);
            let (result, peak) = crate::allocation_probe::peak_during(&pool, || {
                anchor_reference(&data, n, p, 2, sample, &mut rng)
            });
            let anchor = result.unwrap();
            let bound = anchor_allocation_bytes(n, p, 2, sample).unwrap();
            assert!(peak <= bound, "anchor {n}x{p}: {peak} > {bound}");
            let mut layout: Vec<f32> = (0..n * 2).map(|i| (i as f32 * 0.13).sin()).collect();
            let (result, peak) = crate::allocation_probe::peak_during(&pool, || {
                procrustes_align(&mut layout, &anchor)
            });
            result.unwrap();
            let bound = procrustes_allocation_bytes(2).unwrap();
            assert!(peak <= bound, "procrustes: {peak} > {bound}");
        }
    }

    #[test]
    fn geometry_sizing_checks_overflow_and_both_anchor_orientations() {
        assert!(anchor_allocation_bytes(32, 9, 2, 16).unwrap() > 32 * 2 * 4);
        assert!(anchor_allocation_bytes(32, 31, 2, 8).unwrap() > 32 * 2 * 4);
        assert!(anchor_allocation_bytes(usize::MAX, 3, 2, 1).is_err());
        assert!(anchor_allocation_bytes(8, 3, usize::MAX, 4).is_err());
        assert!(procrustes_allocation_bytes(usize::MAX).is_err());
    }
}
