use super::*;
use crate::UmapError;

fn matrix(m: usize, n: usize, f: impl FnMut(usize, usize) -> f64) -> ColMat {
    ColMat::try_from_fn(m, n, "dense test", f).unwrap()
}

fn sample(i: usize, j: usize) -> f64 {
    let x = ((i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)
        ^ (j as u64 + 3).wrapping_mul(0xbf58476d1ce4e5b9))
    .wrapping_mul(0x94d049bb133111eb);
    ((x ^ (x >> 29)) % 20001) as f64 / 10000.0 - 1.0
}

fn frob(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<_> = values.collect();
    let scale = values.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    if scale == 0.0 {
        0.0
    } else {
        scale
            * values
                .iter()
                .map(|x| (x / scale).powi(2))
                .sum::<f64>()
                .sqrt()
    }
}

fn orthogonal(q: &ColMat, tol: f64) {
    for j in 0..q.ncols() {
        for k in 0..q.ncols() {
            let actual: f64 = (0..q.nrows()).map(|i| q[(i, j)] * q[(i, k)]).sum();
            let expected = if j == k { 1.0 } else { 0.0 };
            assert!(
                (actual - expected).abs() <= tol,
                "orthogonality {j},{k}: {actual}"
            );
        }
    }
}

// Independent cyclic two-sided Jacobi eigensolver, operating on row-major storage.
fn jacobi(a: &ColMat) -> (Vec<f64>, Vec<f64>) {
    let n = a.nrows();
    let scale = (0..n)
        .flat_map(|i| (0..n).map(move |j| a[(i, j)].abs()))
        .fold(0.0_f64, f64::max);
    let mut b: Vec<f64> = (0..n)
        .flat_map(|i| (0..n).map(move |j| if scale == 0.0 { 0.0 } else { a[(i, j)] / scale }))
        .collect();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let mut converged = n < 2;
    for _ in 0..100 {
        let mut largest = 0.0_f64;
        for p in 0..n {
            for q in p + 1..n {
                let off = b[p * n + q];
                largest = largest.max(off.abs());
                if off.abs() <= 1e-16 {
                    continue;
                }
                let tau = (b[q * n + q] - b[p * n + p]) / (2.0 * off);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let pp = b[p * n + p];
                let qq = b[q * n + q];
                b[p * n + p] = pp - t * off;
                b[q * n + q] = qq + t * off;
                b[p * n + q] = 0.0;
                b[q * n + p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let x = b[k * n + p];
                        let y = b[k * n + q];
                        b[k * n + p] = c * x - s * y;
                        b[p * n + k] = b[k * n + p];
                        b[k * n + q] = s * x + c * y;
                        b[q * n + k] = b[k * n + q];
                    }
                    let x = v[k * n + p];
                    let y = v[k * n + q];
                    v[k * n + p] = c * x - s * y;
                    v[k * n + q] = s * x + c * y;
                }
            }
        }
        if largest <= 1e-15 {
            converged = true;
            break;
        }
    }
    assert!(converged, "Jacobi oracle did not converge for n={n}");
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| b[i * n + i].total_cmp(&b[j * n + j]));
    let values = order.iter().map(|&i| b[i * n + i] * scale).collect();
    let mut vectors = Vec::with_capacity(n * n);
    for i in 0..n {
        for &j in &order {
            vectors.push(v[i * n + j]);
        }
    }
    (values, vectors)
}

fn eig_check(a: &ColMat, compare_oracle: bool) {
    let n = a.nrows();
    let eig = sym_eig(a.as_ref()).unwrap();
    assert_eq!(eig.values.len(), n);
    assert_eq!((eig.vectors.nrows(), eig.vectors.ncols()), (n, n));
    assert!(eig.values.windows(2).all(|x| x[0] <= x[1]));
    orthogonal(&eig.vectors, 1e-13);
    let scale = (0..n)
        .flat_map(|i| (0..n).map(move |j| a[(i, j)].abs()))
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let norm = frob((0..n).flat_map(|i| (0..n).map(move |j| a[(i, j)] / scale)));
    let residual = frob((0..n).flat_map(|i| {
        (0..n)
            .map(|j| {
                (0..n)
                    .map(|k| (a[(i, k)] / scale) * eig.vectors[(k, j)])
                    .sum::<f64>()
                    - eig.vectors[(i, j)] * (eig.values[j] / scale)
            })
            .collect::<Vec<_>>()
    }));
    assert!(
        residual <= 1e-12 * norm,
        "eigen residual {residual} norm {norm}"
    );
    if compare_oracle {
        let (expected, _) = jacobi(a);
        let spectral = expected
            .iter()
            .fold(0.0_f64, |x, y| x.max(y.abs()))
            .max(f64::MIN_POSITIVE);
        for (x, y) in eig.values.iter().zip(expected) {
            assert!(
                (x / spectral - y / spectral).abs() <= 1e-13,
                "eigenvalue {x} != {y}"
            );
        }
    }
}

fn svd_check(a: &ColMat) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let svd = thin_svd(a.as_ref()).unwrap();
    assert_eq!((svd.u.nrows(), svd.u.ncols()), (m, k));
    assert_eq!((svd.v.nrows(), svd.v.ncols()), (n, k));
    assert_eq!(svd.s.len(), k);
    assert!(svd.s.iter().all(|x| x.is_finite() && *x >= 0.0));
    assert!(svd.s.windows(2).all(|x| x[0] >= x[1]));
    orthogonal(&svd.u, 1e-12);
    orthogonal(&svd.v, 1e-12);
    let scale = (0..m)
        .flat_map(|i| (0..n).map(move |j| a[(i, j)].abs()))
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let norm = frob((0..m).flat_map(|i| (0..n).map(move |j| a[(i, j)] / scale)));
    let residual = frob((0..m).flat_map(|i| {
        (0..n)
            .map(|j| {
                a[(i, j)] / scale
                    - (0..k)
                        .map(|l| svd.u[(i, l)] * (svd.s[l] / scale) * svd.v[(j, l)])
                        .sum::<f64>()
            })
            .collect::<Vec<_>>()
    }));
    assert!(
        residual <= 1e-12 * norm,
        "SVD {m}x{n}: residual {residual}, norm {norm}"
    );
}

#[test]
fn dot_and_norm_cover_tails_offsets_and_cancellation() {
    for n in [1, 3, 7, 17, 65, 4099] {
        let mut bits = None;
        for l in 0..4 {
            for r in 0..4 {
                let mut a = vec![0.0; n + 4];
                let mut b = vec![0.0; n + 4];
                for i in 0..n {
                    a[l + i] = [1e8, -1e8, 1.0, -1.0, 1e-8, -2e-8, 0.25][i % 7];
                    b[r + i] = 1.0 + (i % 13) as f64 * 1e-4;
                }
                let (a, b) = (&a[l..l + n], &b[r..r + n]);
                let mut sum: f64 = 0.0;
                let mut correction = 0.0;
                for (&x, &y) in a.iter().zip(b) {
                    let v = x * y;
                    let t = sum + v;
                    correction += if sum.abs() >= v.abs() {
                        (sum - t) + v
                    } else {
                        (v - t) + sum
                    };
                    sum = t;
                }
                let abs = a.iter().zip(b).map(|(x, y)| (x * y).abs()).sum::<f64>();
                let d = dot(a, b);
                let norm = norm2(a);
                assert!((d - (sum + correction)).abs() <= 2e-14 * abs.max(1.0));
                let expected = a.iter().map(|x| x * x).sum::<f64>().sqrt();
                assert!((norm - expected).abs() <= 3e-14 * expected.max(1.0));
                let now = (d.to_bits(), norm.to_bits());
                if let Some(old) = bits {
                    assert_eq!(old, now);
                } else {
                    bits = Some(now);
                }
            }
        }
    }
}

#[test]
fn subnormal_scale_and_qr_reflectors() {
    let tiny = f64::from_bits(1);
    assert_eq!(scale_pow(tiny, 1074), 1.0);
    assert_eq!(scale_pow(1.0, -1074), tiny);
    assert_eq!(scale_pow(2.5_f64.next_up(), -1074).to_bits(), 3);
    let a = matrix(4, 2, |i, j| match (i, j) {
        (0, 0) => 1.0,
        (1 | 2, 1) => tiny,
        _ => 0.0,
    });
    let q = thin_q(a).unwrap();
    assert!((norm2(q.col(1)) - 1.0).abs() < 1e-14);
    assert!((q[(1, 1)].abs() - 2.0_f64.sqrt().recip()).abs() < 1e-14);
    assert!((q[(2, 1)].abs() - 2.0_f64.sqrt().recip()).abs() < 1e-14);
}

#[test]
fn norm_scales_extremes() {
    for x in [1e-200, 1e200] {
        let actual = norm2(&[x, x]);
        assert!((actual / x - 2.0_f64.sqrt()).abs() < 1e-14);
    }
    assert!((norm2(&[1e200, 1e-200]) / 1e200 - 1.0).abs() < 1e-14);
    assert_eq!(norm2(&[0.0, 0.0]), 0.0);
}

#[test]
fn dot_scaled_matches_dot_of_scaled_copies() {
    for e in [-600, 600] {
        let a: Vec<_> = (0..257).map(|i| sample(i, 0) * 2.0_f64.powi(e)).collect();
        let b: Vec<_> = (0..257).map(|i| sample(i, 1) * 2.0_f64.powi(-e)).collect();
        let (sa, sb) = (2.0_f64.powi(-e), 2.0_f64.powi(e));
        let aa: Vec<_> = a.iter().map(|x| x * sa).collect();
        let bb: Vec<_> = b.iter().map(|x| x * sb).collect();
        assert_eq!(dot_scaled(&a, -e, &b, e).to_bits(), dot(&aa, &bb).to_bits());
    }
}

#[test]
fn products_match_scalar_reference() {
    let a = matrix(35, 19, |i, j| (i as f64 - j as f64) / 7.0);
    let b = matrix(23, 19, |i, j| (i + j) as f64 / 11.0);
    let mut out = ColMat::try_zeros(35, 23, "test").unwrap();
    gemm_nt_into(&mut out, a.as_ref(), b.as_ref());
    for i in 0..35 {
        for j in 0..23 {
            let x: f64 = (0..19).map(|k| a[(i, k)] * b[(j, k)]).sum();
            assert!((out[(i, j)] - x).abs() < 1e-10);
        }
    }
    let a = matrix(19, 7, sample);
    let b = matrix(19, 5, |i, j| sample(i, j + 8));
    let mut out = ColMat::try_zeros(7, 5, "test").unwrap();
    gemm_tn(a.as_ref(), b.as_ref(), &mut out);
    for i in 0..7 {
        for j in 0..5 {
            let x: f64 = (0..19).map(|k| a[(k, i)] * b[(k, j)]).sum();
            assert!((out[(i, j)] - x).abs() < 1e-12);
        }
    }
    let a = matrix(7, 19, sample);
    let b = matrix(19, 5, |i, j| sample(i, j + 3));
    let mut out = matrix(7, 5, |_, _| 2.0);
    gemm_nn_into(&mut out, a.as_ref(), b.as_ref(), 0.5, true);
    for i in 0..7 {
        for j in 0..5 {
            let x: f64 = (0..19).map(|k| a[(i, k)] * b[(k, j)]).sum();
            assert!((out[(i, j)] - (2.0 + 0.5 * x)).abs() < 1e-12);
        }
    }
    let old: Vec<_> = (0..5).flat_map(|j| out.col(j).to_vec()).collect();
    gemm_nn_into(&mut out, a.as_ref(), b.as_ref(), 0.5, true);
    for j in 0..5 {
        for i in 0..7 {
            assert!((out[(i, j)] - (2.0 * old[j * 7 + i] - 2.0)).abs() < 1e-12);
        }
    }
    let a = matrix(3, 0, |_, _| unreachable!());
    let b = matrix(0, 2, |_, _| unreachable!());
    let mut out = matrix(3, 2, |_, _| 9.0);
    gemm_nn_into(&mut out, a.as_ref(), b.as_ref(), 1.0, false);
    assert!((0..2).all(|j| out.col(j).iter().all(|x| *x == 0.0)));
}

#[test]
fn storage_views_and_in_place_growth_preserve_values() {
    let mut a = ColMat::try_with_capacity(3, 5, "test").unwrap();
    let b = matrix(3, 3, |i, j| (10 * j + i) as f64);
    a.try_append_columns(b.as_ref().columns(1..3), "test")
        .unwrap();
    assert_eq!(a.ncols(), 2);
    assert_eq!(a.col(0), &[10.0, 11.0, 12.0]);
    assert_eq!(a.as_ref().leading(1).col(0), a.col(0));
    a.try_reserve_columns(8, "test").unwrap();
    a.try_reshape_zeroed(2, 2, "test").unwrap();
    for j in 0..2 {
        for i in 0..2 {
            a[(i, j)] = (10 * j + i + 1) as f64;
        }
    }
    a.try_grow_square_preserving(4, "test").unwrap();
    for j in 0..4 {
        for i in 0..4 {
            assert_eq!(
                a[(i, j)],
                if i < 2 && j < 2 {
                    (10 * j + i + 1) as f64
                } else {
                    0.0
                }
            );
        }
    }
}

#[test]
fn kernels_are_bit_stable_across_calls() {
    let a = matrix(35, 19, sample);
    let b = matrix(19, 7, |i, j| sample(i, j + 5));
    let mut first = ColMat::try_zeros(35, 7, "test").unwrap();
    let mut second = ColMat::try_zeros(35, 7, "test").unwrap();
    gemm_nn_into(&mut first, a.as_ref(), b.as_ref(), 0.75, false);
    gemm_nn_into(&mut second, a.as_ref(), b.as_ref(), 0.75, false);
    for j in 0..7 {
        for i in 0..35 {
            assert_eq!(first[(i, j)].to_bits(), second[(i, j)].to_bits());
        }
    }
    let c = matrix(35, 9, |i, j| sample(i, j + 9));
    let mut first = ColMat::try_zeros(19, 9, "test").unwrap();
    let mut second = ColMat::try_zeros(19, 9, "test").unwrap();
    gemm_tn(a.as_ref(), c.as_ref(), &mut first);
    gemm_tn(a.as_ref(), c.as_ref(), &mut second);
    for j in 0..9 {
        for i in 0..19 {
            assert_eq!(first[(i, j)].to_bits(), second[(i, j)].to_bits());
        }
    }
    let mut first = ColMat::try_zeros(35, 35, "test").unwrap();
    let mut second = ColMat::try_zeros(35, 35, "test").unwrap();
    gemm_nt_into(&mut first, a.as_ref(), a.as_ref());
    gemm_nt_into(&mut second, a.as_ref(), a.as_ref());
    for j in 0..35 {
        for i in 0..35 {
            assert_eq!(first[(i, j)].to_bits(), second[(i, j)].to_bits());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn multiversion_kernels_match_baseline_bitwise() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for n in [1, 3, 7, 8, 19, 127, 128, 129, 4099] {
        let a: Vec<_> = (0..n).map(|i| sample(i, 2)).collect();
        let b: Vec<_> = (0..n).map(|i| sample(i, 7)).collect();
        let scalar = dot_scalar(&a, &b);
        // SAFETY: this test is gated by runtime AVX2 feature detection.
        let simd = unsafe { dot_avx2(&a, &b) };
        assert_eq!(simd.to_bits(), scalar.to_bits(), "dot length {n}");
    }

    let a = matrix(37, 19, sample);
    let b = matrix(37, 11, |i, j| sample(i + 3, j + 5));
    let mut scalar = ColMat::try_zeros(19, 11, "test").unwrap();
    let mut simd = ColMat::try_zeros(19, 11, "test").unwrap();
    gemm_tn(a.as_ref(), b.as_ref(), &mut scalar);
    for j in 0..b.ncols() {
        for i in 0..a.ncols() {
            // SAFETY: this test is gated by runtime AVX2 feature detection.
            simd[(i, j)] = unsafe { dot_avx2(a.col(i), b.col(j)) };
        }
    }
    for (x, y) in scalar.data.iter().zip(&simd.data) {
        assert_eq!(x.to_bits(), y.to_bits(), "gemm_tn");
    }

    let a = matrix(37, 19, sample);
    let b = matrix(19, 11, |i, j| sample(i + 4, j + 1));
    for accumulate in [false, true] {
        let mut scalar = matrix(37, 11, |i, j| if accumulate { sample(i, j) } else { 0.0 });
        let mut simd = ColMat {
            rows: scalar.rows,
            cols: scalar.cols,
            data: scalar.data.clone(),
        };
        gemm_nn_scalar(&mut scalar, a.as_ref(), b.as_ref(), 0.375);
        // SAFETY: this test is gated by runtime AVX2 feature detection.
        unsafe { gemm_nn_avx2(&mut simd, a.as_ref(), b.as_ref(), 0.375) };
        for (x, y) in scalar.data.iter().zip(&simd.data) {
            assert_eq!(x.to_bits(), y.to_bits(), "gemm_nn accumulate={accumulate}");
        }
    }
}

#[test]
fn sym_eig_reconstructs_and_is_orthonormal() {
    for n in [0, 1, 2, 3, 17, 64, 202] {
        let a = matrix(n, n, |i, j| sample(i.min(j), i.max(j)));
        eig_check(&a, true);
    }
}

#[test]
fn sym_eig_clusters_multiplicity_and_scale() {
    for case in 0..4 {
        for scale in [1.0, 2.0_f64.powi(-500), 2.0_f64.powi(500)] {
            let n = if case == 3 { 64 } else { 8 };
            let a = matrix(n, n, |i, j| {
                scale
                    * match case {
                        0 => {
                            if i == j {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        1 => (if i == j { 1.0 } else { 0.0 }) + 1.0 / n as f64,
                        2 => {
                            if i == j {
                                1.0 + if i < 4 { 0.0 } else { 1e-9 }
                            } else {
                                0.0
                            }
                        }
                        _ => {
                            if i == j {
                                2.0
                            } else if (i + 1) % n == j || (j + 1) % n == i {
                                -1.0
                            } else {
                                0.0
                            }
                        }
                    }
            });
            eig_check(&a, true);
            let eigen = sym_eig(a.as_ref()).unwrap();
            let (values, oracle) = jacobi(&a);
            let mut start = 0;
            while start < n {
                let mut end = start + 1;
                while end < n && (values[end] / scale - values[end - 1] / scale).abs() < 1e-8 {
                    end += 1;
                }
                let gap_left = if start > 0 {
                    (values[start] / scale - values[start - 1] / scale).abs()
                } else {
                    f64::INFINITY
                };
                let gap_right = if end < n {
                    (values[end] / scale - values[end - 1] / scale).abs()
                } else {
                    f64::INFINITY
                };
                let gap = gap_left.min(gap_right);
                if gap.is_finite() {
                    let residual = frob((start..end).flat_map(|j| {
                        (0..n)
                            .map(|i| {
                                oracle[i * n + j]
                                    - (start..end)
                                        .map(|k| {
                                            eigen.vectors[(i, k)]
                                                * (0..n)
                                                    .map(|r| {
                                                        eigen.vectors[(r, k)] * oracle[r * n + j]
                                                    })
                                                    .sum::<f64>()
                                        })
                                        .sum::<f64>()
                            })
                            .collect::<Vec<_>>()
                    }));
                    assert!(
                        residual <= 1e-10 / gap,
                        "cluster residual {residual}, gap {gap}"
                    );
                }
                start = end;
            }
        }
    }
}

#[test]
fn sym_eig_reads_lower_triangle_and_rejects_non_finite() {
    let a = matrix(3, 3, |i, j| {
        if i < j {
            1000.0
        } else if i == j {
            i as f64 + 2.0
        } else {
            0.25
        }
    });
    let b = matrix(3, 3, |i, j| if i < j { a[(j, i)] } else { a[(i, j)] });
    let x = sym_eig(a.as_ref()).unwrap();
    let y = sym_eig(b.as_ref()).unwrap();
    for (x, y) in x.values.iter().zip(y.values) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let a = matrix(2, 2, |i, j| if i == 1 && j == 0 { bad } else { 0.0 });
        assert!(matches!(sym_eig(a.as_ref()), Err(UmapError::Numerical(_))));
    }
}

#[test]
fn thin_svd_reconstructs_both_orientations() {
    for (m, n) in [
        (1, 1),
        (1, 5),
        (5, 1),
        (5, 3),
        (3, 5),
        (10, 8),
        (8, 10),
        (24, 784),
        (784, 24),
        (100, 100),
    ] {
        for condition in [1.0_f64, 1e6, 1e12] {
            let k = m.min(n);
            // Orthonormal DCT columns give prescribed singular values without forming normal equations.
            let a = matrix(m, n, |i, j| {
                (0..k)
                    .map(|t| {
                        let d = condition.powf(-(t as f64) / (k.saturating_sub(1).max(1) as f64));
                        let u = if t == 0 {
                            1.0 / (m as f64).sqrt()
                        } else {
                            (2.0 / m as f64).sqrt()
                                * (std::f64::consts::PI * (i as f64 + 0.5) * t as f64 / m as f64)
                                    .cos()
                        };
                        let v = if t == 0 {
                            1.0 / (n as f64).sqrt()
                        } else {
                            (2.0 / n as f64).sqrt()
                                * (std::f64::consts::PI * (j as f64 + 0.5) * t as f64 / n as f64)
                                    .cos()
                        };
                        d * u * v
                    })
                    .sum()
            });
            svd_check(&a);
        }
    }
}

#[test]
fn thin_svd_near_rank_deficient() {
    for case in 0..3 {
        let a = matrix(5, 5, |i, j| match case {
            0 => (i + 1) as f64 * (j + 1) as f64,
            1 => {
                if j == 4 {
                    sample(i, 0)
                } else {
                    sample(i, j)
                }
            }
            _ => {
                if i == j {
                    0.8
                } else {
                    -0.2
                }
            }
        });
        svd_check(&a);
        let s = thin_svd(a.as_ref()).unwrap();
        let norm = frob((0..5).flat_map(|i| (0..5).map(|j| a[(i, j)]).collect::<Vec<_>>()));
        assert!(s.s[4] <= 1e-14 * norm);
        if case == 2 {
            for v in [&s.u, &s.v] {
                let x = (0..5).map(|i| v[(i, 4)]).sum::<f64>().abs() / 5.0_f64.sqrt();
                assert!(x >= 1.0 - 1e-12);
            }
        }
    }
}

#[test]
fn thin_svd_exact_zero_completion() {
    for (m, n, kind) in [(4, 3, 0), (3, 4, 0), (4, 3, 1), (3, 4, 1), (4, 3, 2)] {
        let a = matrix(m, n, |i, j| {
            let (r, c) = if m >= n { (i, j) } else { (j, i) };
            if c != 0 {
                0.0
            } else if kind == 1 && r == 1 {
                3.0
            } else if kind == 2 {
                1.0
            } else {
                0.0
            }
        });
        svd_check(&a);
        let x = thin_svd(a.as_ref()).unwrap();
        let y = thin_svd(a.as_ref()).unwrap();
        assert!(
            x.s.iter()
                .skip(if kind == 0 { 0 } else { 1 })
                .all(|s| *s == 0.0)
        );
        for (p, q) in [(&x.u, &y.u), (&x.v, &y.v)] {
            for j in 0..p.ncols() {
                for i in 0..p.nrows() {
                    assert_eq!(p[(i, j)].to_bits(), q[(i, j)].to_bits());
                }
            }
        }
        let basis = if m >= n { &x.u } else { &x.v };
        if kind == 0 {
            for j in 0..basis.ncols() {
                for i in 0..basis.nrows() {
                    assert_eq!(basis[(i, j)], if i == j { 1.0 } else { 0.0 });
                }
            }
        }
        if kind == 1 {
            for (j, axis) in [(1, 0), (2, 2)] {
                for i in 0..basis.nrows() {
                    assert_eq!(basis[(i, j)], if i == axis { 1.0 } else { 0.0 });
                }
            }
        }
        if kind == 2 {
            let mut columns = vec![vec![0.5; 4]];
            for j in 1..3 {
                let mut best = vec![];
                let mut best_norm = -1.0_f64;
                for axis in 0..4 {
                    let mut candidate = vec![0.0; 4];
                    candidate[axis] = 1.0;
                    for q in &columns {
                        let d: f64 = candidate.iter().zip(q).map(|(x, y)| x * y).sum();
                        for i in 0..4 {
                            candidate[i] -= d * q[i];
                        }
                    }
                    let norm = candidate.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if norm > best_norm {
                        best_norm = norm;
                        best = candidate;
                    }
                }
                for x in &mut best {
                    *x /= best_norm;
                }
                for i in 0..4 {
                    assert!((basis[(i, j)] - best[i]).abs() < 1e-15);
                }
                columns.push(best);
            }
        }
    }
}

#[test]
fn thin_svd_in_sweep_rank_loss() {
    for case in 0..2 {
        let a = matrix(3, 3, |i, j| {
            if case == 0 {
                match (i, j) {
                    (0, 0) | (0, 1) | (1, 2) => 1.0,
                    (1, 1) => 2.0_f64.powi(-1060),
                    _ => 0.0,
                }
            } else {
                match (i, j) {
                    (0, 0) | (0, 1) | (1, 0) | (1, 1) | (2, 2) => 1.0,
                    _ => 0.0,
                }
            }
        });
        svd_check(&a);
    }
}

#[test]
fn thin_svd_mixed_column_scales() {
    for transpose in [false, true] {
        for reverse in [false, true] {
            let a = matrix(2, 2, |i, j| {
                let (i, mut j) = if transpose { (j, i) } else { (i, j) };
                if reverse {
                    j = 1 - j;
                }
                if j == 0 {
                    if i == 0 { 1.0 } else { 0.0 }
                } else {
                    2.0_f64.powi(-600)
                }
            });
            svd_check(&a);
            let s = thin_svd(a.as_ref()).unwrap();
            assert_eq!(s.s, vec![1.0, 0.0]);
            for exponent in [-40, 40] {
                let a = matrix(2, 2, |i, j| {
                    let (i, mut j) = if transpose { (j, i) } else { (i, j) };
                    if reverse {
                        j = 1 - j;
                    }
                    if j == 0 {
                        if i == 0 { 1.0 } else { 0.0 }
                    } else {
                        2.0_f64.powi(exponent) * if i == 0 { 0.7 } else { (1.0_f64 - 0.49).sqrt() }
                    }
                });
                svd_check(&a);
            }
        }
    }
}

#[test]
fn thin_svd_extreme_scale_and_non_finite() {
    for e in [-1000, 1000] {
        let value = 2.0_f64.powi(e);
        let a = matrix(1, 1, |_, _| value);
        let s = thin_svd(a.as_ref()).unwrap();
        assert_eq!(s.s[0], value);
        assert_eq!(s.u[(0, 0)], 1.0);
        assert_eq!(s.v[(0, 0)], 1.0);
    }
    for scale in [1e-150, 1e150, 2.0_f64.powi(-1000), 2.0_f64.powi(1000)] {
        let a = matrix(5, 3, |i, j| sample(i, j) * scale);
        svd_check(&a);
    }
    let a = matrix(4, 4, |_, _| f64::MAX / 2.0);
    assert!(matches!(thin_svd(a.as_ref()), Err(UmapError::Numerical(_))));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let a = matrix(2, 2, |i, j| if i == 0 && j == 1 { bad } else { 0.0 });
        assert!(matches!(thin_svd(a.as_ref()), Err(UmapError::Numerical(_))));
    }
}

#[test]
fn thin_q_spans_and_is_orthonormal() {
    for (m, n) in [(16384, 10), (50, 50), (5, 9), (1, 1), (1, 3)] {
        let a = matrix(m, n, sample);
        let q = thin_q(matrix(m, n, sample)).unwrap();
        orthogonal(&q, 1e-13);
        let mut coeff = vec![0.0; q.ncols() * n];
        for j in 0..n {
            for k in 0..q.ncols() {
                coeff[j * q.ncols() + k] = (0..m).map(|i| q[(i, k)] * a[(i, j)]).sum();
            }
        }
        let norm = frob((0..n).flat_map(|j| a.col(j).iter().copied()));
        let residual = frob((0..n).flat_map(|j| {
            (0..m)
                .map(|i| {
                    a[(i, j)]
                        - (0..q.ncols())
                            .map(|k| q[(i, k)] * coeff[j * q.ncols() + k])
                            .sum::<f64>()
                })
                .collect::<Vec<_>>()
        }));
        assert!(residual <= 1e-12 * norm, "QR {m}x{n}: {residual}/{norm}");
    }
}

#[test]
fn thin_q_rank_deficient_and_non_finite() {
    for case in 0..2 {
        let a = matrix(9, 5, |i, j| if case == 0 { 0.0 } else { sample(i, j % 2) });
        let q = thin_q(a).unwrap();
        orthogonal(&q, 1e-13);
    }
    let a = matrix(2, 2, |i, j| if i == 1 && j == 1 { f64::NAN } else { 0.0 });
    assert!(matches!(thin_q(a), Err(UmapError::Numerical(_))));
}

#[test]
fn factorizations_stay_within_planned_workspace() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for n in [0, 1, 5, 24] {
        let a = matrix(n, n, |i, j| sample(i.min(j), i.max(j)));
        let (result, peak) = crate::allocation_probe::peak_during(&pool, || sym_eig(a.as_ref()));
        result.unwrap();
        let bound = sym_eig_bytes(n).unwrap();
        assert!(peak <= bound, "eig {n}: peak {peak}, bound {bound}");
    }
    for (m, n) in [(1, 1), (5, 3), (3, 5), (24, 40), (40, 24)] {
        let a = matrix(m, n, sample);
        let (result, peak) = crate::allocation_probe::peak_during(&pool, || thin_svd(a.as_ref()));
        result.unwrap();
        let bound = thin_svd_bytes(m, n).unwrap();
        assert!(peak <= bound, "svd {m}x{n}: peak {peak}, bound {bound}");
        let input = matrix(m, n, sample);
        let (result, peak) = crate::allocation_probe::peak_during(&pool, || thin_q(input));
        result.unwrap();
        let bound = thin_q_bytes(m, n).unwrap();
        assert!(peak <= bound, "qr {m}x{n}: peak {peak}, bound {bound}");
    }
}

#[test]
fn workspace_sizing_checks_overflow() {
    assert!(sym_eig_bytes(usize::MAX).is_err());
    assert!(thin_svd_bytes(usize::MAX, 2).is_err());
    assert!(thin_svd_bytes(2, usize::MAX).is_err());
    assert!(thin_q_bytes(usize::MAX, 2).is_err());
}
