//! Private, deterministic host dense linear algebra.
use crate::{Result, UmapError};
use std::ops::{Index, IndexMut, Range};

fn checked_len(rows: usize, cols: usize, element: usize, name: &'static str) -> Result<usize> {
    let len = rows.checked_mul(cols).ok_or(UmapError::Overflow(name))?;
    let bytes = len.checked_mul(element).ok_or(UmapError::Overflow(name))?;
    if bytes > isize::MAX as usize {
        return Err(UmapError::Capacity(format!(
            "{name} allocation requires {bytes} bytes"
        )));
    }
    Ok(len)
}

fn zeros<T: Default + Clone>(len: usize, name: &'static str) -> Result<Vec<T>> {
    checked_len(len, 1, size_of::<T>(), name)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| UmapError::Memory(format!("{name}: {e}")))?;
    v.resize(len, T::default());
    Ok(v)
}

pub(crate) struct ColMat {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}
#[derive(Clone, Copy)]
pub(crate) struct ColRef<'a> {
    rows: usize,
    cols: usize,
    data: &'a [f64],
}

impl ColMat {
    pub(crate) fn try_zeros(rows: usize, cols: usize, name: &'static str) -> Result<Self> {
        let len = checked_len(rows, cols, size_of::<f64>(), name)?;
        Ok(Self {
            rows,
            cols,
            data: zeros(len, name)?,
        })
    }
    pub(crate) fn try_from_fn(
        rows: usize,
        cols: usize,
        name: &'static str,
        mut f: impl FnMut(usize, usize) -> f64,
    ) -> Result<Self> {
        let mut a = Self::try_zeros(rows, cols, name)?;
        for j in 0..cols {
            for i in 0..rows {
                a[(i, j)] = f(i, j);
            }
        }
        Ok(a)
    }
    pub(crate) fn try_with_capacity(
        rows: usize,
        max_cols: usize,
        name: &'static str,
    ) -> Result<Self> {
        let len = checked_len(rows, max_cols, size_of::<f64>(), name)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|e| UmapError::Memory(format!("{name}: {e}")))?;
        Ok(Self {
            rows,
            cols: 0,
            data,
        })
    }
    pub(crate) fn nrows(&self) -> usize {
        self.rows
    }
    pub(crate) fn ncols(&self) -> usize {
        self.cols
    }
    pub(crate) fn col(&self, j: usize) -> &[f64] {
        assert!(j < self.cols);
        &self.data[j * self.rows..(j + 1) * self.rows]
    }
    pub(crate) fn col_mut(&mut self, j: usize) -> &mut [f64] {
        assert!(j < self.cols);
        &mut self.data[j * self.rows..(j + 1) * self.rows]
    }
    pub(crate) fn as_ref(&self) -> ColRef<'_> {
        ColRef {
            rows: self.rows,
            cols: self.cols,
            data: &self.data,
        }
    }
    pub(crate) fn try_reserve_columns(
        &mut self,
        total_cols: usize,
        name: &'static str,
    ) -> Result<()> {
        let len = checked_len(self.rows, total_cols, size_of::<f64>(), name)?;
        if len > self.data.capacity() {
            self.data
                .try_reserve_exact(len - self.data.len())
                .map_err(|e| UmapError::Memory(format!("{name}: {e}")))?;
        }
        Ok(())
    }
    pub(crate) fn try_append_columns(&mut self, src: ColRef<'_>, name: &'static str) -> Result<()> {
        assert_eq!(self.rows, src.rows);
        let cols = self
            .cols
            .checked_add(src.cols)
            .ok_or(UmapError::Overflow(name))?;
        self.try_reserve_columns(cols, name)?;
        self.data.extend_from_slice(src.data);
        self.cols = cols;
        Ok(())
    }
    pub(crate) fn try_reshape_zeroed(
        &mut self,
        rows: usize,
        cols: usize,
        name: &'static str,
    ) -> Result<()> {
        let len = checked_len(rows, cols, size_of::<f64>(), name)?;
        if len > self.data.capacity() {
            self.data
                .try_reserve_exact(len - self.data.len())
                .map_err(|e| UmapError::Memory(format!("{name}: {e}")))?;
        }
        self.data.resize(len, 0.0);
        self.data.fill(0.0);
        self.rows = rows;
        self.cols = cols;
        Ok(())
    }
    pub(crate) fn try_grow_square_preserving(
        &mut self,
        n: usize,
        name: &'static str,
    ) -> Result<()> {
        assert_eq!(self.rows, self.cols);
        assert!(n >= self.rows);
        let old = self.rows;
        let len = checked_len(n, n, size_of::<f64>(), name)?;
        if len > self.data.capacity() {
            self.data
                .try_reserve_exact(len - self.data.len())
                .map_err(|e| UmapError::Memory(format!("{name}: {e}")))?;
        }
        self.data.resize(len, 0.0);
        for j in (0..old).rev() {
            for i in (0..old).rev() {
                self.data[j * n + i] = self.data[j * old + i];
            }
        }
        for j in 0..n {
            for i in 0..n {
                if i >= old || j >= old {
                    self.data[j * n + i] = 0.0;
                }
            }
        }
        self.rows = n;
        self.cols = n;
        Ok(())
    }
}
impl Index<(usize, usize)> for ColMat {
    type Output = f64;
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        assert!(i < self.rows && j < self.cols);
        &self.data[j * self.rows + i]
    }
}
impl IndexMut<(usize, usize)> for ColMat {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        assert!(i < self.rows && j < self.cols);
        &mut self.data[j * self.rows + i]
    }
}
impl<'a> ColRef<'a> {
    pub(crate) fn nrows(self) -> usize {
        self.rows
    }
    pub(crate) fn ncols(self) -> usize {
        self.cols
    }
    pub(crate) fn col(self, j: usize) -> &'a [f64] {
        assert!(j < self.cols);
        &self.data[j * self.rows..(j + 1) * self.rows]
    }
    pub(crate) fn leading(self, count: usize) -> Self {
        self.columns(0..count)
    }
    pub(crate) fn columns(self, range: Range<usize>) -> Self {
        assert!(range.start <= range.end && range.end <= self.cols);
        Self {
            rows: self.rows,
            cols: range.end - range.start,
            data: &self.data[range.start * self.rows..range.end * self.rows],
        }
    }
}

// A binary tree over consecutive 128-element blocks, with a fixed eight-lane tree inside each block.
fn reduction(n: usize, f: &impl Fn(usize) -> f64) -> f64 {
    fn blocks(first: usize, count: usize, n: usize, f: &impl Fn(usize) -> f64) -> f64 {
        if count == 0 {
            return 0.0;
        }
        if count == 1 {
            let mut x = [0.0; 8];
            for i in first * 128..n.min((first + 1) * 128) {
                x[i % 8] += f(i);
            }
            return ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
        }
        let left = count.next_power_of_two() / 2;
        blocks(first, left, n, f) + blocks(first + left, count - left, n, f)
    }
    blocks(0, n.div_ceil(128), n, f)
}
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        // SAFETY: runtime feature detection proves AVX2 is available.
        return unsafe { dot_avx2(a, b) };
    }
    dot_scalar(a, b)
}
fn dot_scalar(a: &[f64], b: &[f64]) -> f64 {
    reduction(a.len(), &|i| a[i] * b[i])
}

#[cfg(target_arch = "x86_64")]
fn avx2_available() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(a: &[f64], b: &[f64]) -> f64 {
    #[target_feature(enable = "avx2")]
    unsafe fn block(a: &[f64], b: &[f64], first: usize, end: usize) -> f64 {
        use std::arch::x86_64::*;
        let mut even = _mm256_setzero_pd();
        let mut odd = _mm256_setzero_pd();
        let mut i = first;
        while i + 8 <= end {
            let x0 = unsafe { _mm256_loadu_pd(a.as_ptr().add(i)) };
            let y0 = unsafe { _mm256_loadu_pd(b.as_ptr().add(i)) };
            let x1 = unsafe { _mm256_loadu_pd(a.as_ptr().add(i + 4)) };
            let y1 = unsafe { _mm256_loadu_pd(b.as_ptr().add(i + 4)) };
            even = _mm256_add_pd(even, _mm256_mul_pd(x0, y0));
            odd = _mm256_add_pd(odd, _mm256_mul_pd(x1, y1));
            i += 8;
        }
        let mut lanes = [0.0; 8];
        unsafe {
            _mm256_storeu_pd(lanes.as_mut_ptr(), even);
            _mm256_storeu_pd(lanes.as_mut_ptr().add(4), odd);
        }
        for p in i..end {
            lanes[p % 8] += a[p] * b[p];
        }
        ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
    }
    fn blocks(a: &[f64], b: &[f64], first: usize, count: usize) -> f64 {
        if count == 0 {
            return 0.0;
        }
        if count == 1 {
            let start = first * 128;
            // SAFETY: dot_avx2 is only entered after AVX2 runtime detection.
            return unsafe { block(a, b, start, a.len().min(start + 128)) };
        }
        let left = count.next_power_of_two() / 2;
        blocks(a, b, first, left) + blocks(a, b, first + left, count - left)
    }
    blocks(a, b, 0, a.len().div_ceil(128))
}
fn dot_scaled(a: &[f64], ea: i32, b: &[f64], eb: i32) -> f64 {
    assert_eq!(a.len(), b.len());
    reduction(a.len(), &|i| scale_pow(a[i], ea) * scale_pow(b[i], eb))
}
fn scale_pow(x: f64, e: i32) -> f64 {
    debug_assert!((-1074..=1074).contains(&e));
    if e > 1023 {
        // Only upscale in two steps; a downscale must round at most once.
        return (x * f64::from_bits(2046 << 52)) * scale_pow(1.0, e - 1023);
    }
    let factor = if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << (e + 1074))
    };
    x * factor
}
fn exponent(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e != 0 {
        e - 1023
    } else {
        (63 - (bits & ((1u64 << 52) - 1)).leading_zeros() as i32) - 1074
    }
}
pub(crate) fn norm2(a: &[f64]) -> f64 {
    let sum = dot(a, a);
    if !(sum == 0.0 || sum.is_subnormal() || sum.is_infinite()) {
        return sum.sqrt();
    }
    let max = a.iter().fold(0.0_f64, |x, &v| x.max(v.abs()));
    if max > 0.0 && max.is_finite() {
        let e = exponent(max);
        return scale_pow(
            reduction(a.len(), &|i| {
                let v = scale_pow(a[i], -e);
                v * v
            })
            .sqrt(),
            e,
        );
    }
    sum.sqrt()
}
pub(crate) fn gemm_tn(a: ColRef<'_>, b: ColRef<'_>, out: &mut ColMat) {
    assert_eq!(a.rows, b.rows);
    assert_eq!((out.rows, out.cols), (a.cols, b.cols));
    for j in 0..b.cols {
        for i in 0..a.cols {
            out[(i, j)] = dot(a.col(i), b.col(j));
        }
    }
}
pub(crate) fn gemm_nn_into(
    out: &mut ColMat,
    a: ColRef<'_>,
    b: ColRef<'_>,
    alpha: f64,
    accumulate: bool,
) {
    assert_eq!(a.cols, b.rows);
    assert_eq!((out.rows, out.cols), (a.rows, b.cols));
    if !accumulate {
        out.data.fill(0.0);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        // SAFETY: runtime feature detection proves AVX2 is available.
        unsafe { gemm_nn_avx2(out, a, b, alpha) };
        return;
    }
    gemm_nn_scalar(out, a, b, alpha);
}
fn gemm_nn_scalar(out: &mut ColMat, a: ColRef<'_>, b: ColRef<'_>, alpha: f64) {
    for j in 0..b.cols {
        for k in 0..a.cols {
            let x = alpha * b.col(j)[k];
            for i in 0..a.rows {
                out[(i, j)] += a.col(k)[i] * x;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_nn_avx2(out: &mut ColMat, a: ColRef<'_>, b: ColRef<'_>, alpha: f64) {
    use std::arch::x86_64::*;
    for j in 0..b.cols {
        for k in 0..a.cols {
            let x = alpha * b.col(j)[k];
            let xv = _mm256_set1_pd(x);
            let mut i = 0;
            while i + 4 <= a.rows {
                let av = unsafe { _mm256_loadu_pd(a.col(k).as_ptr().add(i)) };
                let ov = unsafe { _mm256_loadu_pd(out.col(j).as_ptr().add(i)) };
                let product = _mm256_mul_pd(av, xv);
                let sum = _mm256_add_pd(ov, product);
                unsafe { _mm256_storeu_pd(out.col_mut(j).as_mut_ptr().add(i), sum) };
                i += 4;
            }
            for i in i..a.rows {
                out[(i, j)] += a.col(k)[i] * x;
            }
        }
    }
}
pub(crate) fn gemm_nt_into(out: &mut ColMat, a: ColRef<'_>, b: ColRef<'_>) {
    assert_eq!(a.cols, b.cols);
    assert_eq!((out.rows, out.cols), (a.rows, b.rows));
    out.data.fill(0.0);
    for j in 0..b.rows {
        for k in 0..a.cols {
            let x = b.col(k)[j];
            for i in 0..a.rows {
                out[(i, j)] += a.col(k)[i] * x;
            }
        }
    }
}
fn finite_max(a: ColRef<'_>) -> Result<f64> {
    let mut max = 0.0_f64;
    for &x in a.data {
        if !x.is_finite() {
            return Err(UmapError::Numerical("non-finite dense input".into()));
        }
        max = max.max(x.abs());
    }
    Ok(max)
}
fn bytes_sum(parts: &[usize], name: &'static str) -> Result<usize> {
    let mut total = 0usize;
    for &p in parts {
        total = total.checked_add(p).ok_or(UmapError::Overflow(name))?;
    }
    if total > isize::MAX as usize {
        return Err(UmapError::Capacity(format!(
            "{name} requires {total} bytes"
        )));
    }
    Ok(total)
}
fn bytes(rows: usize, cols: usize, element: usize, name: &'static str) -> Result<usize> {
    checked_len(rows, cols, element, name)?
        .checked_mul(element)
        .ok_or(UmapError::Overflow(name))
}
pub(crate) fn sym_eig_bytes(n: usize) -> Result<usize> {
    let name = "symmetric eigensolver workspace";
    bytes_sum(&[bytes(n, n, 8, name)?, bytes(n, 2, 8, name)?], name)
}
pub(crate) fn thin_svd_bytes(m: usize, n: usize) -> Result<usize> {
    let name = "SVD workspace";
    let l = m.max(n);
    let s = m.min(n);
    bytes_sum(
        &[
            bytes(l, s, 8, name)?,
            bytes(s, s, 8, name)?,
            bytes(s, 1, 8, name)?,
            bytes(l, 1, 8, name)?,
            bytes(s, 1, size_of::<usize>(), name)?,
        ],
        name,
    )
}
pub(crate) fn thin_q_bytes(m: usize, w: usize) -> Result<usize> {
    let name = "QR workspace";
    let k = m.min(w);
    bytes_sum(
        &[
            bytes(m, k, 8, name)?,
            bytes(k, 1, 8, name)?,
            bytes(w, 1, 8, name)?,
        ],
        name,
    )
}

pub(crate) struct SymEig {
    pub(crate) values: Vec<f64>,
    pub(crate) vectors: ColMat,
}
pub(crate) struct Svd {
    pub(crate) u: ColMat,
    pub(crate) s: Vec<f64>,
    pub(crate) v: ColMat,
}

/// Symmetric EISPACK/JAMA tred2 followed by tql2. Only the lower triangle is used.
pub(crate) fn sym_eig(a: ColRef<'_>) -> Result<SymEig> {
    assert_eq!(a.rows, a.cols);
    let n = a.rows;
    let mut max = 0.0_f64;
    for j in 0..n {
        for i in j..n {
            let value = a.col(j)[i];
            if !value.is_finite() {
                return Err(UmapError::Numerical("non-finite dense input".into()));
            }
            max = max.max(value.abs());
        }
    }
    let exp = if max == 0.0 { 0 } else { exponent(max) };
    let mut z = ColMat::try_from_fn(n, n, "eigenvectors", |i, j| {
        scale_pow(if i >= j { a.col(j)[i] } else { a.col(i)[j] }, -exp)
    })?;
    let mut d = zeros::<f64>(n, "eigenvalues")?;
    let mut e = zeros::<f64>(n, "eigen workspace")?;
    if n == 0 {
        return Ok(SymEig {
            values: d,
            vectors: z,
        });
    }
    for j in 0..n {
        d[j] = z[(n - 1, j)];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for &x in &d[..i] {
            scale += x.abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = z[(i - 1, j)];
                z[(i, j)] = 0.0;
                z[(j, i)] = 0.0;
            }
        } else {
            for x in &mut d[..i] {
                *x /= scale;
                h += *x * *x;
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                f = d[j];
                z[(j, i)] = f;
                g = e[j] + z[(j, j)] * f;
                for k in j + 1..i {
                    g += z[(k, j)] * d[k];
                    e[k] += z[(k, j)] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    z[(k, j)] -= f * e[k] + g * d[k];
                }
                d[j] = z[(i - 1, j)];
                z[(i, j)] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n - 1 {
        z[(n - 1, i)] = z[(i, i)];
        z[(i, i)] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = z[(k, i + 1)] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += z[(k, i + 1)] * z[(k, j)];
                }
                for k in 0..=i {
                    z[(k, j)] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            z[(k, i + 1)] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = z[(n - 1, j)];
        z[(n - 1, j)] = 0.0;
    }
    z[(n - 1, n - 1)] = 1.0;
    e[0] = 0.0;
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut shift = 0.0;
    let mut tst = 0.0_f64;
    for l in 0..n {
        tst = tst.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n && e[m].abs() > f64::EPSILON * tst {
            m += 1;
        }
        if m > l {
            let mut iterations = 0;
            loop {
                if iterations == 60 {
                    return Err(UmapError::Numerical(
                        "symmetric tridiagonal QL did not converge".into(),
                    ));
                }
                iterations += 1;
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for x in &mut d[l + 2..] {
                    *x -= h;
                }
                shift += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = 1.0;
                let el1 = e[l + 1];
                let mut s = 0.0;
                for i in (l..m).rev() {
                    let c3 = c2;
                    c2 = c;
                    let s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for k in 0..n {
                        h = z[(k, i + 1)];
                        z[(k, i + 1)] = s * z[(k, i)] + c * h;
                        z[(k, i)] = c * z[(k, i)] - s * h;
                    }
                    if i == l {
                        p = -s * s2 * c3 * el1 * e[l] / dl1;
                    }
                }
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= f64::EPSILON * tst {
                    break;
                }
            }
        }
        d[l] += shift;
        e[l] = 0.0;
    }
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if d[j] < d[k] {
                k = j;
            }
        }
        if k != i {
            d.swap(i, k);
            for r in 0..n {
                let x = z[(r, i)];
                z[(r, i)] = z[(r, k)];
                z[(r, k)] = x;
            }
        }
    }
    for x in &mut d {
        *x = scale_pow(*x, exp);
        if !x.is_finite() {
            return Err(UmapError::Numerical(
                "eigenvalue exceeds the f64 range".into(),
            ));
        }
    }
    Ok(SymEig {
        values: d,
        vectors: z,
    })
}

fn swap_columns(a: &mut ColMat, p: usize, q: usize) {
    for i in 0..a.rows {
        a.data.swap(p * a.rows + i, q * a.rows + i);
    }
}

fn project_basis(scratch: &mut [f64], basis: &ColMat, accepted: usize, index: usize) {
    scratch.fill(0.0);
    scratch[index] = 1.0;
    for _ in 0..2 {
        for j in 0..accepted {
            let coeff = dot(scratch, basis.col(j));
            for (x, &v) in scratch.iter_mut().zip(basis.col(j)) {
                *x -= coeff * v;
            }
        }
    }
}

/// Thin one-sided Jacobi SVD. Subnormal inputs have format-limited relative accuracy.
pub(crate) fn thin_svd(a: ColRef<'_>) -> Result<Svd> {
    let max = finite_max(a)?;
    let m = a.rows;
    let n = a.cols;
    let l = m.max(n);
    let k = m.min(n);
    let exp = if max == 0.0 { 0 } else { exponent(max) };
    let mut w = ColMat::try_from_fn(l, k, "SVD long factor", |i, j| {
        scale_pow(if m >= n { a.col(j)[i] } else { a.col(i)[j] }, -exp)
    })?;
    let mut jmat = ColMat::try_from_fn(
        k,
        k,
        "SVD short factor",
        |i, j| if i == j { 1.0 } else { 0.0 },
    )?;
    let mut norms = zeros::<f64>(k, "SVD singular values")?;
    let mut perm = zeros::<usize>(k, "SVD permutation")?;
    let mut scratch = zeros::<f64>(l, "SVD completion")?;
    let eta = f64::EPSILON * norm2(&w.data);
    let mut converged = k < 2;
    for _ in 0..60 {
        if converged {
            break;
        }
        let mut changed = false;
        for p in 0..k {
            for q in p + 1..k {
                let mut np = norm2(w.col(p));
                let mut nq = norm2(w.col(q));
                if np > 0.0 && np <= eta {
                    w.col_mut(p).fill(0.0);
                    np = 0.0;
                    changed = true;
                }
                if nq > 0.0 && nq <= eta {
                    w.col_mut(q).fill(0.0);
                    nq = 0.0;
                    changed = true;
                }
                if np == 0.0 || nq == 0.0 {
                    continue;
                }
                let ep = exponent(w.col(p).iter().fold(0.0_f64, |a, &x| a.max(x.abs())));
                let eq = exponent(w.col(q).iter().fold(0.0_f64, |a, &x| a.max(x.abs())));
                let rho = dot_scaled(w.col(p), -ep, w.col(q), -eq)
                    / (scale_pow(np, -ep) * scale_pow(nq, -eq));
                if rho.abs() <= 64.0 * f64::EPSILON {
                    continue;
                }
                let ratio = nq / np;
                let zeta = (ratio - 1.0 / ratio) / (2.0 * rho);
                let t = if zeta < 0.0 { -1.0 } else { 1.0 } / (zeta.abs() + zeta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                for i in 0..l {
                    let x = w[(i, p)];
                    let y = w[(i, q)];
                    w[(i, p)] = c * x - s * y;
                    w[(i, q)] = s * x + c * y;
                }
                for i in 0..k {
                    let x = jmat[(i, p)];
                    let y = jmat[(i, q)];
                    jmat[(i, p)] = c * x - s * y;
                    jmat[(i, q)] = s * x + c * y;
                }
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(UmapError::Numerical(
            "one-sided Jacobi SVD did not converge".into(),
        ));
    }
    for i in 0..k {
        norms[i] = norm2(w.col(i));
        perm[i] = i;
    }
    for i in 0..k {
        let mut best = i;
        for j in i + 1..k {
            if norms[j] > norms[best] || (norms[j] == norms[best] && perm[j] < perm[best]) {
                best = j;
            }
        }
        if best != i {
            norms.swap(i, best);
            perm.swap(i, best);
            swap_columns(&mut w, i, best);
            swap_columns(&mut jmat, i, best);
        }
    }
    for j in 0..k {
        let nu = norms[j];
        if nu > 0.0 {
            for x in w.col_mut(j) {
                *x /= nu;
            }
        } else {
            let mut best = 0;
            let mut best_norm = -1.0;
            for i in 0..l {
                project_basis(&mut scratch, &w, j, i);
                let value = norm2(&scratch);
                if value > best_norm {
                    best_norm = value;
                    best = i;
                }
            }
            project_basis(&mut scratch, &w, j, best);
            for i in 0..l {
                w[(i, j)] = scratch[i] / best_norm;
            }
        }
        norms[j] = scale_pow(nu, exp);
        if !norms[j].is_finite() {
            return Err(UmapError::Numerical(
                "singular value exceeds the f64 range".into(),
            ));
        }
    }
    if m >= n {
        Ok(Svd {
            u: w,
            s: norms,
            v: jmat,
        })
    } else {
        Ok(Svd {
            u: jmat,
            s: norms,
            v: w,
        })
    }
}

/// Householder QR, consuming the input and producing the thin orthogonal factor.
pub(crate) fn thin_q(mut y: ColMat) -> Result<ColMat> {
    let max = finite_max(y.as_ref())?;
    let m = y.rows;
    let w = y.cols;
    let k = m.min(w);
    let exp = if max == 0.0 { 0 } else { exponent(max) };
    for x in &mut y.data {
        *x = scale_pow(*x, -exp);
    }
    let mut tau = zeros::<f64>(k, "QR reflectors")?;
    let mut q = ColMat::try_zeros(m, k, "QR factor")?;
    let mut work = zeros::<f64>(w, "QR workspace")?;
    for j in 0..k {
        let tail = norm2(&y.col(j)[j + 1..]);
        if tail == 0.0 {
            continue;
        }
        // Keep the reflector calculation normal even after near-rank loss.
        let local_exp = exponent(y[(j, j)].abs().max(tail));
        if local_exp < -969 {
            for x in &mut y.col_mut(j)[j..] {
                *x = scale_pow(*x, -local_exp);
            }
        }
        let len = norm2(&y.col(j)[j..]);
        let alpha = y[(j, j)];
        let beta = if alpha >= 0.0 { -len } else { len };
        tau[j] = (beta - alpha) / beta;
        let denom = alpha - beta;
        for i in j + 1..m {
            y[(i, j)] /= denom;
        }
        y[(j, j)] = if local_exp < -969 {
            scale_pow(beta, local_exp)
        } else {
            beta
        };
        for col in j + 1..w {
            let mut v = y[(j, col)];
            for i in j + 1..m {
                v += y[(i, j)] * y[(i, col)];
            }
            work[col] = tau[j] * v;
            y[(j, col)] -= work[col];
            for i in j + 1..m {
                let reflector = y[(i, j)];
                y[(i, col)] -= reflector * work[col];
            }
        }
    }
    for i in 0..k {
        q[(i, i)] = 1.0;
    }
    for j in (0..k).rev() {
        if tau[j] != 0.0 {
            for col in 0..k {
                let mut v = q[(j, col)];
                for i in j + 1..m {
                    v += y[(i, j)] * q[(i, col)];
                }
                v *= tau[j];
                q[(j, col)] -= v;
                for i in j + 1..m {
                    q[(i, col)] -= y[(i, j)] * v;
                }
            }
        }
    }
    Ok(q)
}

#[cfg(test)]
#[path = "dense_tests.rs"]
mod tests;
