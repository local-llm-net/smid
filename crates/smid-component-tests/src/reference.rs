//! Pure-Rust reference implementations used to score smid kernel output.
//!
//! These intentionally do not import from `smid-runtime` — they are the
//! "truth" against which the runtime is checked, so a regression in the
//! runtime's CPU reference doesn't silently invalidate the verifier.

/// Row-major matmul: `c[m,n] = sum_k a[m,k] * b[k,n]`. Used by the
/// synthetic L1 cases whose weights are laid out in legacy `(k, n)`
/// order. Real model weights — HuggingFace projection matrices —
/// have `(out_dim, in_dim) = (n, k)` layout; use
/// [`matmul_xwt_f32`] for those.
pub fn matmul_f32(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// `c = a @ w^T`, where `w` has the HuggingFace `(out_dim=n,
/// in_dim=k)` row-major layout. Mirrors `Engine`'s
/// `run_matmul_xwt_cpu` so the L1 verifier compares apples to apples
/// when the IR's MatMul has `b_is_weight=true`.
pub fn matmul_xwt_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * w[j * k + kk];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// Compare two output tensors with absolute + relative tolerance.
pub fn compare(
    smid: &[f32],
    reference: &[f32],
    rtol: f64,
    atol: f64,
) -> CompareResult {
    let n = smid.len().min(reference.len());
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut max_idx = 0usize;
    let mut samples: Vec<smid_storage::MismatchSample> = Vec::new();
    let eps = atol.max(1e-12);
    for i in 0..n {
        let s = smid[i] as f64;
        let r = reference[i] as f64;
        let abs = (s - r).abs();
        let rel = abs / r.abs().max(eps);
        if abs > max_abs {
            max_abs = abs;
            max_idx = i;
        }
        if rel > max_rel {
            max_rel = rel;
        }
        if abs > atol + rtol * r.abs() && samples.len() < 32 {
            samples.push(smid_storage::MismatchSample {
                index: i,
                smid: s,
                reference: r,
                abs_diff: abs,
                rel_diff: rel,
            });
        }
    }
    CompareResult {
        max_abs_error: max_abs,
        max_rel_error: max_rel,
        max_abs_index: max_idx,
        mismatched_samples: samples,
        passed: max_abs <= atol
            + rtol
                * reference
                    .iter()
                    .map(|v| (*v as f64).abs())
                    .fold(0.0f64, f64::max),
    }
}

/// Output of [`compare`].
#[derive(Debug, Clone)]
pub struct CompareResult {
    /// Max absolute difference observed.
    pub max_abs_error: f64,
    /// Max relative difference observed.
    pub max_rel_error: f64,
    /// Index at which `max_abs_error` occurred.
    pub max_abs_index: usize,
    /// Sampled mismatches, up to 32.
    pub mismatched_samples: Vec<smid_storage::MismatchSample>,
    /// True iff every element fits within tolerance.
    pub passed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_identity() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0]; // 2x2
        let id = vec![1.0f32, 0.0, 0.0, 1.0];
        let c = matmul_f32(&a, &id, 2, 2, 2);
        assert_eq!(c, a);
    }

    #[test]
    fn compare_zero_diff_passes() {
        let r = compare(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 1e-4, 1e-6);
        assert!(r.passed);
        assert_eq!(r.max_abs_error, 0.0);
    }

    #[test]
    fn compare_finds_max() {
        let r = compare(&[1.0, 2.0, 3.5], &[1.0, 2.0, 3.0], 0.0, 0.0);
        assert!(!r.passed);
        assert_eq!(r.max_abs_index, 2);
        assert!((r.max_abs_error - 0.5).abs() < 1e-9);
        assert!(!r.mismatched_samples.is_empty());
    }
}
