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

// ---------------------------------------------------------------------------
// Per-op reference implementations, re-implemented from the engine spec
// (engine.rs:1495-1978) WITHOUT importing smid-runtime. Each mirrors the
// engine's CPU fallback bit-for-bit so the L1 verifier can localise a
// fused-megakernel regression to a single op at L1 (today the CPU path
// is the reference, so these pass on CPU; the signal is GPU divergence).
// ---------------------------------------------------------------------------

/// RMSNorm reference. Mirrors `Engine::run_rms_norm_cpu` (engine.rs:1705):
/// per row of width `norm_size`, `out = x / sqrt(mean(x^2) + 1e-5)`,
/// then element-wise `* gamma` if provided. Beta unused (Llama has no
/// beta; hook for future LayerNorm).
pub fn rms_norm_f32(x: &[f32], norm_size: usize, gamma: Option<&[f32]>) -> Vec<f32> {
    rms_norm_f32_with_epsilon(x, norm_size, gamma, 1e-5)
}

/// RMSNorm reference with an explicit model epsilon.
pub fn rms_norm_f32_with_epsilon(
    x: &[f32],
    norm_size: usize,
    gamma: Option<&[f32]>,
    epsilon: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    for row in out.chunks_exact_mut(norm_size) {
        let sum_sq: f32 = row.iter().map(|v| v * v).sum();
        let rms = (sum_sq / norm_size as f32 + epsilon).sqrt();
        let inv_rms = 1.0 / rms;
        for value in row.iter_mut() {
            *value *= inv_rms;
        }
        if let Some(g) = gamma {
            for (value, scale) in row.iter_mut().zip(g) {
                *value *= scale;
            }
        }
    }
    out
}

/// RoPE reference, HuggingFace Llama split-half convention. Mirrors
/// `Engine::run_rope_cpu` (engine.rs:1791): for each head's
/// `(head_dim,)` slice, rotate `(x[j], x[j + head_dim/2])` for
/// `j in 0..head_dim/2` by `pos * freq` where
/// `freq = 1 / theta^(2j / head_dim)`.
pub fn rope_f32(x: &[f32], head_dim: usize, pos: u32, rope_theta: f32) -> Vec<f32> {
    rope_linear_f32(x, head_dim, pos, rope_theta, 1.0)
}

/// Split-half RoPE with uniform inverse-frequency interpolation.
pub fn rope_linear_f32(
    x: &[f32],
    head_dim: usize,
    pos: u32,
    rope_theta: f32,
    factor: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = head_dim / 2;
    let n = out.len();
    for head_start in (0..n).step_by(head_dim) {
        if head_start + head_dim > n {
            break;
        }
        for j in 0..half {
            let freq = 1.0 / (factor * rope_theta.powf((2 * j) as f32 / head_dim as f32));
            let cos = (pos as f32 * freq).cos();
            let sin = (pos as f32 * freq).sin();
            let x0 = out[head_start + j];
            let x1 = out[head_start + half + j];
            out[head_start + j] = x0 * cos - x1 * sin;
            out[head_start + half + j] = x1 * cos + x0 * sin;
        }
    }
    out
}

/// Split-half RoPE with one static inverse-frequency divisor per pair.
pub fn rope_pair_factors_f32(
    x: &[f32],
    head_dim: usize,
    pos: u32,
    rope_theta: f32,
    factors: &[f32],
) -> Vec<f32> {
    assert_eq!(factors.len(), head_dim / 2);
    let mut out = x.to_vec();
    let half = head_dim / 2;
    let n = out.len();
    for head_start in (0..n).step_by(head_dim) {
        if head_start + head_dim > n {
            break;
        }
        for (j, factor) in factors.iter().copied().enumerate() {
            let freq = 1.0 / (factor * rope_theta.powf((2 * j) as f32 / head_dim as f32));
            let cos = (pos as f32 * freq).cos();
            let sin = (pos as f32 * freq).sin();
            let x0 = out[head_start + j];
            let x1 = out[head_start + half + j];
            out[head_start + j] = x0 * cos - x1 * sin;
            out[head_start + half + j] = x1 * cos + x0 * sin;
        }
    }
    out
}

/// Unary elementwise reference. Mirrors `Engine::run_elementwise_unary_cpu`
/// (engine.rs:1748). SiLU = `x / (1 + e^-x)`; GELU = tanh-approx; ReLU;
/// Rsqrt = `1 / sqrt(x)`.
pub fn elementwise_unary_f32(a: &[f32], expr: &smid_ir::ops::ElementwiseExpr) -> Vec<f32> {
    a.iter()
        .map(|&v| match expr {
            smid_ir::ops::ElementwiseExpr::Silu => v / (1.0 + (-v).exp()),
            smid_ir::ops::ElementwiseExpr::Gelu => {
                let cdf = 0.5 * (1.0 + (0.797_884_6 * (v + 0.044_715 * v * v * v)).tanh());
                v * cdf
            }
            smid_ir::ops::ElementwiseExpr::Relu => {
                if v > 0.0 {
                    v
                } else {
                    0.0
                }
            }
            smid_ir::ops::ElementwiseExpr::Rsqrt => 1.0 / v.sqrt(),
            smid_ir::ops::ElementwiseExpr::Scale(scale) => v * scale,
            smid_ir::ops::ElementwiseExpr::SoftCap(cap) => cap * (v / cap).tanh(),
            _ => v,
        })
        .collect()
}

/// Binary elementwise reference. Mirrors `Engine::run_elementwise_cpu`
/// (engine.rs:1732). Add / Mul over the min-length prefix.
pub fn elementwise_binary_f32(
    a: &[f32],
    b: &[f32],
    expr: &smid_ir::ops::ElementwiseExpr,
) -> Vec<f32> {
    let n = a.len().min(b.len());
    let mut out = vec![0.0f32; n];
    match expr {
        smid_ir::ops::ElementwiseExpr::Add => {
            for i in 0..n {
                out[i] = a[i] + b[i];
            }
        }
        smid_ir::ops::ElementwiseExpr::Mul => {
            for i in 0..n {
                out[i] = a[i] * b[i];
            }
        }
        _ => out.copy_from_slice(&a[..n]),
    }
    out
}

/// Softmax reference over the last dim. Mirrors `Engine::run_softmax_cpu`
/// (engine.rs:1666): row-wise max-subtract + exp + normalise when
/// `nelem % dim == 0`, else full-tensor softmax.
pub fn softmax_f32(x: &[f32], dim: usize, nelem: usize) -> Vec<f32> {
    let mut out = x.to_vec();
    if dim == 0 || nelem % dim != 0 {
        let max_val = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = x.iter().map(|v| (v - max_val).exp()).sum();
        let inv_sum = 1.0 / sum;
        for o in &mut out {
            *o = ((*o - max_val).exp()) * inv_sum;
        }
    } else {
        let rows = nelem / dim;
        for row in 0..rows {
            let off = row * dim;
            let max_val = out[off..off + dim]
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = out[off..off + dim]
                .iter()
                .map(|v| (v - max_val).exp())
                .sum();
            let inv_sum = 1.0 / sum;
            for value in &mut out[off..off + dim] {
                *value = ((*value - max_val).exp()) * inv_sum;
            }
        }
    }
    out
}

/// One layer's KV history for the attention reference (mirrors
/// `engine::LayerCache`).
#[derive(Default, Clone)]
pub struct RefKvLayer {
    /// Concatenated K tensors, length `step_count * num_kv_heads * head_dim`.
    pub k: Vec<f32>,
    /// Concatenated V tensors, same shape as `k`.
    pub v: Vec<f32>,
    /// Number of steps already stored.
    pub step_count: u32,
}

/// Score policy for the attention reference.
#[derive(Debug, Clone, Copy)]
pub struct RefAttentionPolicy {
    /// Multiplicative scale applied to each Q/K dot product.
    pub score_scale: f32,
    /// Symmetric tanh cap applied after score scaling; zero disables it.
    pub score_softcap: f32,
}

/// Single-step attention with KV cache. Mirrors
/// `Engine::run_attention_with_cache` (engine.rs:1896): append `k_now`
/// / `v_now` to the layer, then for each Q head compute
/// `softmax(Q_h · K_hist^T / sqrt(d)) · V_hist` with GQA broadcasting
/// (`group = num_heads / num_kv_heads`; Q head `h` uses KV head
/// `h / group`).
pub fn attention_step(
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_now: &[f32],
    k_now: &[f32],
    v_now: &[f32],
    layer: &mut RefKvLayer,
) -> Vec<f32> {
    attention_step_with_policy(
        num_heads,
        num_kv_heads,
        head_dim,
        q_now,
        k_now,
        v_now,
        layer,
        RefAttentionPolicy {
            score_scale: 1.0 / (head_dim as f32).sqrt(),
            score_softcap: 0.0,
        },
    )
}

/// Single-step attention with an explicit checkpoint-defined score policy.
#[allow(clippy::too_many_arguments)]
pub fn attention_step_with_policy(
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_now: &[f32],
    k_now: &[f32],
    v_now: &[f32],
    layer: &mut RefKvLayer,
    policy: RefAttentionPolicy,
) -> Vec<f32> {
    layer.k.extend_from_slice(k_now);
    layer.v.extend_from_slice(v_now);
    layer.step_count += 1;
    let seq_len = layer.step_count as usize;
    let kv_per_step = num_kv_heads * head_dim;
    let group = num_heads / num_kv_heads.max(1);
    let mut out = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let kv_h = h / group.max(1);
        let q_off = h * head_dim;
        let mut scores = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let k_off = t * kv_per_step + kv_h * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_now[q_off + d] * layer.k[k_off + d];
            }
            let mut score = dot * policy.score_scale;
            if policy.score_softcap > 0.0 {
                score = policy.score_softcap * (score / policy.score_softcap).tanh();
            }
            scores.push(score);
        }
        let mut max_s = f32::NEG_INFINITY;
        for &s in &scores {
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv_sum = 1.0 / sum;
        for s in &mut scores {
            *s *= inv_sum;
        }
        let out_off = h * head_dim;
        for (t, &weight) in scores.iter().enumerate() {
            let v_off = t * kv_per_step + kv_h * head_dim;
            for d in 0..head_dim {
                out[out_off + d] += weight * layer.v[v_off + d];
            }
        }
    }
    out
}

// --- bf16 helpers --------------------------------------------------------

/// f32 → bf16 bit pattern, round-to-nearest-even. Re-implemented from
/// `smid_runtime::dtype::f32_to_bf16_bits` so the L1 bf16-weight /
/// tensor-core references match the engine's CPU bf16 simulation
/// bit-for-bit without importing smid-runtime.
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN — canonicalise to a quiet bf16 NaN.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}

/// Inverse of [`f32_to_bf16_bits`]: bf16 bit pattern → f32 (zero-extend
/// the mantissa).
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// `C = A @ W^T` with W rounded to bf16 first (f32 activations, f32
/// accumulator). Mirrors `Engine::run_matmul_xwt_bf16w_cpu`
/// (engine.rs:1609) — the CPU simulation of the bf16-weight GPU kernel.
pub fn matmul_xwt_bf16w_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let w_bf = bf16_bits_to_f32(f32_to_bf16_bits(w[ni * k + ki]));
                acc += a[mi * k + ki] * w_bf;
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

/// `C = A @ W^T` with BOTH A and W rounded to bf16 per fma, accumulated
/// in f32. Mirrors `Engine::run_matmul_xwt_bf16ab_cpu` (engine.rs:1639)
/// — the CPU simulation of the tensor-core (WMMA) kernel which consumes
/// bf16 fragments for both inputs.
pub fn matmul_xwt_bf16ab_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let a_bf = bf16_bits_to_f32(f32_to_bf16_bits(a[mi * k + ki]));
                let w_bf = bf16_bits_to_f32(f32_to_bf16_bits(w[ni * k + ki]));
                acc += a_bf * w_bf;
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

/// Compare two output tensors with absolute + relative tolerance.
pub fn compare(smid: &[f32], reference: &[f32], rtol: f64, atol: f64) -> CompareResult {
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
        passed: max_abs
            <= atol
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
