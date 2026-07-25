//! Tensor dtype conversions used by the GPU dispatch path.
//!
//! At rest in the `.smid` binary, every weight is stored as f32 (the
//! IR has used `DType::F32` since the engine started running on real
//! buffers). For the bf16-weight GPU path we re-encode each f32
//! weight as a packed bf16 (u16) buffer at engine-build time and ship
//! it to the device once. This module owns the host-side conversion.
//!
//! Inverse direction (bf16 → f32) lives in the kernels: the
//! `emit_matmul_bf16weight_kernel` body calls `__bfloat162float`
//! inline. There's no host-side bf16→f32 because the engine never
//! reads bf16 buffers back into Rust state.

/// Convert one f32 to bf16 stored as `u16` (the bit pattern of the
/// top 16 bits of the f32, with round-to-nearest-even on the discarded
/// mantissa bits — same convention `torch.tensor.to(torch.bfloat16)`
/// uses).
///
/// NaNs are preserved (any non-finite payload maps to a bf16 NaN);
/// infinities pass through; subnormal f32 values that round below the
/// bf16 minimum become signed zero. The round-to-nearest-even avoids
/// the bias that simple truncation (`bits >> 16`) introduces against
/// the small positive weights that dominate modern transformer
/// distributions.
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN — top 16 bits with the quiet bit set so the bf16 is a
        // canonical qNaN (we don't carry the original payload).
        return ((bits >> 16) as u16) | 0x0040;
    }
    // Round half to even on the bottom 16 bits before truncation.
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}

/// Convert a slice of f32 to a packed bf16 (`Vec<u16>`) buffer using
/// `f32_to_bf16_bits` element-wise. The result is what
/// `compile_cuda_with_weights` will ship to the device for the bf16
/// matmul kernel.
pub fn f32_slice_to_bf16(src: &[f32]) -> Vec<u16> {
    src.iter().copied().map(f32_to_bf16_bits).collect()
}

/// Inverse of `f32_to_bf16_bits`. Pure host implementation kept here
/// so unit tests can round-trip values without a GPU.
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_preserves_exactly_representable_values() {
        // Powers of two and zero are exactly representable in bf16.
        for x in [0.0_f32, 1.0, -1.0, 2.0, 0.5, 0.25, 65536.0, -0.125] {
            let b = f32_to_bf16_bits(x);
            assert_eq!(bf16_bits_to_f32(b), x, "roundtrip {x}");
        }
    }

    #[test]
    fn roundtrip_within_bf16_precision_for_typical_weights() {
        // Weights in Llama-family checkpoints distribute around 0
        // with stdev ~0.02 and max abs ~10. bf16 has ~3 sig digits
        // (~1/256 relative precision). Pick values in that band.
        for x in [0.03_f32, -0.07, 0.123, -1.7, 6.2] {
            let b = f32_to_bf16_bits(x);
            let r = bf16_bits_to_f32(b);
            let rel = ((r - x) / x).abs();
            assert!(
                rel < 4e-3,
                "value {x} round-tripped to {r}, rel error {rel}"
            );
        }
    }

    #[test]
    fn nan_maps_to_nan() {
        let b = f32_to_bf16_bits(f32::NAN);
        assert!(bf16_bits_to_f32(b).is_nan());
    }

    #[test]
    fn infinity_passes_through() {
        assert_eq!(
            bf16_bits_to_f32(f32_to_bf16_bits(f32::INFINITY)),
            f32::INFINITY
        );
        assert_eq!(
            bf16_bits_to_f32(f32_to_bf16_bits(f32::NEG_INFINITY)),
            f32::NEG_INFINITY
        );
    }

    #[test]
    fn round_to_nearest_even_breaks_truncation_bias() {
        // Pick an f32 whose discarded mantissa is *exactly* half: the
        // bottom 16 bits = 0x8000. Truncation rounds down; r-t-n-e
        // rounds to even — so the result depends on the LSB of the
        // top 16 bits.
        //
        // 1.0 in f32: 0x3f80_0000. Add 0x8000 → 0x3f80_8000. Top 16
        // are 0x3f80 (even LSB). RTNE goes down to 0x3f80 → 1.0.
        let half_above_one = f32::from_bits(0x3f80_8000);
        let b = f32_to_bf16_bits(half_above_one);
        assert_eq!(b, 0x3f80, "rtne to even should keep 0x3f80");

        // 1.0 + 1 ULP (in bf16 land): top 16 = 0x3f81 (odd LSB).
        // Adding 0x8000 → 0x3f81_8000. RTNE goes up to 0x3f82.
        let half_above_one_plus_ulp = f32::from_bits(0x3f81_8000);
        let b = f32_to_bf16_bits(half_above_one_plus_ulp);
        assert_eq!(b, 0x3f82, "rtne to even should round up to 0x3f82");
    }

    #[test]
    fn slice_helper_matches_elementwise() {
        let src = [1.0_f32, -2.5, 0.125, 6.0, -0.03];
        let packed = f32_slice_to_bf16(&src);
        for (i, &x) in src.iter().enumerate() {
            assert_eq!(packed[i], f32_to_bf16_bits(x));
        }
    }
}
