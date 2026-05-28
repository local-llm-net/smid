//! CPU-aware weight layout: repacking for cache-tile-friendly access.
//!
//! Different ISAs prefer different memory layouts for the B (weight) matrix:
//!
//! - **AMX**: 16×64 tile-major layout (rows of tiles, each tile is 16×64).
//! - **AVX-512**: 16×16 block-row-major (cache-line aligned, 64-byte blocks).
//! - **SVE2**: 4×VL block layout (width varies by vector length).
//!
//! Phase 3: repack weights at compile time so the kernel can read them
//! sequentially without strided access.

use crate::target::{CpuArch, CpuTarget};

/// Repacked weight layout descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightLayout {
    /// Target architecture this layout is for.
    pub arch: CpuArch,
    /// Block size along the K dimension (rows of B).
    pub block_k: u32,
    /// Block size along the N dimension (cols of B).
    pub block_n: u32,
    /// Number of K blocks.
    pub num_blocks_k: u32,
    /// Number of N blocks.
    pub num_blocks_n: u32,
    /// Whether the layout requires zero-padding to block size.
    pub needs_padding: bool,
}

/// Compute the preferred weight layout for a target and matrix shape.
///
/// `rows` = K, `cols` = N (B matrix is K×N).
pub fn preferred_layout(target: &CpuTarget, rows: u32, cols: u32) -> WeightLayout {
    match target.arch {
        CpuArch::X86Amx => {
            // AMX tiles are 16×64 (BF16) or 16×64 (INT8 with 4x factor).
            let tile_k = target
                .capabilities
                .amx
                .as_ref()
                .map(|a| a.tile_rows)
                .unwrap_or(16);
            let tile_n = target
                .capabilities
                .amx
                .as_ref()
                .map(|a| a.tile_cols)
                .unwrap_or(64);
            WeightLayout {
                arch: CpuArch::X86Amx,
                block_k: tile_k,
                block_n: tile_n,
                num_blocks_k: (rows + tile_k - 1) / tile_k,
                num_blocks_n: (cols + tile_n - 1) / tile_n,
                needs_padding: rows % tile_k != 0 || cols % tile_n != 0,
            }
        }
        CpuArch::X86Avx512 => {
            // AVX-512: cache-line friendly 16×16 blocks (64 bytes per row).
            let vector_width = target
                .capabilities
                .avx512
                .as_ref()
                .map(|a| a.vector_width_bits)
                .unwrap_or(512);
            let elements_per_vec = vector_width / 16; // BF16 = 16 bits
            let block_n = elements_per_vec.max(16);
            let block_k = 16;
            WeightLayout {
                arch: CpuArch::X86Avx512,
                block_k,
                block_n,
                num_blocks_k: (rows + block_k - 1) / block_k,
                num_blocks_n: (cols + block_n - 1) / block_n,
                needs_padding: rows % block_k != 0 || cols % block_n != 0,
            }
        }
        CpuArch::ArmSve2 => {
            // SVE2: block size matches vector length (typically 256 bits = 16 BF16).
            let width = target
                .capabilities
                .sve2
                .as_ref()
                .map(|s| s.width_bits)
                .unwrap_or(256);
            let elements_per_vec = width / 16;
            let block_n = elements_per_vec.max(8);
            let block_k = 8; // smaller K blocks for Graviton's cache hierarchy
            WeightLayout {
                arch: CpuArch::ArmSve2,
                block_k,
                block_n,
                num_blocks_k: (rows + block_k - 1) / block_k,
                num_blocks_n: (cols + block_n - 1) / block_n,
                needs_padding: rows % block_k != 0 || cols % block_n != 0,
            }
        }
    }
}

/// Repack a K×N weight matrix into the target's preferred block layout.
///
/// Returns the flattened, repacked data in block-major order:
/// `for bk in 0..num_blocks_k: for bn in 0..num_blocks_n: for i in 0..block_k: for j in 0..block_n`
///
/// Out-of-bounds elements within padded blocks are zeroed.
pub fn repack_weights(data: &[f32], rows: u32, cols: u32, layout: &WeightLayout) -> Vec<f32> {
    let total_elems = layout.num_blocks_k * layout.num_blocks_n * layout.block_k * layout.block_n;
    let mut out = vec![0.0f32; total_elems as usize];

    for bk in 0..layout.num_blocks_k {
        for bn in 0..layout.num_blocks_n {
            for i in 0..layout.block_k {
                for j in 0..layout.block_n {
                    let src_row = bk * layout.block_k + i;
                    let src_col = bn * layout.block_n + j;
                    let dst_idx = ((bk * layout.num_blocks_n + bn) * layout.block_k + i)
                        * layout.block_n
                        + j;
                    if src_row < rows && src_col < cols {
                        let src_idx = (src_row * cols + src_col) as usize;
                        out[dst_idx as usize] = data[src_idx];
                    }
                }
            }
        }
    }

    out
}

/// Reorder weights into AMX tile-major layout.
///
/// Tiles are laid out in row-major order (tile at row, col).
pub fn repack_amx(data: &[f32], rows: u32, cols: u32, tile_rows: u32, tile_cols: u32) -> Vec<f32> {
    let layout = WeightLayout {
        arch: CpuArch::X86Amx,
        block_k: tile_rows,
        block_n: tile_cols,
        num_blocks_k: (rows + tile_rows - 1) / tile_rows,
        num_blocks_n: (cols + tile_cols - 1) / tile_cols,
        needs_padding: rows % tile_rows != 0 || cols % tile_cols != 0,
    };
    repack_weights(data, rows, cols, &layout)
}

/// Reorder weights into AVX-512 cache-line-friendly blocks.
pub fn repack_avx512(data: &[f32], rows: u32, cols: u32, block_k: u32, block_n: u32) -> Vec<f32> {
    let layout = WeightLayout {
        arch: CpuArch::X86Avx512,
        block_k,
        block_n,
        num_blocks_k: (rows + block_k - 1) / block_k,
        num_blocks_n: (cols + block_n - 1) / block_n,
        needs_padding: rows % block_k != 0 || cols % block_n != 0,
    };
    repack_weights(data, rows, cols, &layout)
}

/// Reorder weights into SVE2 vector-length-friendly blocks.
pub fn repack_sve2(data: &[f32], rows: u32, cols: u32, block_k: u32, block_n: u32) -> Vec<f32> {
    let layout = WeightLayout {
        arch: CpuArch::ArmSve2,
        block_k,
        block_n,
        num_blocks_k: (rows + block_k - 1) / block_k,
        num_blocks_n: (cols + block_n - 1) / block_n,
        needs_padding: rows % block_k != 0 || cols % block_n != 0,
    };
    repack_weights(data, rows, cols, &layout)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_data(rows: u32, cols: u32) -> Vec<f32> {
        (0..rows * cols).map(|i| i as f32).collect()
    }

    #[test]
    fn amx_layout_granite() {
        let target = CpuTarget::granite_rapids();
        let layout = preferred_layout(&target, 128, 256);
        assert_eq!(layout.arch, CpuArch::X86Amx);
        assert_eq!(layout.block_k, 16);
        assert_eq!(layout.block_n, 64);
        assert_eq!(layout.num_blocks_k, 8); // 128 / 16
        assert_eq!(layout.num_blocks_n, 4); // 256 / 64
        assert!(!layout.needs_padding);
    }

    #[test]
    fn amx_layout_needs_padding() {
        let target = CpuTarget::granite_rapids();
        let layout = preferred_layout(&target, 100, 100);
        assert!(layout.needs_padding);
        assert_eq!(layout.num_blocks_k, 7); // ceil(100/16)
        assert_eq!(layout.num_blocks_n, 2); // ceil(100/64)
    }

    #[test]
    fn avx512_layout_turin() {
        let target = CpuTarget::turin();
        let layout = preferred_layout(&target, 128, 256);
        assert_eq!(layout.arch, CpuArch::X86Avx512);
        assert_eq!(layout.block_n, 32); // 512 bits / 16 bits = 32 elements
        assert_eq!(layout.block_k, 16);
    }

    #[test]
    fn avx512_layout_genoa() {
        let target = CpuTarget::genoa();
        let layout = preferred_layout(&target, 128, 256);
        assert_eq!(layout.arch, CpuArch::X86Avx512);
        assert_eq!(layout.block_n, 16); // 256 bits / 16 bits = 16 elements
    }

    #[test]
    fn sve2_layout_graviton4() {
        let target = CpuTarget::graviton4();
        let layout = preferred_layout(&target, 128, 256);
        assert_eq!(layout.arch, CpuArch::ArmSve2);
        assert_eq!(layout.block_n, 16); // 256 bits / 16 bits = 16
        assert_eq!(layout.block_k, 8);
    }

    #[test]
    fn repack_roundtrip_identity() {
        let target = CpuTarget::turin();
        let data = make_data(32, 64);
        let layout = preferred_layout(&target, 32, 64);
        let repacked = repack_weights(&data, 32, 64, &layout);
        // Check first element is still 0.0
        assert_eq!(repacked[0], 0.0);
        // Check element at (1, 0) which is row 1, col 0 = 64.0 in original
        // In block layout: block_k=16, block_n=16
        // (1,0) is in block (0,0), offset (1,0) within block
        let idx = ((0 * layout.num_blocks_n + 0) * layout.block_k + 1) * layout.block_n + 0;
        assert_eq!(repacked[idx as usize], 64.0);
    }

    #[test]
    fn repack_pads_zeros() {
        let target = CpuTarget::granite_rapids();
        let data = make_data(10, 10); // smaller than 16x64 tile
        let layout = preferred_layout(&target, 10, 10);
        let repacked = repack_weights(&data, 10, 10, &layout);
        // The padded region should be zeros.
        // Block is 16x64, but only 10x10 has data.
        // Element at (15, 63) within the single block is padding.
        let idx = ((0 * 1 + 0) * 16 + 15) * 64 + 63;
        assert_eq!(repacked[idx as usize], 0.0);
    }
}
