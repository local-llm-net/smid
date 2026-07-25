//! Weight-structure analysis: low-rank, sparse, codebook, outlier detection.
//!
//! Phase 1 implements a simple but functional analysis pipeline.
//! The algorithms are approximations (randomized SVD, coarse block sparsity)
//! — good enough to drive selection decisions, fast enough to run on 70B models.

use anyhow::Result;
use ndarray::{Array1, Array2};

/// Per-tensor weight-structure analysis result.
#[derive(Debug, Clone, Default, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct WeightAnalysis {
    /// Shape of the weight tensor.
    pub shape: Vec<u32>,
    /// Basic statistics.
    pub stats: TensorStats,
    /// Sparsity ratio (fraction of elements with |v| < threshold).
    pub sparsity_ratio: f32,
    /// Threshold used for sparsity detection.
    pub sparsity_threshold: f32,
    /// Low-rank approximation info.
    pub low_rank: Option<LowRankInfo>,
    /// Block-sparsity pattern (coarse, fixed-size blocks).
    pub block_sparsity: Option<BlockSparsityInfo>,
    /// Element-level sparse mask (true = near-zero).
    pub sparse_mask: Vec<bool>,
    /// Outlier summary.
    pub outliers: OutlierInfo,
}

/// Basic tensor statistics.
#[derive(Debug, Clone, Default, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct TensorStats {
    /// Arithmetic mean of all tensor elements.
    pub mean: f32,
    /// Population variance of all tensor elements.
    pub variance: f32,
    /// Minimum tensor value.
    pub min: f32,
    /// Maximum tensor value.
    pub max: f32,
}

/// Low-rank structure detected in a weight matrix.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct LowRankInfo {
    /// Estimated effective rank.
    pub effective_rank: u32,
    /// Ratio of singular values at the knee.
    pub singular_value_ratio: f32,
    /// Whether the matrix is well-approximated by low-rank decomposition.
    pub is_low_rank: bool,
    /// Truncated singular values (length = effective_rank).
    pub singular_values: Vec<f32>,
    /// Truncated left singular vectors, flattened row-major (rows × effective_rank).
    pub u_basis: Vec<f32>,
    /// Truncated right singular vectors, flattened row-major (cols × effective_rank).
    pub v_basis: Vec<f32>,
}

/// Coarse block-sparsity detection.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct BlockSparsityInfo {
    /// Block size used.
    pub block_size: u32,
    /// Fraction of blocks that are near-zero.
    pub zero_block_ratio: f32,
    /// Shape of the block mask (rows, cols).
    pub mask_shape: (u32, u32),
    /// Flattened block mask: true = block is near-zero.
    pub zero_mask: Vec<bool>,
}

/// Outlier summary.
#[derive(Debug, Clone, Default, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct OutlierInfo {
    /// Number of outliers (|v| > threshold).
    pub count: u32,
    /// Threshold used.
    pub threshold: f32,
    /// Max absolute value.
    pub max_abs: f32,
}

/// Analyze a 2-D weight matrix.
///
/// `data` is in row-major order; `rows` and `cols` describe the shape.
/// Returns a `WeightAnalysis` with structure metrics.
pub fn analyze_matrix(data: &[f32], rows: usize, cols: usize) -> Result<WeightAnalysis> {
    if data.len() != rows * cols {
        anyhow::bail!(
            "data length {} does not match shape {}×{}",
            data.len(),
            rows,
            cols
        );
    }

    let arr = Array2::from_shape_vec((rows, cols), data.to_vec())?;

    // 1. Basic stats.
    let stats = compute_stats(&arr);

    // 2. Sparsity (threshold at 1% of max abs).
    let max_abs = stats.max.abs().max(stats.min.abs());
    let sparsity_threshold = max_abs * 0.01;
    let zero_count = arr.iter().filter(|&v| v.abs() < sparsity_threshold).count();
    let sparsity_ratio = zero_count as f32 / data.len() as f32;

    // 3. Low-rank detection (randomized power iteration, cheap approximate SVD).
    let low_rank = if rows >= 8 && cols >= 8 {
        detect_low_rank(&arr, 8)
    } else {
        None
    };

    // 4. Block sparsity (coarse 64×64 blocks).
    let block_sparsity = if rows >= 64 && cols >= 64 {
        detect_block_sparsity(&arr, 64)
    } else {
        None
    };

    // 5. Outliers (elements > 3 sigma from mean).
    let sigma = stats.variance.sqrt();
    let outlier_threshold = 3.0 * sigma;
    let outlier_count = arr
        .iter()
        .filter(|&v| (v - stats.mean).abs() > outlier_threshold)
        .count();
    let outliers = OutlierInfo {
        count: outlier_count as u32,
        threshold: outlier_threshold,
        max_abs,
    };

    // 6. Element-level sparse mask.
    let sparse_mask: Vec<bool> = arr.iter().map(|v| v.abs() < sparsity_threshold).collect();

    Ok(WeightAnalysis {
        shape: vec![rows as u32, cols as u32],
        stats,
        sparsity_ratio,
        sparsity_threshold,
        low_rank,
        block_sparsity,
        sparse_mask,
        outliers,
    })
}

fn compute_stats(arr: &Array2<f32>) -> TensorStats {
    let n = arr.len() as f32;
    let sum = arr.sum();
    let mean = sum / n;
    let variance = arr.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / n;
    let min = arr.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = arr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    TensorStats {
        mean,
        variance,
        min,
        max,
    }
}

/// Randomized range finder with 2 power iterations.
/// Returns approximate singular values and estimated effective rank.
fn detect_low_rank(arr: &Array2<f32>, max_rank: usize) -> Option<LowRankInfo> {
    let (m, n) = (arr.nrows(), arr.ncols());
    let k = max_rank.min(m).min(n);
    if k == 0 {
        return None;
    }

    // Sample Gaussian random matrix Omega: n × k
    let omega: Array2<f32> = Array2::from_shape_fn((n, k), |_| random_gaussian());

    // Y = A * Omega
    let mut y = arr.dot(&omega);

    // 2 power iterations: Y = (A A^T)^2 * A * Omega
    for _ in 0..2 {
        let z = arr.t().dot(&y);
        y = arr.dot(&z);
    }

    // QR factorize Y to get orthonormal basis Q
    let q = gram_schmidt(&y);
    let b = q.t().dot(arr);

    // Approximate SVD of B (k × n): returns singular values and left singular vectors.
    let (mut singular_values, u_basis_b) = approximate_svd_with_vectors(&b);

    // Sort singular values descending and reorder vectors.
    let mut indices: Vec<usize> = (0..singular_values.len()).collect();
    indices.sort_by(|a, b| {
        singular_values[*b]
            .partial_cmp(&singular_values[*a])
            .unwrap()
    });
    singular_values = indices.iter().map(|&i| singular_values[i]).collect();
    let u_basis_b_sorted: Vec<Array1<f32>> =
        indices.iter().map(|&i| u_basis_b[i].clone()).collect();

    // Detect knee: find where singular values drop below 5% of max
    let s_max = singular_values.first().copied().unwrap_or(0.0);
    let threshold = s_max * 0.05;
    let effective_rank = singular_values
        .iter()
        .take_while(|&s| *s >= threshold)
        .count() as u32;
    let eff = effective_rank as usize;

    let singular_value_ratio = if s_max > 0.0 {
        singular_values.last().copied().unwrap_or(0.0) / s_max
    } else {
        0.0
    };

    let is_low_rank = effective_rank < (m.min(n) as u32) / 4;

    // Compute U = Q * U_B and V_B = B^T * U_B * diag(1/S)
    let mut u_basis = Vec::with_capacity(m * eff);
    let mut v_basis = Vec::with_capacity(n * eff);
    for r in 0..eff {
        let s = singular_values[r];
        let ub = &u_basis_b_sorted[r];
        // V_B column r = B^T * U_B[:, r] / s
        let mut vb_col = b.t().dot(ub);
        if s > 1e-10 {
            vb_col.mapv_inplace(|v| v / s);
        }
        // U column r = Q * U_B column r
        let u_col = q.dot(ub);
        u_basis.extend(u_col.iter());
        v_basis.extend(vb_col.iter());
    }

    Some(LowRankInfo {
        effective_rank,
        singular_value_ratio,
        is_low_rank,
        singular_values: singular_values.into_iter().take(eff).collect(),
        u_basis,
        v_basis,
    })
}

/// Very simple Gram-Schmidt orthonormalization (sufficient for Phase 1).
fn gram_schmidt(y: &Array2<f32>) -> Array2<f32> {
    let (m, k) = (y.nrows(), y.ncols());
    let mut q = Array2::<f32>::zeros((m, k));
    for j in 0..k {
        let mut v = y.column(j).to_owned();
        for i in 0..j {
            let qi = q.column(i).to_owned();
            let proj = qi.dot(&v);
            v = v - proj * qi;
        }
        let norm = v.dot(&v).sqrt();
        if norm > 1e-10 {
            q.column_mut(j).assign(&(v / norm));
        }
    }
    q
}

/// Approximate singular values and right singular vectors of a small matrix
/// via power iteration on B^T B.
fn approximate_svd_with_vectors(b: &Array2<f32>) -> (Vec<f32>, Vec<Array1<f32>>) {
    let k = b.nrows().min(b.ncols());
    let bt_b = b.dot(&b.t());
    let mut values = Vec::with_capacity(k);
    let mut vectors = Vec::with_capacity(k);
    let mut matrix = bt_b;
    for _ in 0..k {
        let (val, vec) = power_iteration(&matrix);
        values.push(val.max(0.0).sqrt());
        vectors.push(vec.clone());
        if val < 1e-10 {
            break;
        }
        // Deflate: matrix -= val * vec * vec^T
        let outer = vec
            .clone()
            .insert_axis(ndarray::Axis(1))
            .dot(&vec.clone().insert_axis(ndarray::Axis(0)));
        matrix = matrix - val * outer;
    }
    (values, vectors)
}

fn power_iteration(mat: &Array2<f32>) -> (f32, Array1<f32>) {
    let n = mat.nrows();
    let mut v: Array1<f32> = Array1::from_shape_fn(n, |_| random_gaussian());
    let mut lambda = 0.0f32;
    for _ in 0..10 {
        let v_new = mat.dot(&v);
        let norm = v_new.dot(&v_new).sqrt();
        if norm > 1e-10 {
            v = v_new / norm;
            lambda = norm;
        } else {
            break;
        }
    }
    (lambda, v)
}

fn random_gaussian() -> f32 {
    // Box-Muller transform for simple Gaussian sampling.
    // Not cryptographically secure; fine for randomized algorithms.
    use std::f32::consts::PI;
    let u1 = fastrand::f32();
    let u2 = fastrand::f32();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn detect_block_sparsity(arr: &Array2<f32>, block_size: usize) -> Option<BlockSparsityInfo> {
    let (m, n) = (arr.nrows(), arr.ncols());
    let block_rows = m.div_ceil(block_size);
    let block_cols = n.div_ceil(block_size);
    let threshold = arr.iter().map(|v| v.abs()).sum::<f32>() / arr.len() as f32 * 0.01;

    let mut zero_mask = Vec::with_capacity(block_rows * block_cols);
    let mut zero_blocks = 0usize;

    for br in 0..block_rows {
        for bc in 0..block_cols {
            let r_start = br * block_size;
            let r_end = ((br + 1) * block_size).min(m);
            let c_start = bc * block_size;
            let c_end = ((bc + 1) * block_size).min(n);

            let mut block_sum = 0.0f32;
            let mut block_count = 0usize;
            for r in r_start..r_end {
                for c in c_start..c_end {
                    block_sum += arr[[r, c]].abs();
                    block_count += 1;
                }
            }
            let block_mean = block_sum / block_count.max(1) as f32;
            let is_zero = block_mean < threshold;
            zero_mask.push(is_zero);
            if is_zero {
                zero_blocks += 1;
            }
        }
    }

    let total_blocks = (block_rows * block_cols).max(1);
    let zero_block_ratio = zero_blocks as f32 / total_blocks as f32;

    Some(BlockSparsityInfo {
        block_size: block_size as u32,
        zero_block_ratio,
        mask_shape: (block_rows as u32, block_cols as u32),
        zero_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyze_dense_matrix() {
        let data: Vec<f32> = (0..256).map(|i| i as f32 * 0.01).collect();
        let analysis = analyze_matrix(&data, 16, 16).unwrap();
        assert_eq!(analysis.shape, vec![16, 16]);
        assert!(analysis.stats.mean > 0.0);
        assert!(analysis.sparsity_ratio < 0.5); // dense matrix
        assert!(analysis.outliers.count < 256);
    }

    #[test]
    fn analyze_sparse_matrix() {
        let mut data = vec![0.0f32; 256];
        // Make 90% zeros
        for value in data.iter_mut().take(25) {
            *value = 1.0;
        }
        let analysis = analyze_matrix(&data, 16, 16).unwrap();
        assert!(
            analysis.sparsity_ratio > 0.8,
            "expected high sparsity, got {}",
            analysis.sparsity_ratio
        );
    }

    #[test]
    fn analyze_low_rank_matrix() {
        // Create a rank-2 matrix: A = U * V^T where U is 32×2, V is 16×2
        let u: Vec<f32> = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
            17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0,
            31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0, 44.0,
            45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0,
            59.0, 60.0, 61.0, 62.0, 63.0, 64.0,
        ];
        let v: Vec<f32> = vec![
            1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0,
            0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let u_arr = Array2::from_shape_vec((32, 2), u).unwrap();
        let v_arr = Array2::from_shape_vec((16, 2), v).unwrap();
        let a = u_arr.dot(&v_arr.t());
        let analysis = analyze_matrix(a.as_slice().unwrap(), 32, 16).unwrap();
        assert!(
            analysis.low_rank.as_ref().unwrap().is_low_rank,
            "expected low-rank detection for rank-2 matrix"
        );
        assert!(
            analysis.low_rank.as_ref().unwrap().effective_rank <= 4,
            "expected effective rank near 2, got {}",
            analysis.low_rank.as_ref().unwrap().effective_rank
        );
    }

    #[test]
    fn analyze_block_sparse_matrix() {
        let mut data = vec![0.0f32; 128 * 128];
        // Make top-left 64×64 block dense, rest zero
        for r in 0..64 {
            for c in 0..64 {
                data[r * 128 + c] = 1.0;
            }
        }
        let analysis = analyze_matrix(&data, 128, 128).unwrap();
        let bs = analysis.block_sparsity.as_ref().unwrap();
        assert_eq!(bs.block_size, 64);
        assert_eq!(bs.mask_shape, (2, 2)); // 128×128 → 2×2 blocks of 64×64
                                           // 3 of 4 blocks are zero
        assert!(bs.zero_block_ratio > 0.5);
    }
}
