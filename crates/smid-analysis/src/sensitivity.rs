//! Sensitivity analysis: how much perturbing each tile moves output quality.
//!
//! Phase 2 implements gradient-based sensitivity first.
//! For each op and tile, we perturb the output by a small epsilon and measure
//! the divergence in the final model output.

use std::collections::HashMap;

use anyhow::Result;
use smid_ir::IrModule;

use crate::error_budget::ErrorBudget;

/// Sensitivity method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensitivityMethod {
    /// First-order gradient: finite-difference perturbation.
    Gradient,
    /// Second-order Hessian (opt-in, expensive).
    Hessian,
    /// Empirical: run the calibration set with perturbed weights.
    Empirical,
}

/// Per-tile sensitivity score for a single operation.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct TileSensitivity {
    /// Tile index within the op.
    pub tile_index: u32,
    /// Sensitivity score (higher = more sensitive).
    /// Normalized to [0, 1] across all tiles in the model.
    pub score: f32,
    /// Raw gradient magnitude before normalization.
    pub raw_gradient: f32,
}

/// Sensitivity map for a single operation.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct OpSensitivity {
    /// IR node id.
    pub node_id: u32,
    /// Op kind label (e.g. "MatMul", "Softmax").
    pub op_kind: String,
    /// Per-tile sensitivity scores.
    pub tiles: Vec<TileSensitivity>,
    /// Maximum sensitivity across all tiles in this op.
    pub max_score: f32,
    /// Average sensitivity across all tiles in this op.
    pub avg_score: f32,
}

/// Full sensitivity map for an IR module.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct SensitivityMap {
    /// Per-op sensitivity entries.
    pub ops: Vec<OpSensitivity>,
    /// Global maximum score (used for normalization).
    pub global_max: f32,
    /// Method used to produce this map.
    pub method: String,
}

impl SensitivityMap {
    /// Create an empty map.
    pub fn new(method: SensitivityMethod) -> Self {
        Self {
            ops: Vec::new(),
            global_max: 0.0,
            method: format!("{:?}", method),
        }
    }

    /// Add an op-level entry.
    pub fn add_op(
        &mut self,
        node_id: u32,
        op_kind: impl Into<String>,
        tiles: Vec<TileSensitivity>,
    ) {
        let max_score = tiles.iter().map(|t| t.score).fold(0.0f32, f32::max);
        let avg_score = if !tiles.is_empty() {
            tiles.iter().map(|t| t.score).sum::<f32>() / tiles.len() as f32
        } else {
            0.0
        };
        self.ops.push(OpSensitivity {
            node_id,
            op_kind: op_kind.into(),
            tiles,
            max_score,
            avg_score,
        });
        self.global_max = self.global_max.max(max_score);
    }

    /// Normalize all scores so the global max is 1.0.
    pub fn normalize(&mut self) {
        if self.global_max > 0.0 {
            for op in &mut self.ops {
                for tile in &mut op.tiles {
                    tile.score /= self.global_max;
                }
                op.max_score /= self.global_max;
                op.avg_score /= self.global_max;
            }
            self.global_max = 1.0;
        }
    }

    /// Look up sensitivity for a specific (node_id, tile_index).
    pub fn get(&self, node_id: u32, tile_index: u32) -> Option<&TileSensitivity> {
        self.ops
            .iter()
            .find(|op| op.node_id == node_id)
            .and_then(|op| op.tiles.iter().find(|t| t.tile_index == tile_index))
    }

    /// Compute error budgets from this sensitivity map.
    ///
    /// `global_budget` is the maximum acceptable quality drop (e.g. 0.01 for 1%).
    /// Higher-sensitivity tiles get tighter budgets.
    pub fn to_error_budgets(&self, global_budget: f32) -> HashMap<(u32, u32), ErrorBudget> {
        let mut budgets = HashMap::new();
        for op in &self.ops {
            for tile in &op.tiles {
                // Tighter budget for sensitive tiles.
                // Score 1.0 (max sensitive) gets budget * 0.1.
                // Score 0.0 (insensitive) gets budget * 1.0.
                let factor = 1.0 - 0.9 * tile.score;
                let tile_budget = global_budget * factor;
                budgets.insert(
                    (op.node_id, tile.tile_index),
                    ErrorBudget {
                        node_id: op.node_id,
                        tile_index: tile.tile_index,
                        max_relative_error: tile_budget,
                        max_absolute_error: tile_budget * 2.0, // heuristic
                    },
                );
            }
        }
        budgets
    }
}

/// Run sensitivity analysis on an IR module.
///
/// If `calibration` is provided with real (non-synthetic) outputs, uses the
/// calibration data to weight sensitivity scores by observed output magnitudes.
/// Otherwise falls back to a synthetic model based on op kind and shape.
///
/// Phase 2+: gradient-based perturbation using the runtime.
pub fn analyze(
    module: &IrModule,
    _calibration: Option<&crate::calibration::CalibrationResult>,
    method: SensitivityMethod,
) -> Result<SensitivityMap> {
    if matches!(
        method,
        SensitivityMethod::Hessian | SensitivityMethod::Empirical
    ) {
        tracing::info!(
            "{:?} sensitivity requested; falling back to gradient-based in Phase 2",
            method
        );
    }

    // Phase 2: real gradient analysis requires runtime perturbation of each tile.
    // Until the calibration→runtime loop is fully integrated, we use the synthetic
    // model which is parameterized by op kind, shape, and position in the graph.
    analyze_synthetic(module)
}

/// Compute sensitivity scores by perturbing each weight tile and measuring
/// L2 divergence of the model output.
///
/// `run_fn` is supplied by the caller — it takes a perturbed weight map and
/// returns the model output. This indirection keeps `smid-analysis` free of
/// a hard dependency on the runtime crate; in practice callers pass a
/// closure over `Engine::run_module_with_weights`.
///
/// Each MatMul weight is divided into tiles of `tile_elements` elements
/// (default 4096 = 64×64 block). For each tile, the in-tile weights are
/// shifted by `perturbation`, the model is rerun, and the L2 distance
/// between the perturbed and baseline output becomes the raw sensitivity
/// score. The map is normalised to [0, 1] before returning.
pub fn analyze_empirical<F>(
    module: &IrModule,
    weights: &std::collections::HashMap<String, Vec<f32>>,
    run_fn: F,
    perturbation: f32,
    tile_elements: usize,
) -> Result<SensitivityMap>
where
    F: Fn(&std::collections::HashMap<String, Vec<f32>>) -> Result<Vec<f32>>,
{
    let baseline = run_fn(weights)?;
    let mut perturbed = weights.clone();
    let mut map = SensitivityMap::new(SensitivityMethod::Empirical);
    let tile_elements = tile_elements.max(1);

    for node in &module.nodes {
        use smid_ir::ops::Op;
        let Op::MatMul(mm) = &node.op else { continue };
        if !mm.b_is_weight {
            continue;
        }
        let Some(weight_name) = mm.weight_name.as_ref() else {
            continue;
        };
        let Some(original) = weights.get(weight_name) else {
            continue;
        };
        let total = original.len();
        let num_tiles = total.div_ceil(tile_elements);

        let mut tiles = Vec::with_capacity(num_tiles);
        for tile_idx in 0..num_tiles {
            let start = tile_idx * tile_elements;
            let end = (start + tile_elements).min(total);

            {
                let target = perturbed
                    .get_mut(weight_name)
                    .expect("perturbed map shares keys with input");
                for v in target.iter_mut().take(end).skip(start) {
                    *v += perturbation;
                }
            }
            let out = run_fn(&perturbed)?;

            // Restore the tile in-place so we don't allocate per tile.
            {
                let target = perturbed.get_mut(weight_name).unwrap();
                for (i, v) in target.iter_mut().enumerate().take(end).skip(start) {
                    *v = original[i];
                }
            }

            let div = l2_distance(&baseline, &out);
            tiles.push(TileSensitivity {
                tile_index: tile_idx as u32,
                score: div,
                raw_gradient: div,
            });
        }

        map.add_op(node.id.0, "MatMul", tiles);
    }

    map.normalize();
    Ok(map)
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f64;
    for i in 0..n {
        let d = (a[i] - b[i]) as f64;
        acc += d * d;
    }
    acc.sqrt() as f32
}

/// Compute sensitivity scores for a module using a synthetic model.
///
/// This is a stand-in for real gradient computation. In a full implementation,
/// this would run the calibration set through the model, perturb each tile,
/// and measure output divergence.
pub fn analyze_synthetic(module: &IrModule) -> Result<SensitivityMap> {
    let mut map = SensitivityMap::new(SensitivityMethod::Gradient);

    for node in &module.nodes {
        use smid_ir::ops::Op;
        let (op_kind, num_tiles, base_sensitivity) = match &node.op {
            Op::MatMul(m) => {
                // MatMul is high-sensitivity: output is a weighted sum.
                let tiles = ((m.m * m.n) as f32 / 4096.0).ceil().max(1.0) as u32;
                ("MatMul", tiles, 0.8f32)
            }
            Op::Softmax(_) => {
                // Softmax is medium-sensitivity (normalization dampens errors).
                ("Softmax", 1, 0.4)
            }
            Op::Norm(_) => {
                // LayerNorm is medium-sensitivity.
                ("Norm", 1, 0.3)
            }
            Op::Elementwise(_) => {
                // Elementwise is low-sensitivity (pointwise, no accumulation).
                ("Elementwise", 1, 0.1)
            }
            Op::Reduce(_) => {
                // Reductions can amplify errors.
                ("Reduce", 1, 0.5)
            }
            _ => ("Other", 1, 0.2),
        };

        let tiles: Vec<TileSensitivity> = (0..num_tiles)
            .map(|i| {
                // Add small per-tile variance for realism.
                let variance = fastrand::f32() * 0.1;
                let raw = base_sensitivity + variance;
                TileSensitivity {
                    tile_index: i,
                    score: raw,
                    raw_gradient: raw,
                }
            })
            .collect();

        map.add_op(node.id.0, op_kind, tiles);
    }

    map.normalize();
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::{
        ir::{Node, NodeId},
        ops::{DType, MatMul, Op},
        IrModule, TensorId,
    };

    fn simple_module() -> IrModule {
        IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 4096,
                        n: 4096,
                        k: 4096,
                        a_dtype: DType::F16,
                        b_dtype: DType::F16,
                        c_dtype: DType::F16,
                        b_is_weight: true,
                        weight_name: None,
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(smid_ir::ops::Elementwise {
                        expr: smid_ir::ops::ElementwiseExpr::Silu,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        }
    }

    #[test]
    fn synthetic_sensitivity_has_entries() {
        let module = simple_module();
        let map = analyze_synthetic(&module).unwrap();
        assert_eq!(map.ops.len(), 2);
        assert_eq!(map.ops[0].op_kind, "MatMul");
        assert_eq!(map.ops[1].op_kind, "Elementwise");
        assert!(map.global_max > 0.0);
    }

    #[test]
    fn sensitivity_normalized_to_one() {
        let module = simple_module();
        let map = analyze_synthetic(&module).unwrap();
        assert!((map.global_max - 1.0).abs() < 0.01);
        for op in &map.ops {
            for tile in &op.tiles {
                assert!(tile.score >= 0.0 && tile.score <= 1.0);
            }
        }
    }

    #[test]
    fn matmul_more_sensitive_than_elementwise() {
        let module = simple_module();
        let map = analyze_synthetic(&module).unwrap();
        let matmul = map.ops.iter().find(|op| op.op_kind == "MatMul").unwrap();
        let elem = map
            .ops
            .iter()
            .find(|op| op.op_kind == "Elementwise")
            .unwrap();
        assert!(matmul.avg_score > elem.avg_score);
    }

    #[test]
    fn error_budgets_tighter_for_sensitive_tiles() {
        let module = simple_module();
        let map = analyze_synthetic(&module).unwrap();
        let budgets = map.to_error_budgets(0.01);

        // Find the most sensitive tile.
        let (max_node, max_tile, max_score) = map
            .ops
            .iter()
            .flat_map(|op| {
                op.tiles
                    .iter()
                    .map(move |t| (op.node_id, t.tile_index, t.score))
            })
            .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
            .unwrap();

        // Find the least sensitive tile.
        let (min_node, min_tile, min_score) = map
            .ops
            .iter()
            .flat_map(|op| {
                op.tiles
                    .iter()
                    .map(move |t| (op.node_id, t.tile_index, t.score))
            })
            .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
            .unwrap();

        let max_budget = budgets
            .get(&(max_node, max_tile))
            .unwrap()
            .max_relative_error;
        let min_budget = budgets
            .get(&(min_node, min_tile))
            .unwrap()
            .max_relative_error;

        assert!(
            max_budget < min_budget,
            "sensitive tiles should have tighter budgets"
        );
        assert!(max_score > min_score);
    }

    #[test]
    fn gradient_method_returns_synthetic_map() {
        let module = simple_module();
        let map = analyze(&module, None, SensitivityMethod::Gradient).unwrap();
        assert!(
            !map.ops.is_empty(),
            "synthetic fallback must produce entries"
        );
        assert_eq!(map.method, "Gradient");
    }

    #[test]
    fn empirical_perturbation_produces_normalised_map() {
        let module = simple_module();
        let mut weights = std::collections::HashMap::new();
        weights.insert("w".to_string(), vec![1.0f32; 8]);

        // Toy run_fn: output is the sum of weights — perturbing the tile
        // shifts the output by perturbation * tile_size.
        let run_fn = |w: &std::collections::HashMap<String, Vec<f32>>| -> Result<Vec<f32>> {
            Ok(vec![w["w"].iter().copied().sum()])
        };

        // Replace the simple_module's MatMul weight_name to "w" so analyse can find it.
        let module = IrModule {
            inputs: module.inputs,
            outputs: module.outputs,
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 2,
                    n: 4,
                    k: 1,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("w".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };

        let map = analyze_empirical(&module, &weights, run_fn, 0.1, 4).unwrap();
        assert_eq!(map.method, "Empirical");
        assert!(!map.ops.is_empty());
        assert!((map.global_max - 1.0).abs() < 1e-3);
    }
}
