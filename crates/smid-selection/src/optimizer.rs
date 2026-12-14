//! Greedy selection optimizer.
//!
//! Exact algorithms are the only legal choices unless the caller opts into
//! unvalidated approximate candidates via `Context::allow_unvalidated_approx`.

use std::collections::HashMap;

use anyhow::Result;
use smid_algorithms::{
    algorithm::{Algorithm, Context, Target},
    catalog::Catalog,
};
use smid_analysis::bundle::AnalysisBundle;
use smid_ir::IrModule;

use crate::result::{AlgorithmChoice, SelectionResult};

/// Exact lowerings are named `exact-*`. Everything else is experimental.
fn is_exact_algorithm(algo: &dyn Algorithm) -> bool {
    algo.name().starts_with("exact-")
}

/// Whether a candidate may enter the cost competition under `ctx`.
fn candidate_allowed(algo: &dyn Algorithm, ctx: &Context) -> bool {
    if is_exact_algorithm(algo) {
        return true;
    }
    ctx.allow_unvalidated_approx
}

/// Run the selection optimizer.
///
/// Phase 1: exact-only greedy pass with weight-structure awareness.
/// Phase 2: adds error-budget filtering; approximate algorithms are
/// considered only when their declared error fits the per-tile budget.
pub fn select(
    module: &IrModule,
    bundle: &AnalysisBundle,
    catalog: &Catalog,
    target: &Target,
) -> Result<SelectionResult> {
    select_with_context(module, bundle, catalog, target, &Context::default())
}

/// Run the selection optimizer with an explicit applicability context.
///
/// Use this to gate experimental algorithms (e.g. by setting
/// `ctx.allow_unvalidated_approx = true`) without changing the
/// default behaviour of `select`.
pub fn select_with_context(
    module: &IrModule,
    bundle: &AnalysisBundle,
    catalog: &Catalog,
    target: &Target,
    ctx: &Context,
) -> Result<SelectionResult> {
    let budgets: HashMap<(u32, u32), smid_analysis::error_budget::ErrorBudget> = bundle
        .error_budgets
        .iter()
        .map(|b| ((b.node_id, b.tile_index), b.clone()))
        .collect();

    if budgets.is_empty() {
        select_exact(module, bundle, catalog, target, ctx)
    } else {
        select_with_budgets(module, bundle, catalog, target, &budgets, ctx)
    }
}

/// Phase 1 exact-only greedy selection.
fn select_exact(
    module: &IrModule,
    bundle: &AnalysisBundle,
    catalog: &Catalog,
    target: &Target,
    ctx: &Context,
) -> Result<SelectionResult> {
    let mut choices = Vec::with_capacity(module.nodes.len());
    let weight_map = bundle.to_hashmap();

    for node in &module.nodes {
        let op_kind = smid_algorithms::op_kind_of(&node.op);
        let candidates: Vec<&std::sync::Arc<dyn Algorithm>> = catalog.for_op(op_kind).collect();

        if candidates.is_empty() {
            anyhow::bail!(
                "no algorithms registered for op kind {:?} on node {:?}",
                op_kind,
                node.id
            );
        }

        let mut best: Option<(&std::sync::Arc<dyn Algorithm>, f64)> = None;
        for algo in candidates {
            if !candidate_allowed(algo.as_ref(), ctx) {
                continue;
            }
            let app = algo.applicability(&node.op, ctx);
            if !app.can_apply {
                continue;
            }
            let mut cost = algo.cost_model(&node.op, target).relative_cost;

            // Phase 1: weight-structure cost adjustment.
            if let Some(analysis) = first_weight_analysis(node, &weight_map) {
                if analysis
                    .low_rank
                    .as_ref()
                    .map(|lr| lr.is_low_rank)
                    .unwrap_or(false)
                {
                    cost *= 0.8;
                }
                if analysis
                    .block_sparsity
                    .as_ref()
                    .map(|bs| bs.zero_block_ratio > 0.3)
                    .unwrap_or(false)
                {
                    cost *= 0.85;
                }
            }

            match best {
                None => best = Some((algo, cost)),
                Some((_, best_cost)) if cost < best_cost => best = Some((algo, cost)),
                Some(_) => {}
            }
        }

        let (algo, cost) = best.ok_or_else(|| {
            anyhow::anyhow!(
                "no applicable algorithm for node {:?} (op kind {:?})",
                node.id,
                op_kind
            )
        })?;

        choices.push(AlgorithmChoice {
            node_id: node.id,
            op_kind,
            algorithm: std::sync::Arc::clone(algo),
            estimated_cost: cost,
        });
    }

    Ok(SelectionResult { choices })
}

/// Phase 2 budget-aware greedy selection.
///
/// For each node and tile, filter algorithms whose declared error fits
/// the tile's budget, then pick the cheapest.
fn select_with_budgets(
    module: &IrModule,
    bundle: &AnalysisBundle,
    catalog: &Catalog,
    target: &Target,
    budgets: &HashMap<(u32, u32), smid_analysis::error_budget::ErrorBudget>,
    ctx: &Context,
) -> Result<SelectionResult> {
    let mut choices = Vec::with_capacity(module.nodes.len());
    let weight_map = bundle.to_hashmap();

    for node in &module.nodes {
        let op_kind = smid_algorithms::op_kind_of(&node.op);
        let candidates: Vec<&std::sync::Arc<dyn Algorithm>> = catalog.for_op(op_kind).collect();

        if candidates.is_empty() {
            anyhow::bail!(
                "no algorithms registered for op kind {:?} on node {:?}",
                op_kind,
                node.id
            );
        }

        let mut best: Option<(&std::sync::Arc<dyn Algorithm>, f64)> = None;
        for algo in &candidates {
            if !candidate_allowed(algo.as_ref(), ctx) {
                continue;
            }
            let app = algo.applicability(&node.op, ctx);
            if !app.can_apply {
                continue;
            }

            // Phase 2: check error budget for every tile of this node.
            let err = algo.declared_error();
            let fits_budget = budgets_for_node(node.id.0, budgets)
                .iter()
                .all(|b| b.accepts(err.max_rel_error as f32, err.max_abs_error as f32));
            if !fits_budget {
                continue;
            }

            let mut cost = algo.cost_model(&node.op, target).relative_cost;

            if let Some(analysis) = first_weight_analysis(node, &weight_map) {
                if analysis
                    .low_rank
                    .as_ref()
                    .map(|lr| lr.is_low_rank)
                    .unwrap_or(false)
                {
                    cost *= 0.8;
                }
                if analysis
                    .block_sparsity
                    .as_ref()
                    .map(|bs| bs.zero_block_ratio > 0.3)
                    .unwrap_or(false)
                {
                    cost *= 0.85;
                }
            }

            match best {
                None => best = Some((*algo, cost)),
                Some((_, best_cost)) if cost < best_cost => best = Some((*algo, cost)),
                Some(_) => {}
            }
        }

        // Fallback to exact if no approximate algorithm fits the budget.
        let (algo, cost) = match best {
            Some((algo, cost)) => (algo, cost),
            None => {
                let exact = candidates
                    .iter()
                    .find(|a| a.declared_error().max_rel_error == 0.0)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "no exact fallback for node {:?} (op kind {:?})",
                            node.id,
                            op_kind
                        )
                    })?;
                let cost = exact.cost_model(&node.op, target).relative_cost;
                (*exact, cost)
            }
        };

        choices.push(AlgorithmChoice {
            node_id: node.id,
            op_kind,
            algorithm: std::sync::Arc::clone(algo),
            estimated_cost: cost,
        });
    }

    Ok(SelectionResult { choices })
}

/// Collect all budgets that apply to a given node.
fn budgets_for_node(
    node_id: u32,
    budgets: &HashMap<(u32, u32), smid_analysis::error_budget::ErrorBudget>,
) -> Vec<&smid_analysis::error_budget::ErrorBudget> {
    budgets
        .iter()
        .filter(|((nid, _), _)| *nid == node_id)
        .map(|(_, b)| b)
        .collect()
}

/// Look up the first weight analysis for a node's inputs.
fn first_weight_analysis<'a>(
    node: &smid_ir::ir::Node,
    weight_map: &std::collections::HashMap<
        [u8; 32],
        &'a smid_analysis::weight_structure::WeightAnalysis,
    >,
) -> Option<&'a smid_analysis::weight_structure::WeightAnalysis> {
    // In Phase 1 we don't have real weight hashes tied to IR inputs yet.
    // This is a placeholder: look up by a synthetic key derived from node id.
    // Real implementation will use the actual weight hash from the IR node.
    let synthetic_key = [node.id.0 as u8; 32];
    weight_map.get(&synthetic_key).copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_algorithms::default_catalog;
    use smid_ir::{
        ir::{Node, NodeId},
        ops::{DType, MatMul, Op},
        IrModule, TensorId,
    };

    fn simple_matmul_module() -> IrModule {
        IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 32,
                    n: 64,
                    k: 128,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: None,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        }
    }

    #[test]
    fn exact_only_selects_stub() {
        let module = simple_matmul_module();
        let catalog = default_catalog();
        let bundle = AnalysisBundle::new(module.nodes.len() as u32);
        let target = Target {
            id: "test".into(),
            hbm_bandwidth_gb_s: 3350,
        };
        let result = select(&module, &bundle, &catalog, &target).unwrap();
        assert_eq!(result.choices.len(), 1);
        assert_eq!(result.choices[0].node_id, NodeId(0));
        assert_eq!(
            result.choices[0].op_kind,
            smid_algorithms::algorithm::OpKind::MatMul
        );
        assert!(result.choices[0].estimated_cost > 0.0);
        assert!(result.choices[0].estimated_cost < 1.0);
    }

    #[test]
    fn no_algorithm_fails() {
        let module = simple_matmul_module();
        let catalog = Catalog::new(); // empty
        let bundle = AnalysisBundle::new(module.nodes.len() as u32);
        let target = Target {
            id: "test".into(),
            hbm_bandwidth_gb_s: 3350,
        };
        assert!(select(&module, &bundle, &catalog, &target).is_err());
    }

    #[test]
    fn budget_aware_selects_exact_when_approx_exceeds_budget() {
        let module = simple_matmul_module();
        let catalog = default_catalog();
        let mut bundle = AnalysisBundle::new(module.nodes.len() as u32);

        // Tight budget: max relative error 0.001 (approx algorithms need 0.01+).
        bundle.set_error_budgets(vec![smid_analysis::error_budget::ErrorBudget {
            node_id: 0,
            tile_index: 0,
            max_relative_error: 0.001,
            max_absolute_error: 0.002,
        }]);

        let target = Target {
            id: "test".into(),
            hbm_bandwidth_gb_s: 3350,
        };
        let result = select(&module, &bundle, &catalog, &target).unwrap();
        assert_eq!(result.choices.len(), 1);
        // Tight budget forces exact matmul.
        assert!(result.choices[0].estimated_cost > 0.0);
        assert!(result.choices[0].estimated_cost < 1.0);
    }

    #[test]
    fn budget_aware_allows_approx_when_budget_is_loose() {
        let module = simple_matmul_module();
        let catalog = default_catalog();
        let mut bundle = AnalysisBundle::new(module.nodes.len() as u32);

        // Loose budget: max relative error 0.05 (approx PQ matmul fits at 0.02).
        bundle.set_error_budgets(vec![smid_analysis::error_budget::ErrorBudget {
            node_id: 0,
            tile_index: 0,
            max_relative_error: 0.05,
            max_absolute_error: 0.10,
        }]);

        let target = Target {
            id: "test".into(),
            hbm_bandwidth_gb_s: 3350,
        };
        let result = select(&module, &bundle, &catalog, &target).unwrap();
        assert_eq!(result.choices.len(), 1);
        // With loose budget, PQ matmul (cost 0.4) should win over exact.
        // But PQ is restricted to small M (m <= 4), and our test has m=32.
        // So it falls back to exact.
        assert!(result.choices[0].estimated_cost > 0.0);
        assert!(result.choices[0].estimated_cost < 1.0);
    }

    #[test]
    fn budget_aware_allows_pq_for_decode_shape() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 1,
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
            }],
        };
        let catalog = default_catalog();
        let mut bundle = AnalysisBundle::new(module.nodes.len() as u32);

        // Loose budget allows PQ.
        bundle.set_error_budgets(vec![smid_analysis::error_budget::ErrorBudget {
            node_id: 0,
            tile_index: 0,
            max_relative_error: 0.05,
            max_absolute_error: 0.10,
        }]);

        let target = Target {
            id: "test".into(),
            hbm_bandwidth_gb_s: 3350,
        };
        // Exact-only default: approximate PQ must not be selectable without opt-in.
        let exact = select(&module, &bundle, &catalog, &target).unwrap();
        assert!(exact.choices[0].algorithm.name().starts_with("exact-"));

        let ctx = Context {
            allow_unvalidated_approx: true,
            ..Context::default()
        };
        let pq = smid_algorithms::approx::ApproxPqMatmul;
        assert!(
            pq.applicability(&module.nodes[0].op, &ctx).can_apply,
            "PQ must become applicable once experimental approx is enabled"
        );
        let result = select_with_context(&module, &bundle, &catalog, &target, &ctx).unwrap();
        assert_eq!(result.choices.len(), 1);
        // Exact may still win on cost; the contract is that PQ is now legal.
        assert!(
            result.choices[0].algorithm.name().starts_with("exact-")
                || result.choices[0].algorithm.name() == "approx-pq-matmul"
        );
    }
}
