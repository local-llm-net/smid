//! Megakernel fusion pass: groups adjacent IR nodes into fused kernels.
//!
//! Phase 1 fusion rules:
//! - Elementwise → elementwise: always fuse.
//! - MatMul → elementwise: fuse elementwise into matmul epilogue.
//! - MatMul → MatMul: fuse when they share inputs (QKV projections).
//!
//! Out of Phase 1 scope: Norm→MatMul (needs row-wise reduction),
//! Softmax fusion (needs cross-thread sync), KvRead/KvWrite (side effects).

use std::collections::{HashMap, HashSet};

use smid_ir::{
    ir::{IrModule, Node, NodeId, TensorId},
    ops::Op,
};

/// A group of IR nodes fused into a single kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionGroup {
    /// Node IDs in this group, in topological order.
    pub nodes: Vec<NodeId>,
    /// Tensor IDs that are inputs to this group from outside.
    pub inputs: Vec<TensorId>,
    /// Tensor IDs that are outputs from this group consumed outside.
    pub outputs: Vec<TensorId>,
    /// Whether this group contains any MatMul (implies 2D thread topology).
    pub has_matmul: bool,
}

/// Run the fusion pass over an IR module.
///
/// Returns a list of fusion groups. Every node in the module appears in exactly
/// one group (possibly a singleton).
pub fn fuse_module(module: &IrModule) -> Vec<FusionGroup> {
    if module.nodes.is_empty() {
        return Vec::new();
    }

    let producer = build_producer_map(module);
    let consumers = build_consumer_map(module);

    let mut groups: Vec<FusionGroup> = Vec::new();
    let mut current: Vec<NodeId> = Vec::new();
    let mut current_set: HashSet<NodeId> = HashSet::new();

    for node in &module.nodes {
        if current.is_empty() {
            current.push(node.id);
            current_set.insert(node.id);
            continue;
        }

        if can_add_to_group(node, &current, &current_set, module, &producer, &consumers) {
            current.push(node.id);
            current_set.insert(node.id);
        } else {
            groups.push(finalize_group(&current, module, &consumers));
            current.clear();
            current_set.clear();
            current.push(node.id);
            current_set.insert(node.id);
        }
    }

    if !current.is_empty() {
        groups.push(finalize_group(&current, module, &consumers));
    }

    groups
}

/// Build tensor → producing node mapping.
fn build_producer_map(module: &IrModule) -> HashMap<TensorId, NodeId> {
    let mut map = HashMap::new();
    for node in &module.nodes {
        for &out in &node.outputs {
            map.insert(out, node.id);
        }
    }
    map
}

/// Build tensor → consuming nodes mapping.
fn build_consumer_map(module: &IrModule) -> HashMap<TensorId, Vec<NodeId>> {
    let mut map: HashMap<TensorId, Vec<NodeId>> = HashMap::new();
    for node in &module.nodes {
        for &inp in &node.inputs {
            map.entry(inp).or_default().push(node.id);
        }
    }
    map
}

/// Check whether `node` can be added to the current fusion group.
fn can_add_to_group(
    node: &Node,
    group: &[NodeId],
    group_set: &HashSet<NodeId>,
    module: &IrModule,
    producer: &HashMap<TensorId, NodeId>,
    consumers: &HashMap<TensorId, Vec<NodeId>>,
) -> bool {
    let mut has_producer_consumer = false;
    let mut shares_module_input = false;

    // Check all inputs of this node.
    for &input in &node.inputs {
        // Producer-consumer: input is produced by a node already in the group.
        if let Some(&prod_id) = producer.get(&input) {
            if group_set.contains(&prod_id) {
                let prod_node = module.nodes.iter().find(|n| n.id == prod_id).unwrap();
                if !can_fuse_edge(&prod_node.op, &node.op) {
                    return false;
                }
                has_producer_consumer = true;
            }
        }

        // Shared module input: input is a module input also used by the group.
        if module.inputs.contains(&input) {
            if group.iter().any(|&gid| {
                module
                    .nodes
                    .iter()
                    .find(|n| n.id == gid)
                    .unwrap()
                    .inputs
                    .contains(&input)
            }) {
                shares_module_input = true;
            }
        }
    }

    // Safety: reject backward edges.
    for &output in &node.outputs {
        if let Some(cs) = consumers.get(&output) {
            if cs.iter().any(|c| group_set.contains(c)) {
                return false;
            }
        }
    }

    // Must have a producer-consumer link, OR share a module input and support parallel fusion.
    has_producer_consumer || (shares_module_input && can_fuse_parallel(&node.op, group, module))
}

/// Parallel fusion: can this op be fused side-by-side with existing group nodes?
fn can_fuse_parallel(op: &Op, group: &[NodeId], module: &IrModule) -> bool {
    // Phase 1: only MatMul supports parallel fusion (QKV projections).
    if !matches!(op, Op::MatMul(_)) {
        return false;
    }
    group.iter().any(|&gid| {
        matches!(
            module.nodes.iter().find(|n| n.id == gid).unwrap().op,
            Op::MatMul(_)
        )
    })
}

/// Fusion rule: can a producer and consumer be fused into the same kernel?
///
/// Gated on what the engine can actually dispatch, not just what the
/// codegen can emit. The emitter is group-based: a multi-node group
/// emits ONLY `smid_fused_<head>` and DROPS the per-node
/// `smid_kernel_<id>` for every node folded into the group. So flipping
/// an edge that pulls a GPU-dispatched op into a fused group steals its
/// symbol — the engine's per-node `get_func` lookup misses and it
/// silently falls back to CPU (the regression this toggle historically
/// guarded against).
fn can_fuse_edge(producer: &Op, consumer: &Op) -> bool {
    // (Elementwise → Elementwise): ENABLED. Elementwise nodes are never
    // GPU-launched by the engine — they run on the CPU `Op::Elementwise`
    // arm — so folding two adjacent elementwise nodes into one
    // `smid_fused_<head>` kernel steals no `smid_kernel_<id>` symbol.
    // The fused kernel is emitted + registered by the engine's
    // `build_fusion_index` (task #63) but is NOT yet GPU-launched: with
    // host-resident `Vec<f32>` activations a pure-elementwise GPU kernel
    // would pay htod+dtoh for a chain the CPU already holds, a net loss.
    // The GPU launch is gated on device-resident activations
    // (workstream B). Safe to enable now because there is no GPU
    // regression — the per-node CPU path still runs each elementwise op,
    // and no matmul is pulled into a fused group. This is the
    // load-bearing toggle for SmolLM2's MLP `silu(gate) * up` chain.
    //
    // (MatMul → Elementwise): HELD. Would pull the gate/up projection
    // matmuls into a fused group (they feed silu(gate)*up), removing
    // their `smid_kernel_<id>` symbols → silent GPU→CPU regression.
    // Re-enable only once the engine GPU-launches the fused
    // matmul+epilogue kernel, which needs device-resident activations so
    // the matmul's output stays on-device for the epilogue to consume
    // without an HBM round-trip. See `matmul_elementwise_fuses` and
    // `emit_matmul_elementwise_fused_kernel` (still `#[ignore]`'d).
    matches!(
        (producer, consumer),
        (Op::Elementwise(_), Op::Elementwise(_))
    )
}

/// Finalize a fusion group: compute external inputs and outputs.
fn finalize_group(
    group_ids: &[NodeId],
    module: &IrModule,
    consumers: &HashMap<TensorId, Vec<NodeId>>,
) -> FusionGroup {
    let group_set: HashSet<NodeId> = group_ids.iter().copied().collect();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut has_matmul = false;

    for &node_id in group_ids {
        let node = module.nodes.iter().find(|n| n.id == node_id).unwrap();

        if matches!(node.op, Op::MatMul(_)) {
            has_matmul = true;
        }

        // Inputs that come from outside the group.
        for &inp in &node.inputs {
            if module.inputs.contains(&inp) {
                if !inputs.contains(&inp) {
                    inputs.push(inp);
                }
                continue;
            }
            let from_group = module.nodes.iter().any(|n| {
                n.outputs.contains(&inp) && group_set.contains(&n.id)
            });
            if !from_group && !inputs.contains(&inp) {
                inputs.push(inp);
            }
        }

        // Outputs consumed outside the group or by the module itself.
        for &out in &node.outputs {
            let consumed_outside = consumers
                .get(&out)
                .map(|cs| cs.iter().any(|c| !group_set.contains(c)))
                .unwrap_or(false);
            let is_module_output = module.outputs.contains(&out);
            if (consumed_outside || is_module_output) && !outputs.contains(&out) {
                outputs.push(out);
            }
        }
    }

    FusionGroup {
        nodes: group_ids.to_vec(),
        inputs,
        outputs,
        has_matmul,
    }
}

/// Runtime batch-size guard for megakernel fusion.
///
/// Megakernel fusion is validated for batch=1 latency.  For throughput-
/// oriented serving (batch ≥ 8), fusion is bounded by cuBLAS GEMM efficiency
/// and grid-sync overhead; the scheduler should reject megakernel plans
/// that lose to multi-kernel cuBLAS paths at the target batch size.
///
/// Phase 2: elementwise-only fusion is always allowed.  MatMul-containing
/// fusion is rejected when batch_size ≥ 8.
pub fn group_fits_batch_size(group: &FusionGroup, batch_size: u32) -> bool {
    if batch_size < 8 {
        return true;
    }
    // For batch ≥ 8, only allow elementwise-only groups.
    // MatMul fusion loses to cuBLAS at higher batch sizes.
    !group.has_matmul
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::{
        ir::{IrModule, Node, NodeId, TensorId},
        ops::{DType, Elementwise, ElementwiseExpr, MatMul, Op},
    };

    fn matmul_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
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
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    fn silu_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Silu,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    fn gelu_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Gelu,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    #[test]
    fn elementwise_chain_fuses() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                silu_node(0, 0, 1),
                gelu_node(1, 1, 2),
                silu_node(2, 2, 3),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes.len(), 3);
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(groups[0].outputs, vec![TensorId(3)]);
        assert!(!groups[0].has_matmul);
    }

    #[test]
    #[ignore = "(MatMul, Elementwise) fusion held: pulling a weighted matmul into a fused group removes its `smid_kernel_<id>` symbol → silent GPU→CPU regression. Re-enable once the engine GPU-launches the fused matmul+epilogue kernel (needs device-resident activations, workstream B)."]
    fn matmul_elementwise_fuses() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), silu_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes.len(), 2);
        assert!(groups[0].has_matmul);
    }

    #[test]
    fn unrelated_nodes_stay_separate() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2), TensorId(3)],
            nodes: vec![
                silu_node(0, 0, 2),
                gelu_node(1, 1, 3),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn qkv_matmuls_fuse() {
        // Shared input 0 -> three matmuls -> outputs 1, 2, 3
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1), TensorId(2), TensorId(3)],
            nodes: vec![
                matmul_node(0, 0, 1),
                matmul_node(1, 0, 2),
                matmul_node(2, 0, 3),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes.len(), 3);
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(
            groups[0].outputs,
            vec![TensorId(1), TensorId(2), TensorId(3)]
        );
    }

    #[test]
    fn elementwise_group_fits_any_batch() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                silu_node(0, 0, 1),
                silu_node(1, 1, 2),
            ],
        };
        let groups = fuse_module(&module);
        assert!(group_fits_batch_size(&groups[0], 1));
        assert!(group_fits_batch_size(&groups[0], 8));
        assert!(group_fits_batch_size(&groups[0], 64));
    }

    #[test]
    fn matmul_group_rejected_at_high_batch() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                matmul_node(0, 0, 1),
                silu_node(1, 1, 2),
            ],
        };
        let groups = fuse_module(&module);
        assert!(group_fits_batch_size(&groups[0], 1));
        assert!(group_fits_batch_size(&groups[0], 7));
        assert!(!group_fits_batch_size(&groups[0], 8));
        assert!(!group_fits_batch_size(&groups[0], 16));
    }
}
