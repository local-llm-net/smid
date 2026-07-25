//! Map IR `Op` to `OpKind`.

use smid_ir::Op;

use crate::algorithm::OpKind;

/// Return the `OpKind` for a given IR operation.
pub fn op_kind_of(op: &Op) -> OpKind {
    match op {
        Op::MatMul(_) => OpKind::MatMul,
        Op::Contract(_) => OpKind::Contract,
        Op::Softmax(_) => OpKind::Softmax,
        Op::Norm(_) => OpKind::Norm,
        Op::Elementwise(_) => OpKind::Elementwise,
        Op::BiasAdd(_) => OpKind::BiasAdd,
        Op::LastDimSlice(_) => OpKind::LastDimSlice,
        Op::Gather(_) => OpKind::Gather,
        Op::Reduce(_) => OpKind::Reduce,
        Op::KvRead(_) => OpKind::KvRead,
        Op::KvWrite(_) => OpKind::KvWrite,
        Op::Sample(_) => OpKind::Sample,
        Op::RotaryPositionEmbedding(_) => OpKind::RotaryPositionEmbedding,
        Op::Attention(_) => OpKind::Attention,
    }
}
