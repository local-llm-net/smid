//! Component-level test runner: L0 smoke and L1 per-kernel verifier.
//!
//! These are designed to run on the vast.ai instance. The orchestrator
//! invokes them as part of the L0/L1 layer; on failure they write a
//! `FailureCapture` + `KernelDiffReport` + `Reproducer` so the fix can
//! happen offline.
//!
//! When run on a developer machine without a GPU, the verifier still
//! exercises the CPU reference path — useful for catching obvious bugs
//! before pushing changes that need GPU time.

#![warn(missing_docs)]

pub mod l0;
pub mod l1;
pub mod l2;
pub mod reference;

pub use l0::run_smoke;
pub use l1::{
    run_decode_megakernel_ab, run_decode_megakernel_matrices_ab, run_decode_megakernel_matrix_ab,
    run_exact_prefill_tiling_ab, run_greedy_prefill_boundary_ab, run_kernel_verifier,
    run_packed_bf16_gemv_ab, BatchedMegakernelAbReport, BatchedMegakernelMatrixReport,
    ConfidenceExperimentFailure, ExactPrefillTilingCaseReport, ExactPrefillTilingReport,
    GreedyPrefillBoundaryReport, KernelCase, MegakernelAbReport, MegakernelArmReport,
    MegakernelLaunchCounts, MegakernelMatrixReport, PackedBf16GemvCaseReport, PackedBf16GemvReport,
};
pub use l2::{
    capture as capture_module_fingerprint, module_hash, run_self_consistency_suite, ModuleCase,
    ModuleDivergence, ModuleVerifierReport,
};
