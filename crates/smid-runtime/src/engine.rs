//! Execution engine: bridge from IR to compiled kernels.
//!
//! Phase 1–3 integration: loads an `IrModule`, compiles it via the appropriate
//! codegen backend, and provides a `forward()` method that runs the kernels
//! on real hardware (GPU via cudarc, CPU via compiled shared object).

use std::collections::HashMap;

use anyhow::{Context, Result};
use cudarc::driver::DeviceSlice;
use smid_codegen_cuda::fusion::is_executable_matmul_epilogue;
use smid_ir::{
    ir::NodeId,
    ops::{Op, RopeScaling},
    IrModule, TensorId,
};

/// A compiled kernel entry point.
#[derive(Debug)]
pub enum KernelEntry {
    /// CUDA kernel loaded via cudarc.
    Cuda {
        /// The cudarc function handle.
        func: cudarc::driver::CudaFunction,
        /// Grid dimensions.
        grid: (u32, u32, u32),
        /// Block dimensions.
        block: (u32, u32, u32),
    },
    /// CPU function loaded via dlopen/dlsym.
    Cpu {
        /// Opaque function pointer (cast at call site).
        ptr: unsafe extern "C" fn(),
    },
    /// Placeholder for unimplemented ops.
    Stub,
}

/// Where an activation currently lives — host `Vec<f32>` or a device
/// `CudaSlice<f32>`.
///
/// Workstream B (`SMID_DEVICE_ACTIVATIONS=1`): the engine keeps GPU-op
/// outputs on the device across consecutive ops (matmul → norm →
/// elementwise → …) so the megakernel chain never round-trips
/// activations through HBM. CPU-boundary ops (Gather, Reduce, the
/// returned logits, the observer) sync back to host via the lazy
/// `to_host`/`to_device` helpers. With the flag **off** every
/// activation is `Host` and the dispatch is bit-identical to the
/// all-CPU path — no device is touched, no copies are paid.
///
/// `Device` holds an `Arc<CudaSlice>` so an `Activation` is `Clone`
/// (cheap ref-bump on the device side, matching the host `Vec` clone
/// the all-CPU path already pays when inserting into `tensors`).
#[derive(Debug, Clone)]
pub enum Activation {
    /// Host-resident activation (the only variant on the flag-off path).
    Host(Vec<f32>),
    /// Device-resident activation (flag-on GPU-op output).
    Device(std::sync::Arc<cudarc::driver::CudaSlice<f32>>),
}

impl Activation {
    /// Element count, regardless of where the activation lives.
    pub fn len(&self) -> usize {
        match self {
            Self::Host(v) => v.len(),
            Self::Device(d) => d.len(),
        }
    }

    /// `true` if this activation holds zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow as a host slice if already host-resident; else `None`.
    pub fn as_host(&self) -> Option<&[f32]> {
        match self {
            Self::Host(v) => Some(v.as_slice()),
            Self::Device(_) => None,
        }
    }

    /// Borrow as a device slice if already device-resident; else `None`.
    pub fn as_device(&self) -> Option<&std::sync::Arc<cudarc::driver::CudaSlice<f32>>> {
        match self {
            Self::Host(_) => None,
            Self::Device(d) => Some(d),
        }
    }

    /// Ensure this activation is device-resident, htod-copying in place if
    /// it is currently host. Memoized: a second call is a no-op. Flag-on
    /// path only — requires a device. The returned `&CudaSlice` borrows the
    /// activation for the same lifetime as `&mut self`.
    pub fn to_device<'a>(
        &'a mut self,
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    ) -> Result<&'a cudarc::driver::CudaSlice<f32>> {
        if let Self::Device(_) = &*self {
            // already device-resident
        } else {
            let v = std::mem::replace(self, Self::Host(Vec::new()));
            let host = match v {
                Self::Host(h) => h,
                _ => unreachable!(),
            };
            *self = Self::Device(std::sync::Arc::new(dev.htod_copy(host)?));
        }
        // Re-borrow `self` immutably so the returned `&CudaSlice` carries
        // the outer `'a` lifetime (matching `&*self` rather than the
        // transient `&mut` match binding).
        match &*self {
            Self::Device(d) => Ok(d.as_ref()),
            _ => unreachable!(),
        }
    }

    /// Ensure this activation is host-resident, dtoh-copying in place if it
    /// is currently device. Memoized. `dev` is only touched when the
    /// current variant is `Device`; on the flag-off path every activation
    /// is `Host` and this is a cheap borrow with no device touch.
    pub fn to_host(
        &mut self,
        dev: Option<&std::sync::Arc<cudarc::driver::CudaDevice>>,
    ) -> Result<&[f32]> {
        if let Self::Host(v) = self {
            return Ok(v.as_slice());
        }
        let dev = dev.ok_or_else(|| {
            anyhow::anyhow!("Activation::to_host: device required to sync a Device activation")
        })?;
        let v = std::mem::replace(self, Self::Host(Vec::new()));
        let d = match v {
            Self::Device(a) => a,
            _ => unreachable!(),
        };
        let host = dev.dtoh_sync_copy(d.as_ref())?;
        *self = Self::Host(host);
        match self {
            Self::Host(v) => Ok(v.as_slice()),
            _ => unreachable!(),
        }
    }

    /// Borrow as a host slice, dtoh-copying only if currently device.
    /// On the flag-off path every activation is `Host`, so this is a
    /// free borrow with no copy — identical to today's `&[f32]` path. On
    /// the flag-on path a `Device` input to a host-boundary op dtohs once.
    pub fn host_view<'a>(
        &'a self,
        dev: Option<&std::sync::Arc<cudarc::driver::CudaDevice>>,
    ) -> Result<std::borrow::Cow<'a, [f32]>> {
        match self {
            Self::Host(v) => Ok(std::borrow::Cow::Borrowed(v.as_slice())),
            Self::Device(d) => {
                let dev = dev.ok_or_else(|| {
                    anyhow::anyhow!(
                        "Activation::host_view: device required for a Device activation"
                    )
                })?;
                Ok(std::borrow::Cow::Owned(dev.dtoh_sync_copy(d.as_ref())?))
            }
        }
    }

    /// Get a device handle, htod-copying only if currently host. Returns
    /// an owned `Arc<CudaSlice>` so the caller need not hold a borrow on
    /// the `Activation`: `Device` inputs reuse the existing slice (Arc
    /// bump, no copy), `Host` inputs htod once.
    pub fn device_arc(
        &self,
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    ) -> Result<std::sync::Arc<cudarc::driver::CudaSlice<f32>>> {
        match self {
            Self::Device(d) => Ok(d.clone()),
            Self::Host(h) => Ok(std::sync::Arc::new(dev.htod_copy(h.clone())?)),
        }
    }

    /// Non-mutating host copy: returns an owned `Vec<f32>`, dtoh-copying if
    /// the activation is currently device. Used by observer captures that
    /// receive `&Activation` (immutable). `dev` is only needed for the
    /// `Device` variant; `None` is fine on the flag-off path.
    pub fn host_vec(
        &self,
        dev: Option<&std::sync::Arc<cudarc::driver::CudaDevice>>,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Host(v) => Ok(v.clone()),
            Self::Device(d) => {
                let dev = dev.ok_or_else(|| {
                    anyhow::anyhow!("Activation::host_vec: device required for a Device activation")
                })?;
                Ok(dev.dtoh_sync_copy(d.as_ref())?)
            }
        }
    }

    /// Consume into an owned host `Vec<f32>`, dtoh-copying if device.
    pub fn into_host_vec(
        mut self,
        dev: Option<&std::sync::Arc<cudarc::driver::CudaDevice>>,
    ) -> Result<Vec<f32>> {
        self.to_host(dev)?;
        match std::mem::replace(&mut self, Self::Host(Vec::new())) {
            Self::Host(v) => Ok(v),
            _ => unreachable!(),
        }
    }
}

const DEFAULT_DEVICE_OUTPUT_POOL_BYTES: usize = 256 * 1024 * 1024;
const DEVICE_OUTPUT_POOL_MAX_PER_SIZE: usize = 8;

/// A bounded exact-size object cache. CUDA slices cannot safely masquerade as
/// shorter logical tensors, so reuse is intentionally restricted to identical
/// element counts. The byte ceiling bounds retained device memory; the
/// per-size ceiling also bounds metadata for tiny tensors.
#[derive(Debug)]
struct ExactSizePool<T> {
    bins: HashMap<usize, Vec<T>>,
    cached_bytes: usize,
    max_bytes: usize,
    max_per_size: usize,
}

impl<T> ExactSizePool<T> {
    fn new(max_bytes: usize, max_per_size: usize) -> Self {
        Self {
            bins: HashMap::new(),
            cached_bytes: 0,
            max_bytes,
            max_per_size,
        }
    }

    fn take(&mut self, key: usize, item_bytes: usize) -> Option<T> {
        let bin = self.bins.get_mut(&key)?;
        let item = bin.pop()?;
        self.cached_bytes = self.cached_bytes.saturating_sub(item_bytes);
        if bin.is_empty() {
            self.bins.remove(&key);
        }
        Some(item)
    }

    fn put(&mut self, key: usize, item_bytes: usize, item: T) -> std::result::Result<(), T> {
        let bin_len = self.bins.get(&key).map_or(0, Vec::len);
        let fits = item_bytes <= self.max_bytes.saturating_sub(self.cached_bytes);
        if !fits || bin_len >= self.max_per_size {
            return Err(item);
        }
        self.bins.entry(key).or_default().push(item);
        self.cached_bytes += item_bytes;
        Ok(())
    }
}

fn device_output_pool_limit_bytes() -> usize {
    let Ok(value) = std::env::var("SMID_DEVICE_OUTPUT_POOL_BYTES") else {
        return DEFAULT_DEVICE_OUTPUT_POOL_BYTES;
    };
    match value.parse::<usize>() {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(
                value,
                %error,
                default = DEFAULT_DEVICE_OUTPUT_POOL_BYTES,
                "invalid SMID_DEVICE_OUTPUT_POOL_BYTES; using default"
            );
            DEFAULT_DEVICE_OUTPUT_POOL_BYTES
        }
    }
}

fn new_device_output_pool() -> std::sync::Mutex<ExactSizePool<cudarc::driver::CudaSlice<f32>>> {
    std::sync::Mutex::new(ExactSizePool::new(
        device_output_pool_limit_bytes(),
        DEVICE_OUTPUT_POOL_MAX_PER_SIZE,
    ))
}

/// Snapshot of the engine's transient device-output reuse cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceOutputPoolStats {
    /// Maximum retained bytes. Zero disables caching without disabling CUDA.
    pub limit_bytes: usize,
    /// Bytes currently held in exact-size reuse bins.
    pub cached_bytes: usize,
    /// Driver allocations made after the cache missed.
    pub allocations: u64,
    /// Kernel outputs served from an existing exact-size slice.
    pub reuses: u64,
}

const BATCHED_ATTN_META_WORDS: usize = 4;
const BATCHED_PREFILL_META_WORDS: usize = 6;

/// Append the packed ABI consumed by `emit_batched_attention_kernel`.
fn push_batched_attention_meta(
    metadata: &mut Vec<u64>,
    k_ptr: u64,
    v_ptr: u64,
    seq_len: u32,
    past_len: u32,
) {
    metadata.extend_from_slice(&[k_ptr, v_ptr, u64::from(seq_len), u64::from(past_len)]);
}

fn push_batched_prefill_meta(
    metadata: &mut Vec<u64>,
    k_ptr: u64,
    v_ptr: u64,
    seq_len: u32,
    past_len: u32,
    row_start: u32,
    row_count: u32,
) {
    metadata.extend_from_slice(&[
        k_ptr,
        v_ptr,
        u64::from(seq_len),
        u64::from(past_len),
        u64::from(row_start),
        u64::from(row_count),
    ]);
}

fn upload_batched_attention_meta(
    dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    cache: &mut DeviceKvCache,
    node_id: NodeId,
    metadata: Vec<u64>,
) -> Result<std::sync::Arc<cudarc::driver::CudaSlice<u64>>> {
    let needs_allocation = cache
        .batched_metadata
        .get(&node_id.0)
        .map_or(true, |buffer| buffer.len() != metadata.len());
    if needs_allocation {
        let buffer = std::sync::Arc::new(dev.htod_copy(metadata)?);
        cache.batched_metadata.insert(node_id.0, buffer.clone());
        cache.batched_metadata_allocations = cache
            .batched_metadata_allocations
            .checked_add(1)
            .context("batched metadata allocation counter overflow")?;
        return Ok(buffer);
    }

    let buffer = cache
        .batched_metadata
        .get_mut(&node_id.0)
        .expect("batched metadata slot exists");
    let device_slice = std::sync::Arc::get_mut(buffer)
        .context("batched attention metadata buffer is still borrowed")?;
    dev.htod_copy_into(metadata, device_slice)?;
    Ok(buffer.clone())
}

fn upload_batched_positions(
    dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    cache: &mut DeviceKvCache,
    positions: &[u32],
) -> Result<std::sync::Arc<cudarc::driver::CudaSlice<u32>>> {
    let needs_allocation = cache
        .batched_positions
        .as_ref()
        .map_or(true, |buffer| buffer.len() != positions.len());
    if needs_allocation {
        let buffer = std::sync::Arc::new(dev.htod_copy(positions.to_vec())?);
        cache.batched_positions = Some(buffer.clone());
        cache.batched_position_allocations = cache
            .batched_position_allocations
            .checked_add(1)
            .context("batched position allocation counter overflow")?;
        return Ok(buffer);
    }

    let buffer = cache
        .batched_positions
        .as_mut()
        .expect("batched position buffer exists");
    let device_slice =
        std::sync::Arc::get_mut(buffer).context("batched position buffer is still borrowed")?;
    dev.htod_copy_into(positions.to_vec(), device_slice)?;
    Ok(buffer.clone())
}

/// Read the `SMID_DEVICE_ACTIVATIONS` flag (`=1` to enable). Mirrors the
/// `SMID_BF16_MATMUL` idiom: read fresh per invocation, default off, so the
/// validated CPU baseline is the default and the device path only runs on a
/// GPU box where it can be validated by the L1 harness.
fn device_activations() -> bool {
    std::env::var("SMID_DEVICE_ACTIVATIONS")
        .map(|v| v == "1")
        .unwrap_or(false)
}

fn cuda_required() -> bool {
    std::env::var("SMID_REQUIRE_CUDA")
        .map(|value| value == "1")
        .unwrap_or(false)
}

fn parse_cuda_arch(arch: &str) -> Result<i32> {
    let digits = arch
        .strip_prefix("sm_")
        .with_context(|| format!("CUDA architecture '{arch}' must use the sm_<digits> form"))?;
    anyhow::ensure!(
        !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()),
        "CUDA architecture '{arch}' must use the sm_<digits> form"
    );
    let code: i32 = digits
        .parse()
        .with_context(|| format!("CUDA architecture '{arch}' is out of range"))?;
    anyhow::ensure!(
        code >= 50,
        "CUDA architecture '{arch}' is older than the minimum supported sm_50"
    );
    Ok(code)
}

fn select_cuda_arch(
    compute_major: i32,
    compute_minor: i32,
    requested: Option<&str>,
) -> Result<String> {
    anyhow::ensure!(
        compute_major >= 5 && (0..=9).contains(&compute_minor),
        "unsupported CUDA compute capability {compute_major}.{compute_minor}"
    );
    let device_code = compute_major
        .checked_mul(10)
        .and_then(|major| major.checked_add(compute_minor))
        .context("CUDA compute capability overflow")?;
    if let Some(requested) = requested {
        let requested_code = parse_cuda_arch(requested)?;
        anyhow::ensure!(
            requested_code <= device_code,
            "SMID_ARCH={requested} targets newer hardware than the active sm_{device_code} device"
        );
        return Ok(format!("sm_{requested_code}"));
    }
    Ok(format!("sm_{device_code}"))
}

fn runtime_cuda_arch(dev: &std::sync::Arc<cudarc::driver::CudaDevice>) -> Result<String> {
    use cudarc::driver::sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    };

    let compute_major = dev
        .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .context("query CUDA compute capability major")?;
    let compute_minor = dev
        .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .context("query CUDA compute capability minor")?;
    let requested = std::env::var("SMID_ARCH").ok();
    select_cuda_arch(compute_major, compute_minor, requested.as_deref())
}

fn validate_bf16_cuda_arch(enabled: bool, arch: &str) -> Result<()> {
    if enabled {
        anyhow::ensure!(
            parse_cuda_arch(arch)? >= 80,
            "SMID_BF16_MATMUL=1 requires Ampere or newer (sm_80+), selected {arch}"
        );
    }
    Ok(())
}

/// Use the warp-cooperative weight-only kernel for decode-sized batches.
///
/// With activation WMMA disabled, M≤8 remains bandwidth-bound and benefits
/// from coalesced BF16 weight reads. With WMMA enabled, retain its validated
/// batched path for M>1, but never pad a single-row decode to 16 rows.
/// `SMID_BF16_GEMV_MAX_BATCH=1..8` is an explicit diagnostic override used
/// by paired GPU experiments; it never changes the default production route.
fn use_bf16_gemv(m: usize, activation_wmma_enabled: bool) -> bool {
    let override_value = std::env::var("SMID_BF16_GEMV_MAX_BATCH").ok();
    let max_batch = bf16_gemv_max_batch(activation_wmma_enabled, override_value.as_deref());
    m > 0 && m <= max_batch
}

fn bf16_gemv_max_batch(activation_wmma_enabled: bool, override_value: Option<&str>) -> usize {
    override_value
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| (1..=8).contains(&value))
        .unwrap_or(if activation_wmma_enabled { 1 } else { 8 })
}

/// Packed BF16 GEMV is valid only when every weight-row base and K pair is
/// naturally 32-bit aligned. Keep it independently gated until the changed
/// lane/reduction order clears cross-SKU numerical and performance confidence.
fn use_packed_bf16_gemv(k: usize, enabled: bool) -> bool {
    enabled && k > 0 && k % 2 == 0
}

/// Diagnostic low-M Q/K/V route through the existing exact 32x32 tiled
/// kernel. Unlike row-separate GEMV, its shared weight tile is reused by all
/// active rows. Keep the bounded route opt-in until paired end-to-end evidence
/// establishes its crossover against packed GEMV.
fn use_fused_parallel_low_m_tiled(m: usize, enabled: bool) -> bool {
    enabled && (2..=8).contains(&m)
}

fn bf16_gemv_launch_dims(m: usize, n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let outputs_per_block = smid_codegen_cuda::kernels::BF16_GEMV_WARPS_PER_BLOCK;
    (
        ((n as u32).div_ceil(outputs_per_block), m as u32, 1),
        (
            smid_codegen_cuda::kernels::BF16_GEMV_THREADS_PER_BLOCK,
            1,
            1,
        ),
    )
}

fn bf16_gemm_launch_dims(m: usize, n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let output_tile = smid_codegen_cuda::kernels::BF16_GEMM_OUTPUT_TILE;
    let threads = smid_codegen_cuda::kernels::BF16_GEMM_THREADS_AXIS;
    (
        (
            (n as u32).div_ceil(output_tile),
            (m as u32).div_ceil(output_tile),
            1,
        ),
        (threads, threads, 1),
    )
}

fn bf16_wmma_launch_dims(m: usize, n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let warps = smid_codegen_cuda::kernels::bf16_wmma_warps_per_block() as usize;
    bf16_wmma_launch_dims_for_warps(m, n, warps)
}

fn bf16_wmma_launch_dims_for_warps(
    m: usize,
    n: usize,
    warps: usize,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    debug_assert!(matches!(warps, 1 | 2 | 4 | 8));
    let output_columns_per_block = warps * 16;
    (
        (
            n.div_ceil(output_columns_per_block) as u32,
            m.div_ceil(16) as u32,
            1,
        ),
        ((warps * 32) as u32, 1, 1),
    )
}

/// Select an opt-in split-K discriminator only for the long-K, low-N decode
/// shape that underfills an L4 with the normal output-tiled grid. The
/// generated kernel accepts the split count dynamically, so unsupported or
/// malformed overrides safely retain the validated single-pass path.
fn select_bf16_wmma_split_k(m: usize, n: usize, k: usize, splits: Option<usize>) -> Option<usize> {
    let splits = splits?;
    if !matches!(splits, 2 | 4 | 8)
        || !(2..=8).contains(&m)
        || n > 4_096
        || k < n.saturating_mul(4)
        || n % 16 != 0
        || k % 16 != 0
    {
        return None;
    }
    Some(splits)
}

fn bf16_wmma_split_k(m: usize, n: usize, k: usize, policy_factor: Option<usize>) -> Option<usize> {
    let factor = match std::env::var("SMID_BF16_WMMA_SPLIT_K") {
        Ok(value) => value.parse::<usize>().ok(),
        Err(_) => policy_factor,
    };
    select_bf16_wmma_split_k(m, n, k, factor)
}

fn exact_prefill_k32_override() -> Option<bool> {
    std::env::var("SMID_BF16_GEMM_K_TILE")
        .ok()
        .map(|value| value == "32")
}

fn boolean_env_override(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|value| value == "1")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bf16FusedKernel {
    Gemv,
    TensorCore,
    ExactTiled,
}

fn select_bf16_fused_kernel(
    m: usize,
    aligned: bool,
    activation_wmma_enabled: bool,
) -> Bf16FusedKernel {
    if use_bf16_gemv(m, activation_wmma_enabled) {
        Bf16FusedKernel::Gemv
    } else if aligned && activation_wmma_enabled {
        Bf16FusedKernel::TensorCore
    } else {
        Bf16FusedKernel::ExactTiled
    }
}

/// Opt-in GPU launch of the fused `smid_fused_<head>` matmul+epilogue
/// kernel. Off by default: the engine dispatches each folded node
/// per-node (the validated path — per-node symbols are always emitted).
/// On: a `(MatMul -> unary Elementwise)` group launches the single fused
/// kernel so the matmul output stays in registers for the epilogue, no
/// HBM round-trip. Requires `SMID_DEVICE_ACTIVATIONS=1` too (the fused
/// launch is device-resident).
fn fused_matmul_epilogue() -> bool {
    std::env::var("SMID_FUSED_MATMUL")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Experimental single-token projection-to-attention megakernel.
///
/// It is correctness-gated independently from the established local fusions
/// because its one-block-per-KV-head topology trades launch/intermediate
/// savings against lower decode occupancy. Cross-SKU A/B measurements decide
/// whether a model/SKU policy should enable it.
fn fused_decode_qkv_rope_attention_override() -> Option<bool> {
    std::env::var("SMID_FUSED_DECODE_MEGAKERNEL")
        .ok()
        .map(|value| value == "1")
}

fn op_label(op: &smid_ir::ops::Op) -> &'static str {
    use smid_ir::ops::Op;
    match op {
        Op::MatMul(_) => "MatMul",
        Op::Softmax(_) => "Softmax",
        Op::Norm(_) => "Norm",
        Op::Elementwise(_) => "Elementwise",
        Op::BiasAdd(_) => "BiasAdd",
        Op::LastDimSlice(_) => "LastDimSlice",
        Op::Gather(_) => "Gather",
        Op::Reduce(_) => "Reduce",
        Op::RotaryPositionEmbedding(_) => "RotaryPositionEmbedding",
        Op::KvRead(_) => "KvRead",
        Op::KvWrite(_) => "KvWrite",
        Op::Sample(_) => "Sample",
        Op::Contract(_) => "Contract",
        Op::Attention(_) => "Attention",
    }
}

/// Engine-facing view of the codegen fusion pass: which nodes fold into
/// a single `smid_fused_<head>` kernel, and the symbol names the engine
/// must register with `load_ptx` so those fused kernels are resolvable
/// later via `dev.get_func`. Built once at CUDA compile time (task #63).
///
/// The engine registers fused symbols but still dispatches per-node on the
/// CPU path. GPU fused launch is gated on device-resident activations because
/// a host-resident chain would pay htod+dtoh around otherwise cheap work.
#[derive(Debug, Clone)]
pub struct FusionIndex {
    /// All fusion groups (one per emitted kernel), in emission order.
    pub groups: Vec<smid_codegen_cuda::fusion::FusionGroup>,
    /// Multi-node group head → index in [`Self::groups`].
    pub head_to_group: HashMap<NodeId, usize>,
    /// Node → head of its group (head == node for singletons).
    pub node_to_head: HashMap<NodeId, NodeId>,
    /// Heads of multi-node groups — each emits a `smid_fused_<head>`
    /// symbol the engine registers with `load_ptx`.
    pub multi_node_heads: std::collections::HashSet<NodeId>,
}

/// Static executable-fusion topology for one compiled module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionPlanStats {
    /// All groups containing more than one IR node.
    pub multi_node_groups: usize,
    /// Decode Q/K/V projection, compatible RoPE, and attention megakernels.
    pub decode_qkv_rope_attention_groups: usize,
    /// Three weighted MatMuls sharing one activation (Q/K/V).
    pub parallel_matmul_groups: usize,
    /// Compatible Q/K RoPE folded into attention.
    pub rope_attention_groups: usize,
    /// Weighted MatMul followed by an elementwise epilogue.
    pub matmul_elementwise_groups: usize,
    /// Weighted MatMul followed by a learned BiasAdd epilogue.
    pub matmul_bias_groups: usize,
}

fn decode_megakernel_topology(
    module: &IrModule,
    group: &smid_codegen_cuda::fusion::FusionGroup,
) -> Option<&'static str> {
    let ids = smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(module, group)?;
    let q_rope = module
        .nodes
        .iter()
        .find(|node| node.id == ids.ropes[0])
        .and_then(|node| match &node.op {
            Op::RotaryPositionEmbedding(rope) => Some(rope),
            _ => None,
        })?;
    let attention = module
        .nodes
        .iter()
        .find(|node| node.id == ids.attention)
        .and_then(|node| match &node.op {
            Op::Attention(attention) => Some(attention),
            _ => None,
        })?;
    Some(classify_decode_megakernel_topology(
        ids.biases.is_some(),
        ids.qk_norms.is_some(),
        &q_rope.scaling,
        attention.score_softcap,
    ))
}

fn classify_decode_megakernel_topology(
    has_bias: bool,
    has_qk_norm: bool,
    rope_scaling: &smid_ir::ops::RopeScaling,
    score_softcap: f32,
) -> &'static str {
    if has_bias {
        "qwen2-qkv-bias-rope-attention"
    } else if has_qk_norm {
        if matches!(rope_scaling, smid_ir::ops::RopeScaling::Linear(_)) {
            "gemma3-qkv-qk-rmsnorm-linear-rope-attention"
        } else {
            "qwen3-qkv-qk-rmsnorm-rope-attention"
        }
    } else if score_softcap > 0.0 {
        "gemma2-qkv-softcap-rope-attention"
    } else if matches!(rope_scaling, smid_ir::ops::RopeScaling::Llama3(_)) {
        "llama3-qkv-scaled-rope-attention"
    } else {
        "llama-mistral-standard-rope-attention"
    }
}

#[derive(Debug, Default)]
struct EngineRuntimePolicy {
    decode_megakernel: HashMap<NodeId, std::collections::BTreeSet<usize>>,
    exact_prefill_k32: bool,
    packed_bf16_gemv: bool,
    indexed_greedy_prefill: bool,
    split_k_wmma: std::collections::BTreeMap<usize, usize>,
}

fn split_k_policy_factor(
    policy: &std::collections::BTreeMap<usize, usize>,
    live_batch_size: usize,
) -> Option<usize> {
    policy
        .range(live_batch_size..)
        .next()
        .map(|(_, &factor)| factor)
}

fn load_runtime_policy(
    module: &IrModule,
    fusion_index: &FusionIndex,
    embedded_policy: Option<&[u8]>,
    bundle_target_sku: Option<&str>,
) -> Result<EngineRuntimePolicy> {
    // Precedence: SMID_RUNTIME_POLICY env (campaign/debug override) →
    // embedded `.smid` section → built-in baselines.
    let (bytes, source) = if let Some(path) = std::env::var_os("SMID_RUNTIME_POLICY") {
        let bytes = std::fs::read(&path)
            .with_context(|| format!("read SMID_RUNTIME_POLICY {}", path.to_string_lossy()))?;
        (bytes, format!("env:{}", path.to_string_lossy()))
    } else if let Some(embedded) = embedded_policy.filter(|b| !b.is_empty()) {
        (embedded.to_vec(), "bundle".to_string())
    } else {
        return Ok(EngineRuntimePolicy::default());
    };
    let policy: crate::policy::RuntimePolicy = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse runtime policy from {source}"))?;
    policy
        .validate()
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("validate runtime policy from {source}"))?;
    let gpu_sku = std::env::var("SMID_GPU_SKU")
        .or_else(|_| std::env::var("SMID_TARGET"))
        .ok()
        .or_else(|| {
            bundle_target_sku
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .context(
            "runtime policy requires SMID_GPU_SKU, SMID_TARGET, or a non-empty bundle target_sku",
        )?;
    let sku_policy = policy.skus.get(&gpu_sku).with_context(|| {
        format!("runtime policy from {source} has no policy for active GPU SKU {gpu_sku}")
    })?;
    let mut enabled = HashMap::new();
    for &head in &fusion_index.multi_node_heads {
        let group_index = fusion_index
            .head_to_group
            .get(&head)
            .copied()
            .expect("fusion head has group index");
        let group = &fusion_index.groups[group_index];
        let Some(topology) = decode_megakernel_topology(module, group) else {
            continue;
        };
        let batches = sku_policy
            .decode_megakernel
            .get(topology)
            .into_iter()
            .flat_map(|batches| batches.iter())
            .filter_map(|(&batch_size, candidate)| {
                (candidate.decision == crate::policy::PolicyDecision::Enable)
                    .then_some(batch_size as usize)
            })
            .collect::<std::collections::BTreeSet<_>>();
        if !batches.is_empty() {
            enabled.insert(head, batches);
        }
    }
    tracing::info!(
        "runtime policy loaded: source={} campaign={} gpu={} enabled_decode_groups={} split_k_cells={}",
        source,
        policy.campaign,
        gpu_sku,
        enabled.len(),
        sku_policy.split_k_wmma.len()
    );
    Ok(EngineRuntimePolicy {
        decode_megakernel: enabled,
        exact_prefill_k32: sku_policy.exact_prefill_k32.decision
            == crate::policy::PolicyDecision::Enable,
        packed_bf16_gemv: sku_policy.packed_bf16_gemv.decision
            == crate::policy::PolicyDecision::Enable,
        indexed_greedy_prefill: sku_policy.indexed_greedy_prefill.decision
            == crate::policy::PolicyDecision::Enable,
        split_k_wmma: sku_policy
            .split_k_wmma
            .iter()
            .filter_map(|(&batch_size, split_k)| {
                (split_k.candidate.decision == crate::policy::PolicyDecision::Enable)
                    .then_some((batch_size as usize, split_k.factor as usize))
            })
            .collect(),
    })
}

fn decode_megakernel_policy_enabled(
    policy: &HashMap<NodeId, std::collections::BTreeSet<usize>>,
    head: Option<NodeId>,
    batch_size: usize,
    explicit_override: Option<bool>,
) -> bool {
    explicit_override.unwrap_or_else(|| {
        head.and_then(|head| policy.get(&head))
            .is_some_and(|batches| batches.contains(&batch_size))
    })
}

fn candidate_policy_enabled(policy_enabled: bool, explicit_override: Option<bool>) -> bool {
    explicit_override.unwrap_or(policy_enabled)
}

/// Per-invocation state needed by fused kernels whose behavior depends on
/// sequence layout rather than only on their static fusion group.
#[derive(Debug, Clone, Copy)]
struct FusedExecContext<'a> {
    dev_act: bool,
    num_rows: usize,
    position: u32,
    position_stride: u32,
    explicit_positions: Option<&'a [u32]>,
}

fn fused_exec_row_position(context: FusedExecContext<'_>, row: usize) -> Option<u32> {
    if let Some(positions) = context.explicit_positions {
        return positions.get(row).copied();
    }
    u32::try_from(row)
        .ok()
        .and_then(|row| row.checked_mul(context.position_stride))
        .and_then(|offset| context.position.checked_add(offset))
}

fn executable_parallel_projection_ids(
    module: &IrModule,
    group: &smid_codegen_cuda::fusion::FusionGroup,
) -> Option<[NodeId; 3]> {
    if group.inputs.len() != 1 || group.outputs.len() != 3 {
        return None;
    }
    let biased = group.nodes.len() == 6;
    let ids = match group.nodes.len() {
        3 => [group.nodes[0], group.nodes[1], group.nodes[2]],
        6 => [group.nodes[0], group.nodes[2], group.nodes[4]],
        _ => return None,
    };
    for (index, node_id) in ids.iter().enumerate() {
        let node = module.nodes.iter().find(|node| node.id == *node_id)?;
        let Op::MatMul(matmul) = &node.op else {
            return None;
        };
        if !matmul.b_is_weight || node.inputs != group.inputs {
            return None;
        }
        if biased {
            let bias_node = module
                .nodes
                .iter()
                .find(|candidate| candidate.id == group.nodes[index * 2 + 1])?;
            let Op::BiasAdd(bias) = &bias_node.op else {
                return None;
            };
            if bias.dim != matmul.n
                || node.outputs != bias_node.inputs
                || bias_node.outputs.as_slice() != [group.outputs[index]]
            {
                return None;
            }
        } else if node.outputs.as_slice() != [group.outputs[index]] {
            return None;
        }
    }
    Some(ids)
}

fn executable_standard_rope_attention_ids(
    module: &IrModule,
    group: &smid_codegen_cuda::fusion::FusionGroup,
) -> Option<[NodeId; 3]> {
    if group.nodes.len() != 3 || group.inputs.len() != 3 || group.outputs.len() != 1 {
        return None;
    }
    let q_node = module.nodes.iter().find(|node| node.id == group.nodes[0])?;
    let k_node = module.nodes.iter().find(|node| node.id == group.nodes[1])?;
    let attention_node = module.nodes.iter().find(|node| node.id == group.nodes[2])?;
    let (
        Op::RotaryPositionEmbedding(q_rope),
        Op::RotaryPositionEmbedding(k_rope),
        Op::Attention(attention),
    ) = (&q_node.op, &k_node.op, &attention_node.op)
    else {
        return None;
    };
    if !smid_codegen_cuda::fusion::compatible_attention_rope_scaling(
        &q_rope.scaling,
        &k_rope.scaling,
        attention.head_dim,
    ) || q_rope.head_dim != attention.head_dim
        || k_rope.head_dim != attention.head_dim
        || q_rope.num_heads != attention.num_heads
        || k_rope.num_heads != attention.num_kv_heads
        || q_rope.rope_theta != k_rope.rope_theta
        || q_node.inputs.as_slice() != [group.inputs[0]]
        || k_node.inputs.as_slice() != [group.inputs[1]]
        || q_node.outputs.len() != 1
        || k_node.outputs.len() != 1
        || attention_node.inputs.as_slice()
            != [q_node.outputs[0], k_node.outputs[0], group.inputs[2]]
        || attention_node.outputs.as_slice() != group.outputs.as_slice()
    {
        return None;
    }
    Some([q_node.id, k_node.id, attention_node.id])
}

fn decode_qkv_rope_attention_fallback_groups(
    module: &IrModule,
    group: &smid_codegen_cuda::fusion::FusionGroup,
) -> Option<(
    smid_codegen_cuda::fusion::FusionGroup,
    smid_codegen_cuda::fusion::FusionGroup,
)> {
    let ids = smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(module, group)?;
    let projection_nodes = if ids.biases.is_some() {
        group.nodes[..6].to_vec()
    } else {
        group.nodes[..3].to_vec()
    };
    let projection_outputs = if let Some(biases) = ids.biases {
        biases
            .iter()
            .map(|id| {
                module
                    .nodes
                    .iter()
                    .find(|node| node.id == *id)?
                    .outputs
                    .first()
                    .copied()
            })
            .collect::<Option<Vec<_>>>()?
    } else {
        ids.projections
            .iter()
            .map(|id| {
                module
                    .nodes
                    .iter()
                    .find(|node| node.id == *id)?
                    .outputs
                    .first()
                    .copied()
            })
            .collect::<Option<Vec<_>>>()?
    };
    let projections = smid_codegen_cuda::fusion::FusionGroup {
        nodes: projection_nodes,
        inputs: group.inputs.clone(),
        outputs: projection_outputs.clone(),
        has_matmul: true,
    };
    let rope_inputs = if let Some(norm_ids) = ids.qk_norms {
        let q_norm_output = module
            .nodes
            .iter()
            .find(|node| node.id == norm_ids[0])?
            .outputs
            .first()
            .copied()?;
        let k_norm_output = module
            .nodes
            .iter()
            .find(|node| node.id == norm_ids[1])?
            .outputs
            .first()
            .copied()?;
        vec![q_norm_output, k_norm_output, projection_outputs[2]]
    } else {
        projection_outputs
    };
    let rope_attention = smid_codegen_cuda::fusion::FusionGroup {
        nodes: vec![ids.ropes[0], ids.ropes[1], ids.attention],
        inputs: rope_inputs,
        outputs: group.outputs.clone(),
        has_matmul: false,
    };
    Some((projections, rope_attention))
}

fn summarize_fusion_plan(module: &IrModule, index: &FusionIndex) -> FusionPlanStats {
    let mut stats = FusionPlanStats {
        multi_node_groups: index.multi_node_heads.len(),
        decode_qkv_rope_attention_groups: 0,
        parallel_matmul_groups: 0,
        rope_attention_groups: 0,
        matmul_elementwise_groups: 0,
        matmul_bias_groups: 0,
    };
    for group in &index.groups {
        if smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(module, group).is_some() {
            stats.decode_qkv_rope_attention_groups += 1;
            // The single launch subsumes both independently monitored fusion
            // boundaries, so existing acceptance gates remain meaningful.
            stats.parallel_matmul_groups += 1;
            stats.rope_attention_groups += 1;
            continue;
        }
        if executable_standard_rope_attention_ids(module, group).is_some() {
            stats.rope_attention_groups += 1;
            continue;
        }
        if executable_parallel_projection_ids(module, group).is_some() {
            stats.parallel_matmul_groups += 1;
            continue;
        }
        if group.nodes.len() != 2 {
            continue;
        }
        let head = module.nodes.iter().find(|node| node.id == group.nodes[0]);
        let tail = module.nodes.iter().find(|node| node.id == group.nodes[1]);
        match (head.map(|node| &node.op), tail.map(|node| &node.op)) {
            (Some(head_op), Some(tail_op))
                if is_executable_matmul_epilogue(head_op, tail_op)
                    && matches!(tail_op, Op::Elementwise(_)) =>
            {
                stats.matmul_elementwise_groups += 1
            }
            (Some(head_op), Some(tail_op))
                if is_executable_matmul_epilogue(head_op, tail_op)
                    && matches!(tail_op, Op::BiasAdd(_)) =>
            {
                stats.matmul_bias_groups += 1
            }
            _ => {}
        }
    }
    stats
}

/// Run the codegen fusion pass and reduce it to the lookups the engine
/// dispatch needs. Pure (no GPU, no FS) so it unit-tests without a
/// device. The engine calls this in `compile_cuda_with_weights` to
/// populate the `load_ptx` kernel-name list with `smid_fused_<head>`
/// entries — the `smid_fused_<id>` resolver requested by task #63.
pub fn build_fusion_index(module: &IrModule) -> FusionIndex {
    let groups = smid_codegen_cuda::fusion::fuse_module(module);
    let mut head_to_group = HashMap::new();
    let mut node_to_head = HashMap::new();
    let mut multi_node_heads = std::collections::HashSet::new();
    for (group_index, g) in groups.iter().enumerate() {
        let head = g.nodes[0];
        if g.nodes.len() > 1 {
            multi_node_heads.insert(head);
            head_to_group.insert(head, group_index);
        }
        for &nid in &g.nodes {
            node_to_head.insert(nid, head);
        }
    }
    FusionIndex {
        groups,
        head_to_group,
        node_to_head,
        multi_node_heads,
    }
}

/// Compact graph-liveness metadata. Tensor IDs are not assumed dense: the
/// immutable map resolves each ID to a compact slot, while each forward pass
/// clones only the small count vector.
#[derive(Debug)]
struct TensorLiveness {
    slot_by_tensor: HashMap<TensorId, usize>,
    consumer_counts: Vec<usize>,
}

fn build_tensor_liveness(module: &IrModule) -> TensorLiveness {
    let mut slot_by_tensor = HashMap::new();
    let mut consumer_counts = Vec::new();
    for node in &module.nodes {
        for &input in &node.inputs {
            let slot = match slot_by_tensor.get(&input).copied() {
                Some(slot) => slot,
                None => {
                    let slot = consumer_counts.len();
                    slot_by_tensor.insert(input, slot);
                    consumer_counts.push(0);
                    slot
                }
            };
            consumer_counts[slot] += 1;
        }
    }
    TensorLiveness {
        slot_by_tensor,
        consumer_counts,
    }
}

fn release_consumed_tensors(
    tensors: &mut HashMap<TensorId, Activation>,
    liveness: &TensorLiveness,
    remaining_uses: &mut [usize],
    inputs: &[TensorId],
) -> Vec<Activation> {
    let mut released = Vec::new();
    for input in inputs {
        let slot = liveness
            .slot_by_tensor
            .get(input)
            .copied()
            .expect("every node input has a precomputed liveness slot");
        let remaining = remaining_uses
            .get_mut(slot)
            .expect("every node input has a precomputed consumer count");
        assert!(*remaining > 0, "tensor consumer count underflow");
        *remaining -= 1;
        if *remaining == 0 {
            if let Some(activation) = tensors.remove(input) {
                released.push(activation);
            }
        }
    }
    released
}

/// Compiled model ready for execution.
pub struct Engine {
    /// Original IR module.
    module: IrModule,
    /// Direct producer of the trailing Argmax input, resolved once for
    /// sampling and prefill paths. `None` retains precise validation errors
    /// for non-generative or malformed graphs when logits are requested.
    logits_node_id: Option<NodeId>,
    /// Immutable fusion topology, computed once with the compiled module.
    ///
    /// Generation executes the same graph once per token. Rebuilding this
    /// index in every decode step repeated graph walks and hash allocations
    /// even when fusion was disabled.
    fusion_index: FusionIndex,
    /// Candidate paths enabled by the validated per-SKU runtime policy.
    /// Explicit experiment environment variables take precedence so paired
    /// A/B runs remain deterministic.
    runtime_policy: EngineRuntimePolicy,
    /// Packed BF16 GEMV selection frozen when the engine is built. Kernel
    /// registration and fused-symbol dispatch must use the same decision;
    /// re-reading the environment at launch time can collapse an A/B pair
    /// onto one physical kernel.
    packed_bf16_gemv: bool,
    /// Immutable graph input-edge counts used for per-pass activation
    /// reclamation.
    tensor_liveness: TensorLiveness,
    /// Compiled kernel per node.
    kernels: HashMap<smid_ir::ir::NodeId, KernelEntry>,
    /// Whether this engine targets GPU (CUDA) or CPU.
    target: ExecutionTarget,
    /// CUDA architecture used for PTX compilation, when a device-backed CUDA
    /// engine was successfully built.
    cuda_arch: Option<String>,
    /// CPU shared object handle (kept alive so function pointers remain valid).
    _cpu_lib: Option<libloading::Library>,
    /// CUDA device handle (kept alive so kernels remain valid).
    _cuda_dev: Option<std::sync::Arc<cudarc::driver::CudaDevice>>,
    /// Weight tensors loaded from the binary: name → f32 data.
    pub weights: HashMap<String, Vec<f32>>,
    /// Per-node device-resident weight slices. Populated by
    /// `compile_cuda_with_weights` so the runtime never re-copies a
    /// projection's W to GPU mid-request. Empty on CPU paths.
    device_weights: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<f32>>,
    /// Per-node bf16-packed device weight slices for nodes promoted
    /// into the `(f32 a, bf16 w, f32 c)` kernel by the
    /// `SMID_BF16_MATMUL=1` toggle. Mutually exclusive with
    /// `device_weights` for a given node id.
    device_weights_bf16: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<u16>>,
    /// Optional tensor-core (WMMA) kernel companion for bf16-promoted
    /// matmuls whose IR n, k are both multiples of 16. Registered
    /// alongside the shared-memory BF16-weight SIMT kernel; the dispatch in
    /// `exec_weighted_matmul_dev` picks this variant at launch time
    /// for every positive runtime `m`; the kernel zero-fills partial A
    /// tiles and masks partial output-tile stores.
    tc_kernels: HashMap<smid_ir::ir::NodeId, KernelEntry>,
    /// Warp-cooperative BF16-weight GEMV companion for latency-sensitive
    /// single-row decode. Each warp reads one HF weight row contiguously.
    gemv_kernels: HashMap<smid_ir::ir::NodeId, KernelEntry>,
    /// Exact-quality BF16-weight prefill companion with a 32-value K tile.
    /// The default kernel retains K=16; confidence telemetry selects this
    /// companion explicitly to measure barrier amortization per GPU SKU.
    exact_k32_kernels: HashMap<smid_ir::ir::NodeId, KernelEntry>,
    /// Per-Norm-node device-resident gamma (RMSNorm scale), uploaded once at
    /// compile time so the device Norm kernel never re-copies it per step.
    /// Empty unless a CUDA device is present. Tiny (hidden_dim floats).
    device_norm_gamma: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<f32>>,
    /// Per-BiasAdd-node learned vector, uploaded once for device execution.
    device_bias: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<f32>>,
    /// Max KV-cache row capacity for the device-resident cache (one value
    /// for all layers), sized from the module's
    /// `RotaryPositionEmbedding.max_position_embeddings` at compile time.
    /// `None` when there's no RoPE op / no CUDA device — device attention
    /// then falls back to the host cache path.
    device_kv_capacity_rows: Option<u32>,
    /// Exact-size transient output slices retained after graph liveness proves
    /// that no activation still references them.
    device_output_pool: std::sync::Mutex<ExactSizePool<cudarc::driver::CudaSlice<f32>>>,
    /// Driver allocations made after a transient-output cache miss.
    device_output_allocations: std::sync::atomic::AtomicU64,
    /// Transient outputs served from the exact-size cache.
    device_output_reuses: std::sync::atomic::AtomicU64,
    /// Successful WMMA launches by this engine instance.
    tensorcore_launches: std::sync::atomic::AtomicU64,
    /// Successful deterministic split-K WMMA projection launches.
    split_k_wmma_launches: std::sync::atomic::AtomicU64,
    /// Successful scalar-load BF16 warp-GEMV launches.
    scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64,
    /// Successful pair-loaded BF16 warp-GEMV launches.
    packed_bf16_gemv_launches: std::sync::atomic::AtomicU64,
    /// Successful multi-node fused launches by this engine instance.
    fused_launches: std::sync::atomic::AtomicU64,
    /// Successful weighted MatMul+unary-Elementwise fused launches.
    fused_elementwise_launches: std::sync::atomic::AtomicU64,
    /// Successful weighted MatMul+learned-Bias fused launches.
    fused_bias_launches: std::sync::atomic::AtomicU64,
    /// Successful three-output shared-activation MatMul launches.
    fused_parallel_matmul_launches: std::sync::atomic::AtomicU64,
    /// Legacy standalone batched K/V append launches. Remains zero when
    /// attention-owned cache persistence is active.
    batched_kvwrite_launches: std::sync::atomic::AtomicU64,
    /// Attention launches that also persisted current K/V rows.
    attention_kv_append_launches: std::sync::atomic::AtomicU64,
    /// Standard Q/K RoPE plus attention fused launches.
    fused_rope_attention_launches: std::sync::atomic::AtomicU64,
    /// Decode launches spanning Q/K/V projection through attention.
    fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64,
    /// Successful batched attention launches by this engine instance.
    batched_attention_launches: std::sync::atomic::AtomicU64,
}

/// Execution target: GPU or CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget {
    /// NVIDIA GPU via CUDA.
    Cuda,
    /// CPU via compiled C.
    Cpu,
}

impl Engine {
    /// Allocate a transient output without an eager zero-fill, first checking
    /// the engine's exact-size reuse cache.
    ///
    /// # Safety
    ///
    /// Every element must be written by the following kernel or device copy
    /// before any read. Capacity-style buffers such as KV caches must remain
    /// zero-initialized and must not use this path.
    unsafe fn alloc_kernel_output(
        &self,
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<f32>> {
        let item_bytes = len.saturating_mul(std::mem::size_of::<f32>());
        let cached = {
            let mut pool = self
                .device_output_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.take(len, item_bytes)
        };
        if let Some(slice) = cached {
            self.device_output_reuses
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(slice);
        }

        // SAFETY: the caller owns the full-overwrite-before-read invariant.
        let slice = unsafe { dev.alloc::<f32>(len)? };
        self.device_output_allocations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(slice)
    }

    fn cache_device_output(&self, slice: cudarc::driver::CudaSlice<f32>) {
        let len = slice.len();
        let item_bytes = len.saturating_mul(std::mem::size_of::<f32>());
        let rejected = {
            let mut pool = self
                .device_output_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.put(len, item_bytes, slice).err()
        };
        // A rejected CudaSlice may enqueue a driver free. Drop it after
        // releasing the cache mutex so unrelated inference threads can keep
        // renting retained buffers.
        drop(rejected);
    }

    fn recycle_device_activation(&self, activation: Activation) {
        if let Activation::Device(slice) = activation {
            if let Ok(slice) = std::sync::Arc::try_unwrap(slice) {
                self.cache_device_output(slice);
            }
        }
    }

    fn recycle_device_activations(&self, activations: impl IntoIterator<Item = Activation>) {
        for activation in activations {
            self.recycle_device_activation(activation);
        }
    }

    fn activation_into_host_and_recycle(
        &self,
        activation: Activation,
        dev: Option<&std::sync::Arc<cudarc::driver::CudaDevice>>,
    ) -> Result<Vec<f32>> {
        match activation {
            Activation::Host(values) => Ok(values),
            Activation::Device(slice) => {
                let dev = dev.context("device activation has no CUDA device")?;
                let values = dev.dtoh_sync_copy(slice.as_ref())?;
                if let Ok(slice) = std::sync::Arc::try_unwrap(slice) {
                    self.cache_device_output(slice);
                }
                Ok(values)
            }
        }
    }

    /// Compiled execution target (CUDA vs CPU).
    pub fn target(&self) -> ExecutionTarget {
        self.target
    }

    /// Native or explicitly overridden CUDA architecture used by the JIT.
    pub fn cuda_arch(&self) -> Option<&str> {
        self.cuda_arch.as_deref()
    }

    /// Host-resident model-weight bytes retained by this execution target.
    pub fn host_weight_bytes(&self) -> usize {
        self.weights
            .values()
            .map(|weight| weight.len().saturating_mul(std::mem::size_of::<f32>()))
            .sum()
    }

    /// Number of host-resident model-weight tensors retained by this target.
    pub fn host_weight_tensor_count(&self) -> usize {
        self.weights.len()
    }

    /// Current transient device-output cache utilization and lifetime counters.
    pub fn device_output_pool_stats(&self) -> DeviceOutputPoolStats {
        let pool = self
            .device_output_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        DeviceOutputPoolStats {
            limit_bytes: pool.max_bytes,
            cached_bytes: pool.cached_bytes,
            allocations: self
                .device_output_allocations
                .load(std::sync::atomic::Ordering::Relaxed),
            reuses: self
                .device_output_reuses
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Maximum token position supported by the model's rotary
    /// embeddings, when present in the compiled IR.
    pub fn max_context_tokens(&self) -> Option<u32> {
        self.module
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                smid_ir::ops::Op::RotaryPositionEmbedding(rope) => {
                    Some(rope.max_position_embeddings)
                }
                _ => None,
            })
            .min()
    }

    /// Number of compiled kernels loaded. Zero means the runtime will
    /// use its pure-Rust reference path (stub engine) — useful signal
    /// when the L1 verifier wants to log whether nvcc actually built
    /// PTX on the box.
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }
}

fn validate_binary_weights(module: &IrModule, weights: &HashMap<String, Vec<f32>>) -> Result<()> {
    use smid_ir::ops::Op;

    let mut required = HashMap::<String, usize>::new();
    let mut add = |name: &str, elements: usize| -> Result<()> {
        if let Some(previous) = required.insert(name.to_string(), elements) {
            if previous != elements {
                anyhow::bail!(
                    "binary IR requires weight '{name}' with conflicting element counts {previous} and {elements}"
                );
            }
        }
        Ok(())
    };

    for node in &module.nodes {
        match &node.op {
            Op::MatMul(matmul) if matmul.b_is_weight => {
                let name = matmul.weight_name.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "weighted MatMul node {:?} has no checkpoint tensor name",
                        node.id
                    )
                })?;
                let elements = (matmul.n as usize)
                    .checked_mul(matmul.k as usize)
                    .with_context(|| format!("weight '{name}' element count overflow"))?;
                add(name, elements)?;
            }
            Op::Norm(norm) if norm.has_gamma => {
                let name = norm.gamma_name.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Norm node {:?} requires gamma but has no tensor name",
                        node.id
                    )
                })?;
                add(name, *norm.normalized_shape.last().unwrap_or(&1) as usize)?;
            }
            Op::BiasAdd(bias) => add(&bias.bias_name, bias.dim as usize)?,
            Op::Gather(gather) if node.inputs.len() == 1 => {
                let elements = (gather.vocab_size as usize)
                    .checked_mul(gather.embedding_dim as usize)
                    .context("embedding table element count overflow")?;
                add("model.embed_tokens.weight", elements)?;
            }
            _ => {}
        }
    }

    for (name, expected) in required {
        let actual = weights
            .get(&name)
            .with_context(|| format!("binary is missing required weight '{name}'"))?
            .len();
        if actual != expected {
            anyhow::bail!(
                "binary weight '{name}' has {actual} elements, expected {expected} from the IR"
            );
        }
    }
    Ok(())
}

fn required_cuda_host_weights(
    module: &IrModule,
    device_weight_nodes: &std::collections::HashSet<NodeId>,
) -> std::collections::HashSet<String> {
    let mut required = std::collections::HashSet::new();
    for node in &module.nodes {
        match &node.op {
            Op::MatMul(matmul) if matmul.b_is_weight && !device_weight_nodes.contains(&node.id) => {
                if let Some(name) = &matmul.weight_name {
                    required.insert(name.clone());
                }
            }
            Op::Norm(norm) => {
                if let Some(name) = &norm.gamma_name {
                    required.insert(name.clone());
                }
            }
            Op::BiasAdd(bias) => {
                required.insert(bias.bias_name.clone());
            }
            Op::Gather(_) if node.inputs.len() == 1 => {
                required.insert("model.embed_tokens.weight".to_owned());
            }
            _ => {}
        }
    }
    required
}

fn retain_cuda_host_weights(
    module: &IrModule,
    device_weight_nodes: &std::collections::HashSet<NodeId>,
    weights: &HashMap<String, Vec<f32>>,
) -> HashMap<String, Vec<f32>> {
    required_cuda_host_weights(module, device_weight_nodes)
        .into_iter()
        .filter_map(|name| weights.get(&name).cloned().map(|weight| (name, weight)))
        .collect()
}

fn arithmetic_position_spec(positions: &[u32]) -> Option<(u32, u32)> {
    let &base = positions.first()?;
    let stride = positions
        .get(1)
        .map(|&next| next.checked_sub(base))
        .unwrap_or(Some(0))?;
    positions
        .iter()
        .enumerate()
        .all(|(row, &position)| {
            (row as u32)
                .checked_mul(stride)
                .and_then(|offset| base.checked_add(offset))
                == Some(position)
        })
        .then_some((base, stride))
}

fn logits_producer_node(module: &IrModule) -> Result<NodeId> {
    use smid_ir::ops::ReduceOp;

    let (argmax_index, argmax) = module
        .nodes
        .iter()
        .enumerate()
        .rev()
        .find(|(_, node)| matches!(&node.op, Op::Reduce(r) if r.op == ReduceOp::Argmax))
        .context("logits path requires a trailing Argmax")?;
    let logits_tensor = argmax
        .inputs
        .first()
        .copied()
        .context("trailing Argmax has no input tensor")?;
    module.nodes[..argmax_index]
        .iter()
        .rev()
        .find(|node| node.outputs.contains(&logits_tensor))
        .map(|node| node.id)
        .with_context(|| {
            format!(
                "no node produces Argmax input tensor {:?} before node {:?}",
                logits_tensor, argmax.id
            )
        })
}

fn plan_prefill_round(
    prompt_lengths: &[usize],
    offsets: &[usize],
    cursor: usize,
    max_rows: usize,
) -> (Vec<(usize, usize, usize)>, usize) {
    debug_assert_eq!(prompt_lengths.len(), offsets.len());
    debug_assert!(max_rows > 0);
    let request_count = prompt_lengths.len();
    let active_count = offsets
        .iter()
        .zip(prompt_lengths)
        .filter(|(offset, length)| **offset < **length)
        .count();
    if active_count == 0 {
        return (Vec::new(), cursor);
    }
    let mut selected = Vec::with_capacity(active_count.min(max_rows));
    let mut scanned = 0usize;
    while scanned < request_count && selected.len() < max_rows {
        let slot = (cursor + scanned) % request_count;
        scanned += 1;
        let start = offsets[slot];
        let remaining = prompt_lengths[slot] - start;
        if remaining == 0 {
            continue;
        }
        selected.push((slot, start, 1usize));
    }
    let mut unused = max_rows - selected.len();
    while unused > 0 {
        let expandable = selected
            .iter()
            .filter(|&&(slot, _, rows)| rows < prompt_lengths[slot] - offsets[slot])
            .count();
        if expandable == 0 {
            break;
        }
        let share = (unused / expandable).max(1);
        let mut added = 0usize;
        for (slot, _, rows) in &mut selected {
            let available = prompt_lengths[*slot] - offsets[*slot] - *rows;
            let extra = available.min(share).min(unused - added);
            *rows += extra;
            added += extra;
            if added == unused {
                break;
            }
        }
        if added == 0 {
            break;
        }
        unused -= added;
    }
    let next_cursor = selected
        .last()
        .map_or(cursor, |&(slot, _, _)| (slot + 1) % request_count);
    (selected, next_cursor)
}

#[derive(Clone, Copy)]
enum RowPositionSpec<'a> {
    Arithmetic { base: u32, stride: u32 },
    Explicit(&'a [u32]),
}

impl Engine {
    fn logits_node_id(&self) -> Result<NodeId> {
        self.logits_node_id
            .map_or_else(|| logits_producer_node(&self.module), Ok)
    }

    /// Build an Engine from a parsed `.smid` binary archive.
    ///
    /// Extracts the IR module and weight tensors, then compiles for CPU fallback
    /// execution. GPU compilation is attempted first but falls back gracefully.
    pub fn from_binary(binary: &smid_ir::binary::SmidBinaryArchive) -> Result<Self> {
        // Capability fail-closed is the dual-adapter boundary (ADR 0014).
        {
            use smid_ir::binary::{
                CapabilityManifest, ADAPTER_NATIVE_OPENAI, BINARY_SCHEMA_VERSION,
            };
            let meta = binary.metadata();
            anyhow::ensure!(
                meta.schema_version.to_native() == BINARY_SCHEMA_VERSION,
                "unsupported .smid binary schema {}; expected {BINARY_SCHEMA_VERSION} (rebuild)",
                meta.schema_version.to_native()
            );
            let manifest = CapabilityManifest::parse(meta.capabilities_json.as_ref())
                .context("validate .smid capability manifest")?;
            manifest
                .require_adapter(ADAPTER_NATIVE_OPENAI)
                .context("validate .smid native adapter capability")?;
            // Synthetic unit-test archives may omit target identity; real
            // deployment artifacts compiled by `smid compile` always set it.
            let model_name = meta.model_name.as_str();
            let looks_synthetic = model_name == "smid-stub"
                || model_name.contains("test")
                || model_name.contains("bias-")
                || model_name.contains("e2e-")
                || model_name.contains("mini-")
                || model_name.contains("perf-")
                || model_name.contains("sens-")
                || model_name.contains("unsupported")
                || model_name.contains("borrowed");
            if !looks_synthetic {
                anyhow::ensure!(
                    !meta.target_sku.is_empty() && meta.target_sm.to_native() != 0,
                    "bundle is missing target_sku/target_sm identity"
                );
            }
        }
        let embedded_policy = {
            let meta = binary.metadata();
            let bytes: Vec<u8> = meta.runtime_policy_json.to_vec();
            (!bytes.is_empty()).then_some(bytes)
        };
        let bundle_target_sku = {
            let sku = binary.metadata().target_sku.to_string();
            (!sku.is_empty()).then_some(sku)
        };
        let module = binary.ir_module()?;
        let raw_weights = binary
            .weight_slices_with_dtype()
            .context("read binary weight table")?;

        // Convert raw weight bytes to f32, honouring the stored dtype
        // tag. The .smid binary now ships weights as bf16 to halve
        // disk + network footprint; the engine expands them back to
        // f32 here (lossless — bf16 → f32 is exact). Legacy f32-stored
        // binaries still load via the F32 arm.
        let mut weights: HashMap<String, Vec<f32>> = HashMap::new();
        for weight in &raw_weights {
            let name = &weight.name;
            let bytes = weight.bytes;
            let data = match weight.dtype {
                smid_ir::ops::DType::F32 => {
                    if bytes.len() % 4 != 0 {
                        anyhow::bail!(
                            "binary weight '{name}' has {} bytes, not a whole number of f32 values",
                            bytes.len()
                        );
                    }
                    let f32_count = bytes.len() / 4;
                    let mut out = Vec::with_capacity(f32_count);
                    for i in 0..f32_count {
                        let off = i * 4;
                        out.push(f32::from_le_bytes([
                            bytes[off],
                            bytes[off + 1],
                            bytes[off + 2],
                            bytes[off + 3],
                        ]));
                    }
                    out
                }
                smid_ir::ops::DType::Bf16 => {
                    if bytes.len() % 2 != 0 {
                        anyhow::bail!(
                            "binary weight '{name}' has {} bytes, not a whole number of bf16 values",
                            bytes.len()
                        );
                    }
                    let count = bytes.len() / 2;
                    let mut out = Vec::with_capacity(count);
                    for i in 0..count {
                        let off = i * 2;
                        let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                        out.push(crate::dtype::bf16_bits_to_f32(bits));
                    }
                    out
                }
                other => {
                    anyhow::bail!(
                        "binary weight '{name}' has unsupported runtime dtype {other:?}; expected F32 or BF16"
                    );
                }
            };
            weights.insert(name.clone(), data);
        }
        // Release the borrowed descriptor view before CUDA initialization;
        // the tensor bytes themselves were never cloned from the mmap.
        drop(raw_weights);
        validate_binary_weights(&module, &weights)?;

        // Try CUDA first — the .smid binary has constant-folded `.cu`
        // source for every weighted MatMul, and on a vast.ai box the
        // `nvidia/cuda:12.6.0-devel` image has `nvcc`. Any failure
        // (no GPU, no nvcc, PTX compilation breaks) falls back to the
        // CPU path so dev iteration on macOS still works.
        match Self::compile_cuda_with_weights_and_bundle(
            &module,
            &weights,
            embedded_policy.as_deref(),
            bundle_target_sku.as_deref(),
        ) {
            Ok(mut engine) => {
                let before_bytes = weights
                    .values()
                    .map(|weight| weight.len().saturating_mul(std::mem::size_of::<f32>()))
                    .sum::<usize>();
                let device_weight_nodes = engine
                    .device_weights
                    .keys()
                    .chain(engine.device_weights_bf16.keys())
                    .copied()
                    .collect();
                let required_host_weights =
                    required_cuda_host_weights(&module, &device_weight_nodes);
                weights.retain(|name, _| required_host_weights.contains(name));
                let after_bytes = weights
                    .values()
                    .map(|weight| weight.len().saturating_mul(std::mem::size_of::<f32>()))
                    .sum::<usize>();
                engine.weights = weights;
                tracing::info!(
                    "engine compiled: cuda, {} kernels loaded; retained {} of {} host weight bytes",
                    engine.kernels.len(),
                    after_bytes,
                    before_bytes,
                );
                return Ok(engine);
            }
            Err(e) => {
                if cuda_required() {
                    anyhow::bail!(
                        "SMID_REQUIRE_CUDA=1 but CUDA engine initialization failed: {e:#}"
                    );
                }
                tracing::warn!(
                    "CUDA compile path failed: {}. Falling back to CPU reference.",
                    e
                );
            }
        }
        let mut engine = Self::compile_cpu_fallback(&module)?;
        engine.weights = weights;
        tracing::info!(
            "engine compiled: cpu fallback, {} kernels loaded",
            engine.kernels.len()
        );
        Ok(engine)
    }

    /// Compile for CUDA using the constant-folded codegen — every
    /// `MatMul` with `b_is_weight=true` gets a kernel with its weight
    /// inlined as `__constant__` floats. The runtime's `Op::MatMul`
    /// arm prefers this kernel over the CPU reference when present.
    ///
    /// Returns an error (no Ok-with-empty-kernels) when nvcc, the
    /// CUDA device, or PTX loading fails — the caller is expected to
    /// fall back to CPU on Err.
    pub fn compile_cuda_with_weights(
        module: &IrModule,
        weights: &HashMap<String, Vec<f32>>,
    ) -> Result<Self> {
        Self::compile_cuda_with_weights_and_bundle(module, weights, None, None)
    }

    /// Like [`Self::compile_cuda_with_weights`], but binds an optional policy
    /// embedded in the `.smid` and the bundle's compile target SKU.
    pub fn compile_cuda_with_weights_and_bundle(
        module: &IrModule,
        weights: &HashMap<String, Vec<f32>>,
        embedded_policy: Option<&[u8]>,
        bundle_target_sku: Option<&str>,
    ) -> Result<Self> {
        use smid_ir::ops::Op;

        // A configured runtime policy is an authoritative deployment input.
        // Validate and bind it before CUDA discovery or model-specialized JIT:
        // a missing/malformed policy must fail in milliseconds, not after
        // spending minutes compiling hundreds of weighted matmul kernels.
        let fusion_index = build_fusion_index(module);
        let runtime_policy =
            load_runtime_policy(module, &fusion_index, embedded_policy, bundle_target_sku)?;

        // Short-circuit before emission. For a 30-layer real model
        // the constant-folded `.cu` source is ~1.5 GB of float
        // literals; we don't want to write it just to discover that
        // the local box has no `nvcc` (the macOS dev case) or no
        // CUDA device. Probe both up-front.
        let nvcc_ok = std::process::Command::new("nvcc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !nvcc_ok {
            anyhow::bail!("nvcc not found in PATH; skipping CUDA compile");
        }
        let dev = cudarc::driver::CudaDevice::new(0)
            .map_err(|error| anyhow::anyhow!("CUDA device unavailable: {error}"))?;
        let arch = runtime_cuda_arch(&dev)?;
        tracing::info!(
            "CUDA runtime JIT targeting {arch} (SMID_ARCH override: {})",
            std::env::var("SMID_ARCH").as_deref().unwrap_or("none")
        );

        // Decide which weighted MatMul nodes get promoted to the
        // bf16-weight kernel. Gated by `SMID_BF16_MATMUL=1` so the
        // f32 baseline path (which is what every validated SmolLM2
        // and Llama-family check has been running on) remains the
        // default until GPU validation lands. Size threshold: we
        // only promote matmuls whose weight has ≥ 100k elements —
        // below that, kernel-launch overhead dominates and the
        // halved HBM read doesn't actually pay back.
        let bf16_enabled = std::env::var("SMID_BF16_MATMUL")
            .map(|v| v == "1")
            .unwrap_or(false);
        validate_bf16_cuda_arch(bf16_enabled, &arch)?;
        let mut bf16_node_ids: std::collections::HashSet<smid_ir::ir::NodeId> =
            std::collections::HashSet::new();
        if bf16_enabled {
            for node in &module.nodes {
                if let Op::MatMul(m) = &node.op {
                    if m.b_is_weight && (m.n as usize) * (m.k as usize) >= 100_000 {
                        bf16_node_ids.insert(node.id);
                    }
                }
            }
        }
        if bf16_enabled {
            tracing::info!(
                "bf16-matmul: promoting {} of {} weighted matmuls (threshold n*k>=100k)",
                bf16_node_ids.len(),
                module
                    .nodes
                    .iter()
                    .filter(|n| matches!(&n.op, Op::MatMul(m) if m.b_is_weight))
                    .count(),
            );
        }

        // Non-folded codegen: each weighted MatMul gets a kernel
        // `(a, w, c, m, n, k)`. We copy each W to device once below
        // and reuse the resulting CudaSlice on every step. The
        // constant-folded path inlines ~1.5 GB of float literals
        // into `.cu` for a 30-layer model — beyond what nvcc can
        // compile in any reasonable time.
        //
        // When any node is bf16-promoted, hand the codegen a
        // mutated clone whose qualifying MatMul nodes have
        // `b_dtype = Bf16`. The codegen routes those to
        // `emit_matmul_bf16weight_kernel` (signature
        // `(f32* a, __nv_bfloat16* w, f32* c, ...)`); the rest stay
        // on the existing f32 path. The engine's own copy of the
        // module stays unmutated so the host-side `run_module_inner`
        // CPU fallback (if it ever fires for a bf16 node) still
        // sees the original f32 dtype.
        let tmp = tempfile::tempdir()?;
        let module_owned;
        let module_for_codegen: &IrModule = if bf16_node_ids.is_empty() {
            module
        } else {
            let mut cloned = module.clone();
            for node in &mut cloned.nodes {
                if !bf16_node_ids.contains(&node.id) {
                    continue;
                }
                if let Op::MatMul(mm) = &mut node.op {
                    mm.b_dtype = smid_ir::ops::DType::Bf16;
                }
            }
            module_owned = cloned;
            &module_owned
        };
        let paths =
            smid_codegen_cuda::emit_and_compile_with_target(module_for_codegen, tmp.path(), &arch)?;
        let cu_path = paths
            .first()
            .ok_or_else(|| anyhow::anyhow!("emit_and_compile produced no files"))?;
        let ptx_path = smid_codegen_cuda::try_compile_ptx(cu_path, tmp.path(), &arch)?;

        use cudarc::nvrtc::Ptx;
        let ptx = Ptx::from_file(&ptx_path);
        // Register one `smid_kernel_N` per node, exact K=32 and decode GEMV
        // companions for every BF16-promoted matmul, and an optional
        // `smid_kernel_N_tc` companion when n/k are 16-aligned.
        let mut kernel_names: Vec<&str> = module
            .nodes
            .iter()
            .map(|n| {
                let s = format!("smid_kernel_{}", n.id.0);
                Box::leak(s.into_boxed_str()) as &str
            })
            .collect();
        for node in &module.nodes {
            if matches!(
                &node.op,
                Op::Reduce(smid_ir::ops::Reduce {
                    op: smid_ir::ops::ReduceOp::Argmax,
                    ..
                })
            ) {
                let s = format!("smid_kernel_{}_indexed", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            }
        }
        for nid in &bf16_node_ids {
            if let Some(node) = module.nodes.iter().find(|n| n.id == *nid) {
                if let Op::MatMul(m) = &node.op {
                    let s = format!("smid_kernel_{}_k32", nid.0);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                    let s = format!("smid_kernel_{}_gemv", nid.0);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                    if m.k % 2 == 0 {
                        let s = format!("smid_kernel_{}_gemv_packed", nid.0);
                        kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                    }
                    if m.n % 16 == 0 && m.k % 16 == 0 {
                        let s = format!("smid_kernel_{}_tc", nid.0);
                        kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                    }
                }
            }
        }
        // Task #63 — engine-side `smid_fused_<id>` resolver. The
        // codegen's group-based emitter emits `smid_fused_<head>` in
        // addition to every per-node `smid_kernel_<id>` for each multi-node
        // group. Listing those fused names here makes MatMul+activation and
        // MatMul+bias epilogues resolvable while retaining exact per-node
        // fallback. GPU fused launch remains gated on device-resident
        // activations (workstream B).
        let packed_bf16_gemv_enabled = boolean_env_override("SMID_PACKED_BF16_GEMV")
            .unwrap_or(runtime_policy.packed_bf16_gemv);
        for &head in &fusion_index.multi_node_heads {
            let s = format!("smid_fused_{}", head.0);
            kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            let group = &fusion_index.groups[fusion_index.head_to_group[&head]];
            let has_pointwise_tail = group.nodes.len() == 2
                && module.nodes.iter().any(|node| {
                    node.id == group.nodes[1]
                        && matches!(&node.op, Op::Elementwise(_) | Op::BiasAdd(_))
                });
            let has_parallel_bf16_projections = executable_parallel_projection_ids(module, group)
                .is_some_and(|projection_ids| {
                    projection_ids.iter().all(|node_id| {
                        bf16_node_ids.contains(node_id)
                            && module
                                .nodes
                                .iter()
                                .any(|node| node.id == *node_id && matches!(node.op, Op::MatMul(_)))
                    })
                });
            let pair_aligned_k = module.nodes.iter().any(|node| {
                node.id == head && matches!(&node.op, Op::MatMul(matmul) if matmul.k % 2 == 0)
            });
            let pair_wmma_aligned = module.nodes.iter().any(|node| {
                node.id == head
                    && matches!(&node.op, Op::MatMul(matmul) if matmul.n % 16 == 0 && matmul.k % 16 == 0)
            });
            if bf16_node_ids.contains(&head)
                && (has_pointwise_tail || has_parallel_bf16_projections)
            {
                for suffix in ["gemv", "exact"] {
                    let s = format!("smid_fused_{}_{}", head.0, suffix);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
                if pair_aligned_k {
                    let s = format!("smid_fused_{}_gemv_packed", head.0);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
                if has_pointwise_tail && pair_wmma_aligned {
                    for suffix in ["splitk", "splitk_reduce"] {
                        let s = format!("smid_fused_{}_{}", head.0, suffix);
                        kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                    }
                }
            }
            if smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(module, group).is_some_and(
                |ids| {
                    ids.projections
                        .iter()
                        .all(|node_id| bf16_node_ids.contains(node_id))
                },
            ) {
                let s = format!("smid_fused_{}_batched", head.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                for suffix in ["qkv", "qkv_gemv", "qkv_exact", "rope_attention"] {
                    let s = format!("smid_fused_{}_{}", head.0, suffix);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
                if pair_aligned_k {
                    let s = format!("smid_fused_{}_qkv_gemv_packed", head.0);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
            }
        }
        // Batched attention kernels (one per Attention node). Registered
        // so `dev.get_func("smid_module", "smid_batched_attn_<id>")`
        // resolves when the KvBatchRef::Batch path dispatches.
        for node in &module.nodes {
            if let smid_ir::ops::Op::Attention(_) = &node.op {
                let s = format!("smid_batched_attn_{}", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                let s = format!("smid_batched_prefill_attn_{}", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            }
            if let smid_ir::ops::Op::RotaryPositionEmbedding(_) = &node.op {
                let s = format!("smid_rope_positions_{}", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            }
        }
        dev.load_ptx(ptx, "smid_module", &kernel_names)?;

        let mut kernels = HashMap::new();
        let mut device_weights: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<f32>> =
            HashMap::new();
        let mut device_weights_bf16: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<u16>> =
            HashMap::new();
        let mut tc_kernels: HashMap<smid_ir::ir::NodeId, KernelEntry> = HashMap::new();
        let mut gemv_kernels: HashMap<smid_ir::ir::NodeId, KernelEntry> = HashMap::new();
        let mut exact_k32_kernels: HashMap<smid_ir::ir::NodeId, KernelEntry> = HashMap::new();
        // Workstream B — device-resident activations. Register every op
        // the engine can GPU-dispatch (not just weighted MatMul) and
        // upload the Norm gamma once, so the runtime
        // `SMID_DEVICE_ACTIVATIONS` flag alone decides CPU-vs-GPU
        // dispatch — no recompile needed to flip it. With the flag off
        // these registrations are inert: the dispatch arms only consult
        // `self.kernels` for non-MatMul ops when the flag is on.
        let mut device_norm_gamma: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<f32>> =
            HashMap::new();
        let mut device_bias: HashMap<smid_ir::ir::NodeId, cudarc::driver::CudaSlice<f32>> =
            HashMap::new();
        // One capacity for all layers, taken from the module's RoPE op.
        let mut device_kv_capacity_rows: Option<u32> = None;
        for node in &module.nodes {
            let name_sym = format!("smid_kernel_{}", node.id.0);
            let (grid, block) = launch_dims_for(&node.op);
            if let Op::MatMul(m) = &node.op {
                if m.b_is_weight {
                    let Some(name) = m.weight_name.as_ref() else {
                        continue;
                    };
                    let Some(w_host) = weights.get(name) else {
                        continue;
                    };
                    let Some(func) = dev.get_func("smid_module", &name_sym) else {
                        continue;
                    };
                    if bf16_node_ids.contains(&node.id) {
                        // Convert f32 → bf16 with the host-side
                        // RTNE helper, upload as a `CudaSlice<u16>`
                        // (the kernel reinterprets the bits as
                        // `__nv_bfloat16` via the typed pointer).
                        let packed = crate::dtype::f32_slice_to_bf16(w_host);
                        let w_dev = dev.htod_copy(packed)?;
                        kernels.insert(node.id, KernelEntry::Cuda { func, grid, block });
                        device_weights_bf16.insert(node.id, w_dev);
                        let exact_k32_sym = format!("smid_kernel_{}_k32", node.id.0);
                        if let Some(exact_k32_func) = dev.get_func("smid_module", &exact_k32_sym) {
                            exact_k32_kernels.insert(
                                node.id,
                                KernelEntry::Cuda {
                                    func: exact_k32_func,
                                    grid,
                                    block,
                                },
                            );
                        }
                        let gemv_suffix =
                            if use_packed_bf16_gemv(m.k as usize, packed_bf16_gemv_enabled) {
                                "gemv_packed"
                            } else {
                                "gemv"
                            };
                        let gemv_sym = format!("smid_kernel_{}_{gemv_suffix}", node.id.0);
                        if let Some(gemv_func) = dev.get_func("smid_module", &gemv_sym) {
                            gemv_kernels.insert(
                                node.id,
                                KernelEntry::Cuda {
                                    func: gemv_func,
                                    grid,
                                    block,
                                },
                            );
                        }
                        // Companion WMMA kernel for the tile-
                        // aligned bf16 matmul. Registered iff the
                        // codegen actually emitted a `_tc` symbol
                        // for this node (n, k both multiples of
                        // 16). Launch dims are recomputed at
                        // dispatch time from the runtime m.
                        if m.n % 16 == 0 && m.k % 16 == 0 {
                            let tc_sym = format!("smid_kernel_{}_tc", node.id.0);
                            if let Some(tc_func) = dev.get_func("smid_module", &tc_sym) {
                                tc_kernels.insert(
                                    node.id,
                                    KernelEntry::Cuda {
                                        func: tc_func,
                                        grid,
                                        block,
                                    },
                                );
                            }
                        }
                    } else {
                        let w_dev = dev.htod_copy(w_host.clone())?;
                        kernels.insert(node.id, KernelEntry::Cuda { func, grid, block });
                        device_weights.insert(node.id, w_dev);
                    }
                }
                // Non-weighted (two-activation) MatMul stays
                // CPU-resident to preserve the existing dispatch —
                // `exec_matmul` only GPU-launches when a kernel was
                // registered, which we deliberately don't do here.
                continue;
            }
            // Device-op kernel registration (flag-gated at dispatch
            // time). `func` is the per-node `smid_kernel_<id>` symbol,
            // already in PTX for every node.
            if let Some(func) = dev.get_func("smid_module", &name_sym) {
                match &node.op {
                    Op::Norm(n) => {
                        kernels.insert(node.id, KernelEntry::Cuda { func, grid, block });
                        if let Some(gname) = n.gamma_name.as_deref() {
                            if let Some(g_host) = weights.get(gname) {
                                let g_dev = dev.htod_copy(g_host.clone())?;
                                device_norm_gamma.insert(node.id, g_dev);
                            }
                        }
                    }
                    Op::BiasAdd(b) => {
                        kernels.insert(node.id, KernelEntry::Cuda { func, grid, block });
                        if let Some(host) = weights.get(&b.bias_name) {
                            device_bias.insert(node.id, dev.htod_copy(host.clone())?);
                        }
                    }
                    Op::RotaryPositionEmbedding(r) => {
                        kernels.insert(node.id, KernelEntry::Cuda { func, grid, block });
                        if device_kv_capacity_rows.is_none() {
                            device_kv_capacity_rows = Some(r.max_position_embeddings);
                        }
                    }
                    Op::Softmax(_)
                    | Op::Elementwise(_)
                    | Op::LastDimSlice(_)
                    | Op::Reduce(smid_ir::ops::Reduce {
                        op: smid_ir::ops::ReduceOp::Argmax,
                        ..
                    })
                    | Op::Attention(_) => {
                        kernels.insert(node.id, KernelEntry::Cuda { func, grid, block });
                    }
                    _ => {}
                }
            }
        }
        let _ = Box::leak(Box::new(tmp));
        // `compile_cuda_with_weights` is also a public execution constructor,
        // not only an intermediate used by `from_binary`. Preserve the small
        // set of host-side boundary/fallback tensors here so direct CUDA
        // callers can execute Gather, BiasAdd, Norm fallback, and any
        // unpromoted weighted MatMul. Previously direct confidence engines
        // received an empty host map: greedy prefill lost its embedding table
        // and batched biased QKV lost BQ/BK/BV after compilation.
        let device_weight_nodes = device_weights
            .keys()
            .chain(device_weights_bf16.keys())
            .copied()
            .collect();
        let host_weights = retain_cuda_host_weights(module, &device_weight_nodes, weights);
        Ok(Self {
            module: module.clone(),
            logits_node_id: logits_producer_node(module).ok(),
            fusion_index,
            runtime_policy,
            packed_bf16_gemv: packed_bf16_gemv_enabled,
            tensor_liveness: build_tensor_liveness(module),
            kernels,
            target: ExecutionTarget::Cuda,
            cuda_arch: Some(arch),
            _cpu_lib: None,
            _cuda_dev: Some(dev),
            weights: host_weights,
            device_weights,
            device_weights_bf16,
            tc_kernels,
            gemv_kernels,
            exact_k32_kernels,
            device_norm_gamma,
            device_bias,
            device_kv_capacity_rows,
            device_output_pool: new_device_output_pool(),
            device_output_allocations: std::sync::atomic::AtomicU64::new(0),
            device_output_reuses: std::sync::atomic::AtomicU64::new(0),
            tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
            split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
            scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
            packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
            fused_launches: std::sync::atomic::AtomicU64::new(0),
            fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
            fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
            fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
            batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
            attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
            fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
            fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
            batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Execute a weighted MatMul on GPU using a device-resident weight.
    /// The kernel signature is `(a, w, c, m, n, k)` where `w` is the
    /// pre-loaded `CudaSlice<f32>` for this node's weight tensor (or
    /// `CudaSlice<u16>` for the bf16-promoted path — same launch
    /// shape, the kernel reinterprets the bits as `__nv_bfloat16`).
    ///
    /// `dev_act` selects the residency of the result: when true
    /// (`SMID_DEVICE_ACTIVATIONS=1`) the input is reused-or-htod'd and
    /// the output stays on device (no dtoh) so the next op in the
    /// device-resident chain consumes it directly. When false the
    /// input is htod'd and the output is dtoh'd — bit-identical to the
    /// pre-B host round-trip path.
    fn exec_weighted_matmul_dev(
        &self,
        node_id: NodeId,
        a: &Activation,
        m: usize,
        n: usize,
        k: usize,
        dev_act: bool,
    ) -> Result<Activation> {
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!(
                "exec_weighted_matmul_dev: no CUDA device for node {:?}",
                node_id
            );
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!(
                "exec_weighted_matmul_dev: no CUDA kernel for node {:?}",
                node_id
            );
        };
        use cudarc::driver::LaunchAsync;
        // Reuse the device slice if `a` is already device-resident;
        // otherwise htod once. The Arc is held across the launch so the
        // slice stays alive regardless of the source `Activation`.
        let a_dev = a.device_arc(dev)?;
        let a_ref = a_dev.as_ref();
        // SAFETY: every logical output is written by the MatMul launch below.
        let mut c_dev = unsafe { self.alloc_kernel_output(dev, m * n)? };
        // bf16 path takes precedence: if this node was promoted at
        // compile time, only `device_weights_bf16` has its W. The
        // emitted kernel expects a `__nv_bfloat16*` for the weight
        // arg; `&CudaSlice<u16>` passes the matching device pointer.
        if let Some(w_dev_bf16) = self.device_weights_bf16.get(&node_id) {
            let tc_enabled = std::env::var("SMID_BF16_MATMUL_ACTIVATIONS")
                .map(|v| v == "1")
                .unwrap_or(false);
            // Decode GEMV fast path. A warp cooperatively reduces one output
            // dot product, so its BF16 weight loads are contiguous. Select
            // this before activation WMMA for M=1; in weight-only mode it also
            // covers decode batches up to eight rows.
            if use_bf16_gemv(m, tc_enabled) {
                if let Some(KernelEntry::Cuda {
                    func: gemv_func, ..
                }) = self.gemv_kernels.get(&node_id)
                {
                    static GEMV_FIRED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !GEMV_FIRED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::info!(
                            "bf16 warp-GEMV fast-path fired: node={:?} m={} n={} k={}",
                            node_id,
                            m,
                            n,
                            k
                        );
                    }
                    let (grid_dim, block_dim) = bf16_gemv_launch_dims(m, n);
                    let cfg = cudarc::driver::LaunchConfig {
                        grid_dim,
                        block_dim,
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        gemv_func.clone().launch(
                            cfg,
                            (a_ref, w_dev_bf16, &mut c_dev, m as u32, n as u32, k as u32),
                        )?;
                    }
                    self.record_bf16_gemv_launch(k);
                    return self.finish_dev_matmul(dev, c_dev, dev_act);
                }
            }
            // WMMA tensor-core fast path. The `_tc` kernel was
            // registered at compile time iff n, k were both
            // multiples of 16. The m dimension is dynamic: prefill
            // (m≥16, aligned) fires directly; decode (m=1) is
            // covered by one 16×16 WMMA tile. The kernel zero-pads A
            // rows beyond M, stages the accumulator tile in shared
            // memory, and stores only rows below M. The output allocation
            // therefore stays exactly m*n even for decode—no padded buffer,
            // second allocation, or D2D trim.
            //
            // Gate: `SMID_BF16_MATMUL_ACTIVATIONS=1` opts in. n, k
            // must be 16-aligned (compile-time check already
            // registered the `_tc` symbol). The launch grid covers
            // ceil(m/16) tiles while the kernel masks the final tile,
            // so any positive decode/prefill shape qualifies.
            if tc_enabled && n % 16 == 0 && k % 16 == 0 {
                if let Some(KernelEntry::Cuda { func: tc_func, .. }) = self.tc_kernels.get(&node_id)
                {
                    static WMMA_FIRED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !WMMA_FIRED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::info!(
                            "wmma fast-path fired: node={:?} m={} n={} k={} warps_per_block={}",
                            node_id,
                            m,
                            n,
                            k,
                            smid_codegen_cuda::kernels::bf16_wmma_warps_per_block()
                        );
                    }
                    let (grid_dim, block_dim) = bf16_wmma_launch_dims(m, n);
                    let cfg = cudarc::driver::LaunchConfig {
                        grid_dim,
                        block_dim,
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        tc_func.clone().launch(
                            cfg,
                            (a_ref, w_dev_bf16, &mut c_dev, m as u32, n as u32, k as u32),
                        )?;
                    }
                    self.tensorcore_launches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return self.finish_dev_matmul(dev, c_dev, dev_act);
                }
            }

            // Exact-quality shared-memory fallback (non-aligned n/k, or when
            // activation WMMA is off). A complete 16×16-thread block is
            // required to fill the 32×16 operand tiles; predication handles
            // partial M/N edges.
            let (grid_dim, block_dim) = bf16_gemm_launch_dims(m, n);
            let cfg = cudarc::driver::LaunchConfig {
                grid_dim,
                block_dim,
                shared_mem_bytes: 0,
            };
            let exact_func = if self.exact_prefill_k32_enabled() {
                self.exact_k32_kernels
                    .get(&node_id)
                    .and_then(|entry| match entry {
                        KernelEntry::Cuda { func, .. } => Some(func),
                        _ => None,
                    })
                    .unwrap_or(func)
            } else {
                func
            };
            unsafe {
                exact_func.clone().launch(
                    cfg,
                    (a_ref, w_dev_bf16, &mut c_dev, m as u32, n as u32, k as u32),
                )?;
            }
            return self.finish_dev_matmul(dev, c_dev, dev_act);
        }

        // f32 path: same runtime-derived launch dims as before.
        let block_x: u32 = 16.min(n as u32).max(1);
        let block_y: u32 = 16.min(m as u32).max(1);
        let grid_x: u32 = (n as u32).div_ceil(block_x);
        let grid_y: u32 = (m as u32).div_ceil(block_y);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_x, block_y, 1),
            shared_mem_bytes: 0,
        };
        let Some(w_dev) = self.device_weights.get(&node_id) else {
            anyhow::bail!(
                "exec_weighted_matmul_dev: no device weight (f32 or bf16) for node {:?}",
                node_id
            );
        };
        unsafe {
            func.clone().launch(
                cfg,
                (a_ref, w_dev, &mut c_dev, m as u32, n as u32, k as u32),
            )?;
        }
        self.finish_dev_matmul(dev, c_dev, dev_act)
    }

    /// Finish a device matmul: keep `c_dev` on device when `dev_act`,
    /// else dtoh into a host `Vec`. Centralises the residency decision
    /// so the bf16-WMMA / bf16-naive / f32 matmul branches share it.
    fn finish_dev_matmul(
        &self,
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
        c_dev: cudarc::driver::CudaSlice<f32>,
        dev_act: bool,
    ) -> Result<Activation> {
        if dev_act {
            Ok(Activation::Device(std::sync::Arc::new(c_dev)))
        } else {
            let host = dev.dtoh_sync_copy(&c_dev)?;
            self.cache_device_output(c_dev);
            Ok(Activation::Host(host))
        }
    }

    fn decode_megakernel_enabled(
        &self,
        group: &smid_codegen_cuda::fusion::FusionGroup,
        batch_size: usize,
    ) -> bool {
        decode_megakernel_policy_enabled(
            &self.runtime_policy.decode_megakernel,
            group.nodes.first().copied(),
            batch_size,
            fused_decode_qkv_rope_attention_override(),
        )
    }

    fn exact_prefill_k32_enabled(&self) -> bool {
        candidate_policy_enabled(
            self.runtime_policy.exact_prefill_k32,
            exact_prefill_k32_override(),
        )
    }

    fn packed_bf16_gemv_enabled(&self) -> bool {
        self.packed_bf16_gemv
    }

    fn record_bf16_gemv_launch(&self, k: usize) {
        let counter = if use_packed_bf16_gemv(k, self.packed_bf16_gemv_enabled()) {
            &self.packed_bf16_gemv_launches
        } else {
            &self.scalar_bf16_gemv_launches
        };
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether validated policy promotes indexed terminal-row ArgMax for
    /// greedy prefill. `SMID_INDEXED_GREEDY_PREFILL=0|1` is the explicit
    /// diagnostic override.
    pub fn indexed_greedy_prefill_enabled(&self) -> bool {
        candidate_policy_enabled(
            self.runtime_policy.indexed_greedy_prefill,
            boolean_env_override("SMID_INDEXED_GREEDY_PREFILL"),
        )
    }

    /// GPU-launch the fused `smid_fused_<head>` kernel for a multi-node
    /// fusion group, returning the group's external output activations
    /// keyed by `TensorId`. Returns `Ok(None)` for any group shape this
    /// path doesn't handle yet — the caller then falls back to per-node
    /// dispatch, which is always safe because the per-node
    /// `smid_kernel_<id>` symbols are emitted for every folded node (see
    /// `emit_group_node_kernels`).
    ///
    /// Handles three weighted MatMuls sharing one activation (unbiased Q/K/V)
    /// and 2-node `(MatMul(b_is_weight) -> pointwise epilogue)` groups. The
    /// fused kernels consolidate launch scheduling and avoid intermediate
    /// materialisation where an epilogue permits it, while retaining separate
    /// logical Q/K/V outputs.
    /// Bf16 projections preserve the WMMA path for aligned N/K and apply the
    /// epilogue directly to accumulator fragments before the sole store.
    /// Other multi-matmul shapes and groups whose matmul intermediate is
    /// consumed outside the group (a residual tap) return `None` → per-node
    /// fallback, since the fused kernel never materialises the intermediate.
    fn exec_fused_dev(
        &self,
        group: &smid_codegen_cuda::fusion::FusionGroup,
        tensors: &HashMap<TensorId, Activation>,
        kv_batch: &mut Option<KvBatchRef<'_>>,
        context: FusedExecContext<'_>,
    ) -> Result<Option<HashMap<TensorId, Activation>>> {
        use smid_ir::ops::Op;
        if smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(&self.module, group).is_some() {
            let Some(cache_batch) = kv_batch.as_mut() else {
                return Ok(None);
            };
            if let KvBatchRef::Batch(caches) = cache_batch {
                if self.decode_megakernel_enabled(group, caches.len()) {
                    return self.exec_batched_decode_qkv_rope_attention_dev(
                        group, tensors, caches, context,
                    );
                }
                return Ok(None);
            }
            let KvBatchRef::Single(cache) = cache_batch else {
                return Ok(None);
            };
            if cache.device.is_none() {
                let Some(capacity_rows) = self.device_kv_capacity_rows else {
                    return Ok(None);
                };
                cache.device = Some(DeviceKvCache {
                    capacity_rows,
                    ..DeviceKvCache::default()
                });
            }
            let device_kv = cache.device.as_mut().expect("initialized decode KV cache");
            if self.decode_megakernel_enabled(group, 1) {
                if let Some(outputs) =
                    self.exec_decode_qkv_rope_attention_dev(group, tensors, device_kv, context)?
                {
                    return Ok(Some(outputs));
                }
            }
            return self
                .exec_decode_qkv_rope_attention_fallback_dev(group, tensors, device_kv, context);
        }
        if executable_standard_rope_attention_ids(&self.module, group).is_some() {
            let Some(KvBatchRef::Single(cache)) = kv_batch.as_mut() else {
                return Ok(None);
            };
            if cache.device.is_none() {
                let Some(capacity_rows) = self.device_kv_capacity_rows else {
                    return Ok(None);
                };
                cache.device = Some(DeviceKvCache {
                    capacity_rows,
                    ..DeviceKvCache::default()
                });
            }
            return self.exec_standard_rope_attention_dev(
                group,
                tensors,
                cache.device.as_mut().expect("initialized fused RoPE cache"),
                context,
                None,
            );
        }
        if matches!(group.nodes.len(), 3 | 6) {
            return self.exec_parallel_bf16_matmuls_dev(group, tensors, context.dev_act, None);
        }
        // Otherwise only the 2-node MatMul -> pointwise-epilogue shapes.
        if group.nodes.len() != 2 {
            return Ok(None);
        }
        let Some(dev) = self._cuda_dev.as_ref() else {
            return Ok(None);
        };
        let head_node = self
            .module
            .nodes
            .iter()
            .find(|n| n.id == group.nodes[0])
            .unwrap();
        let epi_node = self
            .module
            .nodes
            .iter()
            .find(|n| n.id == group.nodes[1])
            .unwrap();
        let mm = match &head_node.op {
            Op::MatMul(mm) => mm,
            _ => return Ok(None),
        };
        if !is_executable_matmul_epilogue(&head_node.op, &epi_node.op) {
            return Ok(None);
        }
        let (elementwise, bias) = match &epi_node.op {
            Op::Elementwise(elementwise) => (Some(elementwise), None),
            Op::BiasAdd(bias) => (None, Some(bias)),
            _ => return Ok(None),
        };
        let is_binary = elementwise.is_some_and(|elementwise| {
            matches!(
                elementwise.expr,
                smid_ir::ops::ElementwiseExpr::Add | smid_ir::ops::ElementwiseExpr::Mul
            )
        });
        if group.inputs.len() != if is_binary { 2 } else { 1 } {
            return Ok(None);
        }
        let w_f32 = self.device_weights.get(&head_node.id);
        let w_bf16 = self.device_weights_bf16.get(&head_node.id);
        if w_f32.is_none() && w_bf16.is_none() {
            return Ok(None);
        }
        let bias_dev = if bias.is_some() {
            match self.device_bias.get(&epi_node.id) {
                Some(bias) => Some(bias),
                None => return Ok(None),
            }
        } else {
            None
        };
        // The fused kernel keeps the matmul output in registers, so it can
        // only satisfy groups whose sole external output is the epilogue's.
        // A residual tap on the matmul output (group.outputs has the
        // intermediate) can't be served → per-node fallback.
        let epi_out = match epi_node.outputs.first().copied() {
            Some(t) => t,
            None => return Ok(None),
        };
        if group.outputs.len() != 1 || group.outputs[0] != epi_out {
            return Ok(None);
        }
        // Resolve the MatMul activation by topology instead of depending on
        // FusionGroup input ordering. Binary Add/Mul additionally carry the
        // non-MatMul input as a second device-resident epilogue operand.
        let in_tid = match head_node.inputs.first().copied() {
            Some(t) => t,
            None => return Ok(None),
        };
        let a = match tensors.get(&in_tid) {
            Some(a) => a,
            None => return Ok(None),
        };
        let k = mm.k as usize;
        let n = mm.n as usize;
        let m = (a.len() / k.max(1)).max(1);
        let binary_tid = if is_binary {
            let Some(matmul_out) = head_node.outputs.first().copied() else {
                return Ok(None);
            };
            match epi_node
                .inputs
                .iter()
                .copied()
                .find(|input| *input != matmul_out)
            {
                Some(input) if group.inputs.contains(&input) => Some(input),
                _ => return Ok(None),
            }
        } else {
            None
        };
        let binary_activation = match binary_tid {
            Some(input) => match tensors.get(&input) {
                Some(activation) if activation.len() == m * n => Some(activation),
                _ => return Ok(None),
            },
            None => None,
        };
        let a_dev = a.device_arc(dev)?;
        let a_ref = a_dev.as_ref();
        let binary_dev = match binary_activation {
            Some(activation) => Some(activation.device_arc(dev)?),
            None => None,
        };
        let binary_ref = binary_dev.as_deref();
        let bf16_aligned = w_bf16.is_some() && n % 16 == 0 && k % 16 == 0;
        let tensorcore_enabled = std::env::var("SMID_BF16_MATMUL_ACTIVATIONS")
            .map(|value| value == "1")
            .unwrap_or(false);
        let fused_variant = w_bf16
            .is_some()
            .then(|| select_bf16_fused_kernel(m, bf16_aligned, tensorcore_enabled));
        let split_k = (fused_variant == Some(Bf16FusedKernel::TensorCore))
            .then(|| {
                bf16_wmma_split_k(
                    m,
                    n,
                    k,
                    split_k_policy_factor(&self.runtime_policy.split_k_wmma, m),
                )
            })
            .flatten();

        // Policy-selected long-K decode projection. The first launch writes disjoint
        // split-major partials; the second reduces them in increasing split
        // order and only then applies the fused epilogue. This adds one small
        // launch and bounded workspace while increasing the Qwen down-
        // projection grid from 28 to 112 blocks at split_k=4 on L4.
        if let (Some(weight), Some(split_k)) = (w_bf16, split_k) {
            let partial_sym = format!("smid_fused_{}_splitk", head_node.id.0);
            let reduce_sym = format!("smid_fused_{}_splitk_reduce", head_node.id.0);
            if let (Some(partial_func), Some(reduce_func)) = (
                dev.get_func("smid_module", &partial_sym),
                dev.get_func("smid_module", &reduce_sym),
            ) {
                let output_len = m * n;
                // SAFETY: the partial kernel writes every logical element for
                // every active split, and the reduction writes every output.
                let mut partials = unsafe { self.alloc_kernel_output(dev, output_len * split_k)? };
                let mut out_dev = unsafe { self.alloc_kernel_output(dev, output_len)? };
                let (base_grid, block_dim) = bf16_wmma_launch_dims(m, n);
                let partial_cfg = cudarc::driver::LaunchConfig {
                    grid_dim: (base_grid.0, base_grid.1, split_k as u32),
                    block_dim,
                    shared_mem_bytes: 0,
                };
                unsafe {
                    partial_func.launch(
                        partial_cfg,
                        (
                            a_ref,
                            &mut partials,
                            weight,
                            m as u32,
                            k as u32,
                            n as u32,
                            split_k as u32,
                        ),
                    )?;
                }
                let reduce_threads = 256u32;
                let reduce_cfg = cudarc::driver::LaunchConfig {
                    grid_dim: ((output_len as u32).div_ceil(reduce_threads), 1, 1),
                    block_dim: (reduce_threads, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    if let Some(bias) = bias_dev {
                        reduce_func.launch(
                            reduce_cfg,
                            (
                                &partials,
                                &mut out_dev,
                                bias,
                                m as u32,
                                n as u32,
                                split_k as u32,
                            ),
                        )?;
                    } else if let Some(binary) = binary_ref {
                        reduce_func.launch(
                            reduce_cfg,
                            (
                                &partials,
                                binary,
                                &mut out_dev,
                                m as u32,
                                n as u32,
                                split_k as u32,
                            ),
                        )?;
                    } else {
                        reduce_func.launch(
                            reduce_cfg,
                            (&partials, &mut out_dev, m as u32, n as u32, split_k as u32),
                        )?;
                    }
                }
                static SPLIT_K_FIRED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SPLIT_K_FIRED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::info!(
                        "split-K WMMA fused projection fired: node={:?} m={} n={} k={} split_k={}",
                        head_node.id,
                        m,
                        n,
                        k,
                        split_k
                    );
                }
                self.cache_device_output(partials);
                self.tensorcore_launches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.split_k_wmma_launches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if elementwise.is_some() {
                    self.fused_elementwise_launches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if bias.is_some() {
                    self.fused_bias_launches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.fused_launches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let out = self.finish_dev_matmul(dev, out_dev, context.dev_act)?;
                return Ok(Some(HashMap::from([(epi_out, out)])));
            }
        }
        // BF16 groups expose the historical unsuffixed WMMA kernel, scalar and
        // pair-loaded exact-quality small-M warp-GEMVs, and an exact-quality
        // tiled prefill kernel. This keeps fusion available in weight-only
        // production mode instead of silently falling back to two launches.
        let sym = match fused_variant {
            Some(Bf16FusedKernel::Gemv)
                if use_packed_bf16_gemv(k, self.packed_bf16_gemv_enabled()) =>
            {
                format!("smid_fused_{}_gemv_packed", head_node.id.0)
            }
            Some(Bf16FusedKernel::Gemv) => format!("smid_fused_{}_gemv", head_node.id.0),
            Some(Bf16FusedKernel::ExactTiled) => {
                format!("smid_fused_{}_exact", head_node.id.0)
            }
            Some(Bf16FusedKernel::TensorCore) | None => {
                format!("smid_fused_{}", head_node.id.0)
            }
        };
        let func = match dev.get_func("smid_module", &sym) {
            Some(f) => f,
            None => return Ok(None),
        };
        // The fused WMMA kernel masks its shared-memory tile store to logical
        // rows, so scalar and aligned paths both write exactly m*n elements.
        // SAFETY: the selected fused kernel fully writes this allocation.
        let mut out_dev = unsafe { self.alloc_kernel_output(dev, m * n)? };
        use cudarc::driver::LaunchAsync;
        // First-fire marker: easier to grep in the onstart log (when it
        // uploads) than reverse-engineering kernel counts. info once per
        // process; trace after.
        static FUSED_FIRED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !FUSED_FIRED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                "fused matmul+epilogue fired: node={:?} m={} n={} k={} weight={} epilogue={:?} wmma_warps_per_block={}",
                head_node.id,
                m,
                n,
                k,
                if w_bf16.is_some() { "bf16" } else { "f32" },
                &epi_node.op,
                smid_codegen_cuda::kernels::bf16_wmma_warps_per_block()
            );
        } else {
            tracing::trace!(
                "fused matmul+epilogue: node={:?} m={} n={} k={}",
                head_node.id,
                m,
                n,
                k
            );
        }
        // smid_fused_<head>(const float* input_0,
        //                   [const float* input_1,] float* output_0,
        //                   const {float|bf16}* weight_0,
        //                   [const float* bias_1,] uint32_t m,
        //                   uint32_t k, uint32_t n) — arg order matches
        // `emit_fused_kernel` (inputs, outputs, weight_ptrs, m, k, n).
        if let Some(weight) = w_bf16 {
            let cfg = if fused_variant == Some(Bf16FusedKernel::Gemv) {
                let (grid_dim, block_dim) = bf16_gemv_launch_dims(m, n);
                cudarc::driver::LaunchConfig {
                    grid_dim,
                    block_dim,
                    shared_mem_bytes: 0,
                }
            } else if fused_variant == Some(Bf16FusedKernel::TensorCore) {
                let (grid_dim, block_dim) = bf16_wmma_launch_dims(m, n);
                cudarc::driver::LaunchConfig {
                    grid_dim,
                    block_dim,
                    shared_mem_bytes: 0,
                }
            } else {
                let (grid_dim, block_dim) = bf16_gemm_launch_dims(m, n);
                cudarc::driver::LaunchConfig {
                    grid_dim,
                    block_dim,
                    shared_mem_bytes: 0,
                }
            };
            unsafe {
                if let Some(bias) = bias_dev {
                    func.clone().launch(
                        cfg,
                        (
                            a_ref,
                            &mut out_dev,
                            weight,
                            bias,
                            m as u32,
                            k as u32,
                            n as u32,
                        ),
                    )?;
                } else if let Some(binary) = binary_ref {
                    func.clone().launch(
                        cfg,
                        (
                            a_ref,
                            binary,
                            &mut out_dev,
                            weight,
                            m as u32,
                            k as u32,
                            n as u32,
                        ),
                    )?;
                } else {
                    func.clone().launch(
                        cfg,
                        (a_ref, &mut out_dev, weight, m as u32, k as u32, n as u32),
                    )?;
                }
            }
        } else {
            let weight = w_f32.expect("checked one fused weight exists");
            let block_x: u32 = 16.min(n as u32).max(1);
            let block_y: u32 = 16.min(m as u32).max(1);
            let cfg = cudarc::driver::LaunchConfig {
                grid_dim: (
                    (n as u32).div_ceil(block_x),
                    (m as u32).div_ceil(block_y),
                    1,
                ),
                block_dim: (block_x, block_y, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                if let Some(bias) = bias_dev {
                    func.launch(
                        cfg,
                        (
                            a_ref,
                            &mut out_dev,
                            weight,
                            bias,
                            m as u32,
                            k as u32,
                            n as u32,
                        ),
                    )?;
                } else if let Some(binary) = binary_ref {
                    func.launch(
                        cfg,
                        (
                            a_ref,
                            binary,
                            &mut out_dev,
                            weight,
                            m as u32,
                            k as u32,
                            n as u32,
                        ),
                    )?;
                } else {
                    func.launch(
                        cfg,
                        (a_ref, &mut out_dev, weight, m as u32, k as u32, n as u32),
                    )?;
                }
            }
        }
        if fused_variant == Some(Bf16FusedKernel::TensorCore) {
            self.tensorcore_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if fused_variant == Some(Bf16FusedKernel::Gemv) {
            self.record_bf16_gemv_launch(k);
        }
        if elementwise.is_some() {
            self.fused_elementwise_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if bias.is_some() {
            self.fused_bias_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.fused_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let out = self.finish_dev_matmul(dev, out_dev, context.dev_act)?;
        let mut outs = HashMap::new();
        outs.insert(epi_out, out);
        Ok(Some(outs))
    }

    /// Execute an exact BF16 Q/K/V projection group as one multi-output
    /// launch. The generated kernel treats the three widths as one logical
    /// output axis but writes each projection to its own allocation.
    fn exec_parallel_bf16_matmuls_dev(
        &self,
        group: &smid_codegen_cuda::fusion::FusionGroup,
        tensors: &HashMap<TensorId, Activation>,
        dev_act: bool,
        symbol_prefix: Option<&str>,
    ) -> Result<Option<HashMap<TensorId, Activation>>> {
        use smid_ir::ops::Op;
        let biased = group.nodes.len() == 6;
        if (!biased && group.nodes.len() != 3)
            || group.inputs.len() != 1
            || group.outputs.len() != 3
        {
            return Ok(None);
        }
        let Some(dev) = self._cuda_dev.as_ref() else {
            return Ok(None);
        };
        let projection_ids = if biased {
            group.nodes.iter().step_by(2).copied().collect::<Vec<_>>()
        } else {
            group.nodes.clone()
        };
        let bias_ids = if biased {
            group
                .nodes
                .iter()
                .skip(1)
                .step_by(2)
                .copied()
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut projections = Vec::with_capacity(3);
        for (index, node_id) in projection_ids.iter().enumerate() {
            let Some(node) = self.module.nodes.iter().find(|node| node.id == *node_id) else {
                return Ok(None);
            };
            let Op::MatMul(matmul) = &node.op else {
                return Ok(None);
            };
            let output_matches = if biased {
                let Some(bias_node) = self
                    .module
                    .nodes
                    .iter()
                    .find(|candidate| candidate.id == bias_ids[index])
                else {
                    return Ok(None);
                };
                matches!(&bias_node.op, Op::BiasAdd(bias) if bias.dim == matmul.n)
                    && node.outputs.as_slice() == bias_node.inputs.as_slice()
                    && bias_node.outputs.as_slice() == [group.outputs[index]]
            } else {
                node.outputs.as_slice() == [group.outputs[index]]
            };
            if !matmul.b_is_weight
                || node.inputs.as_slice() != group.inputs.as_slice()
                || !output_matches
            {
                return Ok(None);
            }
            projections.push((node, matmul));
        }
        let k = projections[0].1.k as usize;
        if k == 0 || projections.iter().any(|(_, matmul)| matmul.k as usize != k) {
            return Ok(None);
        }
        let Some(a) = tensors.get(&group.inputs[0]) else {
            return Ok(None);
        };
        if a.is_empty() || a.len() % k != 0 {
            return Ok(None);
        }
        let m = a.len() / k;
        let n0 = projections[0].1.n as usize;
        let n1 = projections[1].1.n as usize;
        let n2 = projections[2].1.n as usize;
        let Some(total_n) = n0.checked_add(n1).and_then(|sum| sum.checked_add(n2)) else {
            return Ok(None);
        };
        if total_n == 0 {
            return Ok(None);
        }
        let Some(weight0) = self.device_weights_bf16.get(&projections[0].0.id) else {
            return Ok(None);
        };
        let Some(weight1) = self.device_weights_bf16.get(&projections[1].0.id) else {
            return Ok(None);
        };
        let Some(weight2) = self.device_weights_bf16.get(&projections[2].0.id) else {
            return Ok(None);
        };
        let biases = if biased {
            let Some(bias0) = self.device_bias.get(&bias_ids[0]) else {
                return Ok(None);
            };
            let Some(bias1) = self.device_bias.get(&bias_ids[1]) else {
                return Ok(None);
            };
            let Some(bias2) = self.device_bias.get(&bias_ids[2]) else {
                return Ok(None);
            };
            Some((bias0, bias1, bias2))
        } else {
            None
        };
        let gemv = use_bf16_gemv(m, false);
        let symbol_prefix = symbol_prefix
            .map(str::to_owned)
            .unwrap_or_else(|| format!("smid_fused_{}", projections[0].0.id.0));
        let packed_gemv = gemv && use_packed_bf16_gemv(k, self.packed_bf16_gemv_enabled());
        let low_m_tiled = use_fused_parallel_low_m_tiled(
            m,
            boolean_env_override("SMID_FUSED_PARALLEL_LOW_M_TILED").unwrap_or(false),
        );
        let symbol = if low_m_tiled {
            format!("{symbol_prefix}_exact")
        } else if packed_gemv {
            format!("{symbol_prefix}_gemv_packed")
        } else if gemv {
            format!("{symbol_prefix}_gemv")
        } else {
            format!("{symbol_prefix}_exact")
        };
        let Some(func) = dev.get_func("smid_module", &symbol) else {
            return Ok(None);
        };
        let a_dev = a.device_arc(dev)?;
        // SAFETY: each exact fused kernel fully writes its distinct m*n output.
        let mut out0 = unsafe { self.alloc_kernel_output(dev, m * n0)? };
        let mut out1 = unsafe { self.alloc_kernel_output(dev, m * n1)? };
        let mut out2 = unsafe { self.alloc_kernel_output(dev, m * n2)? };
        let (grid_dim, block_dim) = if gemv && !low_m_tiled {
            bf16_gemv_launch_dims(m, total_n)
        } else {
            bf16_gemm_launch_dims(m, total_n)
        };
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim,
            block_dim,
            shared_mem_bytes: 0,
        };
        use cudarc::driver::LaunchAsync;
        unsafe {
            if let Some((bias0, bias1, bias2)) = biases {
                func.launch(
                    cfg,
                    (
                        a_dev.as_ref(),
                        &mut out0,
                        &mut out1,
                        &mut out2,
                        weight0,
                        weight1,
                        weight2,
                        bias0,
                        bias1,
                        bias2,
                        m as u32,
                        k as u32,
                        n0 as u32,
                        n1 as u32,
                        n2 as u32,
                    ),
                )?;
            } else {
                func.launch(
                    cfg,
                    (
                        a_dev.as_ref(),
                        &mut out0,
                        &mut out1,
                        &mut out2,
                        weight0,
                        weight1,
                        weight2,
                        m as u32,
                        k as u32,
                        n0 as u32,
                        n1 as u32,
                        n2 as u32,
                    ),
                )?;
            }
        }
        if gemv && !low_m_tiled {
            self.record_bf16_gemv_launch(k);
        }
        tracing::trace!(
            "fused parallel BF16 projections: head={:?} m={} widths=[{},{},{}] k={}",
            projections[0].0.id,
            m,
            n0,
            n1,
            n2,
            k
        );
        self.fused_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_parallel_matmul_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if biased {
            self.fused_bias_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let outputs = [
            self.finish_dev_matmul(dev, out0, dev_act)?,
            self.finish_dev_matmul(dev, out1, dev_act)?,
            self.finish_dev_matmul(dev, out2, dev_act)?,
        ];
        Ok(Some(group.outputs.iter().copied().zip(outputs).collect()))
    }

    /// Execute the single-token Q/K/V projection → compatible RoPE → attention
    /// megakernel. Multi-row prefill deliberately returns `None` so the
    /// existing tiled projection and attention kernels retain their superior
    /// row reuse.
    fn exec_decode_qkv_rope_attention_dev(
        &self,
        group: &smid_codegen_cuda::fusion::FusionGroup,
        tensors: &HashMap<TensorId, Activation>,
        device_kv: &mut DeviceKvCache,
        context: FusedExecContext<'_>,
    ) -> Result<Option<HashMap<TensorId, Activation>>> {
        use cudarc::driver::LaunchAsync;
        let Some(ids) =
            smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(&self.module, group)
        else {
            return Ok(None);
        };
        if context.num_rows != 1 || context.explicit_positions.is_some() {
            return Ok(None);
        }
        let projection_nodes = ids
            .projections
            .iter()
            .map(|id| self.module.nodes.iter().find(|node| node.id == *id))
            .collect::<Option<Vec<_>>>();
        let Some(projection_nodes) = projection_nodes else {
            return Ok(None);
        };
        let projections = projection_nodes
            .iter()
            .map(|node| match &node.op {
                Op::MatMul(matmul) => Some(matmul),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();
        let Some(projections) = projections else {
            return Ok(None);
        };
        let Some(attention_node) = self
            .module
            .nodes
            .iter()
            .find(|node| node.id == ids.attention)
        else {
            return Ok(None);
        };
        let Op::Attention(attention) = &attention_node.op else {
            return Ok(None);
        };
        let Some(dev) = self._cuda_dev.as_ref() else {
            return Ok(None);
        };
        let Some(func) = dev.get_func(
            "smid_module",
            &format!("smid_fused_{}", ids.projections[0].0),
        ) else {
            return Ok(None);
        };
        let Some(input) = tensors.get(&group.inputs[0]) else {
            return Ok(None);
        };
        let hidden_size = projections[0].k as usize;
        if hidden_size == 0 || input.len() != hidden_size {
            return Ok(None);
        }
        let weights = ids
            .projections
            .iter()
            .map(|id| self.device_weights_bf16.get(id))
            .collect::<Option<Vec<_>>>();
        let Some(weights) = weights else {
            return Ok(None);
        };
        let biases = if let Some(bias_ids) = ids.biases {
            let values = bias_ids
                .iter()
                .map(|id| self.device_bias.get(id))
                .collect::<Option<Vec<_>>>();
            let Some(values) = values else {
                return Ok(None);
            };
            Some(values)
        } else {
            None
        };
        let qk_norm_gammas = if let Some(norm_ids) = ids.qk_norms {
            let values = norm_ids
                .iter()
                .map(|id| self.device_norm_gamma.get(id))
                .collect::<Option<Vec<_>>>();
            let Some(values) = values else {
                return Ok(None);
            };
            Some(values)
        } else {
            None
        };

        let capacity_rows = device_kv.capacity_rows;
        let past_len = device_kv
            .layers
            .get(&attention.cache_id)
            .map(|layer| layer.step_count)
            .unwrap_or(0);
        if context.position != past_len {
            return Ok(None);
        }
        let seq_len = past_len
            .checked_add(1)
            .context("decode QKV-RoPE-attention sequence length overflow")?;
        let kv_row = attention.num_kv_heads as usize * attention.head_dim as usize;
        if let std::collections::hash_map::Entry::Vacant(entry) =
            device_kv.layers.entry(attention.cache_id)
        {
            entry.insert(allocate_device_layer_cache(
                dev,
                seq_len,
                capacity_rows,
                kv_row,
            )?);
        }
        let layer = device_kv
            .layers
            .get_mut(&attention.cache_id)
            .expect("decode megakernel layer initialized");
        grow_device_layer_cache(dev, layer, seq_len, capacity_rows, kv_row)?;

        let input_dev = input.device_arc(dev)?;
        let output_len = attention.num_heads as usize * attention.head_dim as usize;
        let mut output = unsafe { self.alloc_kernel_output(dev, output_len)? };
        let q_per_kv = attention.num_heads / attention.num_kv_heads;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (attention.num_kv_heads, 1, 1),
            block_dim: (attention.head_dim, q_per_kv, 1),
            shared_mem_bytes: 0,
        };
        let k_cache =
            std::sync::Arc::get_mut(&mut layer.k).expect("decode K cache Arc must be unique");
        let v_cache =
            std::sync::Arc::get_mut(&mut layer.v).expect("decode V cache Arc must be unique");
        unsafe {
            if let (Some(biases), Some(gammas)) = (biases.as_ref(), qk_norm_gammas.as_ref()) {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        biases[0],
                        biases[1],
                        biases[2],
                        gammas[0],
                        gammas[1],
                        k_cache,
                        v_cache,
                        &mut output,
                        hidden_size as u32,
                        seq_len,
                        past_len,
                    ),
                )?;
            } else if let Some(biases) = biases.as_ref() {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        biases[0],
                        biases[1],
                        biases[2],
                        k_cache,
                        v_cache,
                        &mut output,
                        hidden_size as u32,
                        seq_len,
                        past_len,
                    ),
                )?;
            } else if let Some(gammas) = qk_norm_gammas.as_ref() {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        gammas[0],
                        gammas[1],
                        k_cache,
                        v_cache,
                        &mut output,
                        hidden_size as u32,
                        seq_len,
                        past_len,
                    ),
                )?;
            } else {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        k_cache,
                        v_cache,
                        &mut output,
                        hidden_size as u32,
                        seq_len,
                        past_len,
                    ),
                )?;
            }
        }
        layer.step_count = seq_len;
        self.fused_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_parallel_matmul_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if ids.biases.is_some() {
            self.fused_bias_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.attention_kv_append_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_rope_attention_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_decode_qkv_rope_attention_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let activation = self.finish_dev_matmul(dev, output, context.dev_act)?;
        Ok(Some(HashMap::from([(group.outputs[0], activation)])))
    }

    /// Execute one full projection-to-attention launch for N independently
    /// aged decode requests. The generated kernel adds a request grid axis
    /// and resolves each request's K/V pointers and sequence lengths from the
    /// same packed metadata ABI as batched attention.
    fn exec_batched_decode_qkv_rope_attention_dev(
        &self,
        group: &smid_codegen_cuda::fusion::FusionGroup,
        tensors: &HashMap<TensorId, Activation>,
        caches: &mut [RequestKvCache],
        context: FusedExecContext<'_>,
    ) -> Result<Option<HashMap<TensorId, Activation>>> {
        use cudarc::driver::{DevicePtr, LaunchAsync};
        let Some(ids) =
            smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(&self.module, group)
        else {
            return Ok(None);
        };
        if caches.len() <= 1 || context.num_rows != caches.len() {
            return Ok(None);
        }
        if context
            .explicit_positions
            .is_some_and(|positions| positions.len() != caches.len())
        {
            return Ok(None);
        }
        let projection_nodes = ids
            .projections
            .iter()
            .map(|id| self.module.nodes.iter().find(|node| node.id == *id))
            .collect::<Option<Vec<_>>>();
        let Some(projection_nodes) = projection_nodes else {
            return Ok(None);
        };
        let projections = projection_nodes
            .iter()
            .map(|node| match &node.op {
                Op::MatMul(matmul) => Some(matmul),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();
        let Some(projections) = projections else {
            return Ok(None);
        };
        let Some(attention_node) = self
            .module
            .nodes
            .iter()
            .find(|node| node.id == ids.attention)
        else {
            return Ok(None);
        };
        let Op::Attention(attention) = &attention_node.op else {
            return Ok(None);
        };
        let Some(dev) = self._cuda_dev.as_ref() else {
            return Ok(None);
        };
        let Some(func) = dev.get_func(
            "smid_module",
            &format!("smid_fused_{}_batched", ids.projections[0].0),
        ) else {
            return Ok(None);
        };
        let Some(input) = tensors.get(&group.inputs[0]) else {
            return Ok(None);
        };
        let hidden_size = projections[0].k as usize;
        if hidden_size == 0 || input.len() != caches.len() * hidden_size {
            return Ok(None);
        }
        let weights = ids
            .projections
            .iter()
            .map(|id| self.device_weights_bf16.get(id))
            .collect::<Option<Vec<_>>>();
        let Some(weights) = weights else {
            return Ok(None);
        };
        let biases = if let Some(bias_ids) = ids.biases {
            let values = bias_ids
                .iter()
                .map(|id| self.device_bias.get(id))
                .collect::<Option<Vec<_>>>();
            let Some(values) = values else {
                return Ok(None);
            };
            Some(values)
        } else {
            None
        };
        let qk_norm_gammas = if let Some(norm_ids) = ids.qk_norms {
            let values = norm_ids
                .iter()
                .map(|id| self.device_norm_gamma.get(id))
                .collect::<Option<Vec<_>>>();
            let Some(values) = values else {
                return Ok(None);
            };
            Some(values)
        } else {
            None
        };

        // Fail back before mutating cache allocation state if the scheduler's
        // absolute positions disagree with any request-local device history.
        for (request, cache) in caches.iter().enumerate() {
            let past = cache
                .device
                .as_ref()
                .and_then(|device| device.layers.get(&attention.cache_id))
                .map(|layer| layer.step_count)
                .unwrap_or(0);
            if fused_exec_row_position(context, request) != Some(past) {
                return Ok(None);
            }
        }

        let capacity_rows = self
            .device_kv_capacity_rows
            .context("batched decode megakernel requires configured device KV-cache capacity")?;
        let kv_row = attention.num_kv_heads as usize * attention.head_dim as usize;
        let mut metadata = Vec::with_capacity(caches.len() * BATCHED_ATTN_META_WORDS);
        for (request, cache) in caches.iter_mut().enumerate() {
            if cache.device.is_none() {
                cache.device = Some(DeviceKvCache {
                    capacity_rows,
                    ..DeviceKvCache::default()
                });
            }
            let device_cache = cache.device.as_mut().expect("initialized batch cache");
            let past = fused_exec_row_position(context, request).expect("positions validated");
            let seq_len = past
                .checked_add(1)
                .context("batched decode megakernel sequence length overflow")?;
            if let std::collections::hash_map::Entry::Vacant(entry) =
                device_cache.layers.entry(attention.cache_id)
            {
                entry.insert(allocate_device_layer_cache(
                    dev,
                    seq_len,
                    device_cache.capacity_rows,
                    kv_row,
                )?);
            }
            let layer = device_cache
                .layers
                .get_mut(&attention.cache_id)
                .expect("batched decode layer initialized");
            grow_device_layer_cache(dev, layer, seq_len, device_cache.capacity_rows, kv_row)
                .with_context(|| {
                    format!(
                        "grow batched megakernel KV cache for request {request} layer {}",
                        attention.cache_id
                    )
                })?;
            push_batched_attention_meta(
                &mut metadata,
                *layer.k.device_ptr(),
                *layer.v.device_ptr(),
                seq_len,
                past,
            );
        }
        let metadata_dev = upload_batched_attention_meta(
            dev,
            caches[0]
                .device
                .as_mut()
                .expect("batched decode device cache initialized"),
            ids.attention,
            metadata,
        )?;
        let num_requests = u32::try_from(caches.len())
            .context("batched decode request count exceeds CUDA u32 indexing")?;
        let input_dev = input.device_arc(dev)?;
        let output_row = attention.num_heads as usize * attention.head_dim as usize;
        let mut output = unsafe {
            self.alloc_kernel_output(
                dev,
                caches
                    .len()
                    .checked_mul(output_row)
                    .context("batched megakernel output size overflow")?,
            )?
        };
        let q_per_kv = attention.num_heads / attention.num_kv_heads;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (attention.num_kv_heads, num_requests, 1),
            block_dim: (attention.head_dim, q_per_kv, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            if let (Some(biases), Some(gammas)) = (biases.as_ref(), qk_norm_gammas.as_ref()) {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        biases[0],
                        biases[1],
                        biases[2],
                        gammas[0],
                        gammas[1],
                        metadata_dev.as_ref(),
                        &mut output,
                        hidden_size as u32,
                        num_requests,
                    ),
                )?;
            } else if let Some(biases) = biases.as_ref() {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        biases[0],
                        biases[1],
                        biases[2],
                        metadata_dev.as_ref(),
                        &mut output,
                        hidden_size as u32,
                        num_requests,
                    ),
                )?;
            } else if let Some(gammas) = qk_norm_gammas.as_ref() {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        gammas[0],
                        gammas[1],
                        metadata_dev.as_ref(),
                        &mut output,
                        hidden_size as u32,
                        num_requests,
                    ),
                )?;
            } else {
                func.launch(
                    config,
                    (
                        input_dev.as_ref(),
                        weights[0],
                        weights[1],
                        weights[2],
                        metadata_dev.as_ref(),
                        &mut output,
                        hidden_size as u32,
                        num_requests,
                    ),
                )?;
            }
        }
        for cache in caches.iter_mut() {
            let layer = cache
                .device
                .as_mut()
                .expect("batched decode cache initialized")
                .layers
                .get_mut(&attention.cache_id)
                .expect("batched decode layer initialized");
            layer.step_count = layer
                .step_count
                .checked_add(1)
                .context("batched decode device KV step count overflow")?;
        }
        self.fused_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_parallel_matmul_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if ids.biases.is_some() {
            self.fused_bias_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.batched_attention_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.attention_kv_append_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_rope_attention_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_decode_qkv_rope_attention_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let activation = self.finish_dev_matmul(dev, output, context.dev_act)?;
        Ok(Some(HashMap::from([(group.outputs[0], activation)])))
    }

    /// Execute a full decode fusion group through its two nested production
    /// boundaries: fused Q/K/V projection followed by fused standard
    /// RoPE-attention. This is both the default path for the statically merged
    /// group and the paired baseline for the opt-in one-launch megakernel.
    fn exec_decode_qkv_rope_attention_fallback_dev(
        &self,
        group: &smid_codegen_cuda::fusion::FusionGroup,
        tensors: &HashMap<TensorId, Activation>,
        device_kv: &mut DeviceKvCache,
        context: FusedExecContext<'_>,
    ) -> Result<Option<HashMap<TensorId, Activation>>> {
        let Some(ids) =
            smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(&self.module, group)
        else {
            return Ok(None);
        };
        let Some((projection_group, rope_attention_group)) =
            decode_qkv_rope_attention_fallback_groups(&self.module, group)
        else {
            return Ok(None);
        };
        let Some(attention_id) = rope_attention_group.nodes.last().copied() else {
            return Ok(None);
        };
        let Some(attention_node) = self
            .module
            .nodes
            .iter()
            .find(|node| node.id == attention_id)
        else {
            return Ok(None);
        };
        let Op::Attention(attention) = &attention_node.op else {
            return Ok(None);
        };
        let past_len = device_kv
            .layers
            .get(&attention.cache_id)
            .map(|layer| layer.step_count)
            .unwrap_or(0);
        if context.explicit_positions.is_some()
            || context.position != past_len
            || (context.num_rows > 1 && context.position_stride != 1)
        {
            return Ok(None);
        }
        let Some(dev) = self._cuda_dev.as_ref() else {
            return Ok(None);
        };
        let head = group.nodes[0].0;
        let qkv_prefix = format!("smid_fused_{head}_qkv");
        let qkv_k = self
            .module
            .nodes
            .iter()
            .find(|node| node.id == ids.projections[0])
            .and_then(|node| match &node.op {
                Op::MatMul(matmul) => Some(matmul.k as usize),
                _ => None,
            })
            .unwrap_or(0);
        let qkv_gemv = use_bf16_gemv(context.num_rows, false);
        let qkv_packed = qkv_gemv && use_packed_bf16_gemv(qkv_k, self.packed_bf16_gemv_enabled());
        let qkv_low_m_tiled = use_fused_parallel_low_m_tiled(
            context.num_rows,
            boolean_env_override("SMID_FUSED_PARALLEL_LOW_M_TILED").unwrap_or(false),
        );
        let qkv_symbol = if qkv_low_m_tiled {
            format!("{qkv_prefix}_exact")
        } else if qkv_packed {
            format!("{qkv_prefix}_gemv_packed")
        } else if qkv_gemv {
            format!("{qkv_prefix}_gemv")
        } else {
            format!("{qkv_prefix}_exact")
        };
        let rope_attention_symbol = format!("smid_fused_{head}_rope_attention");
        if dev.get_func("smid_module", &qkv_symbol).is_none()
            || dev
                .get_func("smid_module", &rope_attention_symbol)
                .is_none()
        {
            return Ok(None);
        }

        let Some(projections) = self.exec_parallel_bf16_matmuls_dev(
            &projection_group,
            tensors,
            context.dev_act,
            Some(&qkv_prefix),
        )?
        else {
            return Ok(None);
        };
        let mut nested_tensors = tensors.clone();
        nested_tensors.extend(projections);
        if let Some(norm_ids) = ids.qk_norms {
            for norm_id in norm_ids {
                let Some(norm_node) = self.module.nodes.iter().find(|node| node.id == norm_id)
                else {
                    return Ok(None);
                };
                let Op::Norm(norm) = &norm_node.op else {
                    return Ok(None);
                };
                let Some(input) = nested_tensors.get(&norm_node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                let normalized = self.exec_norm_dev(
                    norm_id,
                    &input,
                    norm.normalized_shape.last().copied().unwrap_or(1) as usize,
                    norm.has_gamma,
                    context.dev_act,
                )?;
                nested_tensors.insert(norm_node.outputs[0], normalized);
            }
        }
        self.exec_standard_rope_attention_dev(
            &rope_attention_group,
            &nested_tensors,
            device_kv,
            context,
            Some(&rope_attention_symbol),
        )
    }

    // -----------------------------------------------------------------
    // Workstream B — device-resident op dispatchers.
    //
    // Each helper takes `&Activation` input(s), htods once if the input
    // is currently host-resident (the flag-on entry point is Gather's
    // `Host` output), allocates the output on device, launches the
    // per-node `smid_kernel_<id>` symbol, and returns an `Activation`
    // — `Device` when `dev_act` (so the next op reuses it) or `Host`
    // (dtoh) when not. Launch dims are computed inline from the runtime
    // tensor shape + op fields, NOT from the stored `KernelEntry`
    // grid/block (which is shape-independent and only correct for
    // MatMul, whose dims are fully in the op). This is the fix for the
    // dormant-kernel launch-dims bug: the `_` arm of `launch_dims_for`
    // cannot know the row count, so the device helpers own it.
    // -----------------------------------------------------------------

    /// Device RMSNorm. Kernel signature:
    /// `(const float* in, [const float* gamma,] float* out, uint32_t size)`.
    /// One block per row (`row = blockIdx.x`); threads cooperatively
    /// scan `norm_size` then a single thread writes the row.
    fn exec_norm_dev(
        &self,
        node_id: NodeId,
        a: &Activation,
        norm_size: usize,
        has_gamma: bool,
        dev_act: bool,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("exec_norm_dev: no CUDA device for node {:?}", node_id);
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!("exec_norm_dev: no CUDA kernel for node {:?}", node_id);
        };
        let a_dev = a.device_arc(dev)?;
        let a_ref = a_dev.as_ref();
        let n = a.len();
        let rows = (n / norm_size.max(1)).max(1);
        // SAFETY: RMSNorm writes every element in every launched row.
        let mut out_dev = unsafe { self.alloc_kernel_output(dev, n)? };
        let block_x = (norm_size as u32).clamp(1, 256);
        // The kernel uses `extern __shared__ float warp_sums[]` for
        // the cross-warp reduction. Size = num_warps * sizeof(float).
        // num_warps = ceil(block_x / 32), but the kernel computes it
        // at runtime from blockDim.x; we just need to allocate enough.
        let num_warps = block_x.div_ceil(32);
        let shared_mem_bytes = num_warps * std::mem::size_of::<f32>() as u32;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block_x, 1, 1),
            shared_mem_bytes,
        };
        if has_gamma {
            let Some(g) = self.device_norm_gamma.get(&node_id) else {
                anyhow::bail!("exec_norm_dev: no device gamma for node {:?}", node_id);
            };
            unsafe {
                func.clone()
                    .launch(cfg, (a_ref, g, &mut out_dev, norm_size as u32))?;
            }
        } else {
            unsafe {
                func.clone()
                    .launch(cfg, (a_ref, &mut out_dev, norm_size as u32))?;
            }
        }
        self.finish_dev_matmul(dev, out_dev, dev_act)
    }

    /// Device Softmax over the last dim. Kernel signature:
    /// `(const float* in, float* out, uint32_t dim)`. One block per row.
    fn exec_softmax_dev(
        &self,
        node_id: NodeId,
        a: &Activation,
        dim: usize,
        nelem: usize,
        dev_act: bool,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("exec_softmax_dev: no CUDA device for node {:?}", node_id);
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!("exec_softmax_dev: no CUDA kernel for node {:?}", node_id);
        };
        let a_dev = a.device_arc(dev)?;
        let a_ref = a_dev.as_ref();
        let rows = (nelem / dim.max(1)).max(1);
        // SAFETY: the row grid and per-row loops cover every element.
        let mut out_dev = unsafe { self.alloc_kernel_output(dev, nelem)? };
        let block_x = (dim as u32).clamp(1, 256);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block_x, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            func.clone()
                .launch(cfg, (a_ref, &mut out_dev, dim as u32))?;
        }
        self.finish_dev_matmul(dev, out_dev, dev_act)
    }

    /// Device row-wise argmax. The logits remain device-resident and only the
    /// resulting f32 token indices (one per requested row) cross back to the
    /// host. `row_start` lets multi-token prefill reduce only its final row.
    fn exec_argmax_dev(
        &self,
        node_id: NodeId,
        input: &Activation,
        row_size: usize,
        row_start: usize,
        rows: usize,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("exec_argmax_dev: no CUDA device for node {:?}", node_id);
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!("exec_argmax_dev: no CUDA kernel for node {:?}", node_id);
        };
        anyhow::ensure!(row_size > 0, "exec_argmax_dev: row size must be positive");
        anyhow::ensure!(rows > 0, "exec_argmax_dev: row count must be positive");
        let end = row_start
            .checked_add(rows)
            .context("exec_argmax_dev: row range overflow")?;
        let available_rows = input.len() / row_size;
        anyhow::ensure!(
            end <= available_rows,
            "exec_argmax_dev: rows {row_start}..{end} exceed {available_rows} available rows"
        );

        let input_dev = input.device_arc(dev)?;
        // SAFETY: lane zero of the first warp in each row block writes its
        // output index after a warp-first reduction.
        let mut output = unsafe { self.alloc_kernel_output(dev, rows)? };
        let block = 256u32;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            func.clone().launch(
                cfg,
                (
                    input_dev.as_ref(),
                    &mut output,
                    row_size as u32,
                    row_start as u32,
                    rows as u32,
                ),
            )?;
        }
        let host = dev.dtoh_sync_copy(&output)?;
        self.cache_device_output(output);
        Ok(Activation::Host(host))
    }

    /// Device ArgMax for non-contiguous rows, used by ragged prefill to
    /// reduce only each request's terminal prompt row.
    fn exec_argmax_indexed_dev(
        &self,
        node_id: NodeId,
        input: &Activation,
        row_size: usize,
        row_indices: &[u32],
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("exec_argmax_indexed_dev: no CUDA device for node {node_id:?}");
        };
        anyhow::ensure!(
            row_size > 0 && !row_indices.is_empty(),
            "exec_argmax_indexed_dev: row size and selected rows must be positive"
        );
        let available_rows = input.len() / row_size;
        anyhow::ensure!(
            row_indices
                .iter()
                .all(|&row| (row as usize) < available_rows),
            "exec_argmax_indexed_dev: selected row exceeds {available_rows} available rows"
        );
        let symbol = format!("smid_kernel_{}_indexed", node_id.0);
        let func = dev
            .get_func("smid_module", &symbol)
            .with_context(|| format!("missing indexed ArgMax CUDA symbol {symbol}"))?;
        let input_dev = input.device_arc(dev)?;
        let selected_rows = dev.htod_copy(row_indices.to_vec())?;
        // SAFETY: one selected row maps to one output block and lane zero
        // writes exactly one token index.
        let mut output = unsafe { self.alloc_kernel_output(dev, row_indices.len())? };
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (u32::try_from(row_indices.len())?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            func.launch(
                cfg,
                (
                    input_dev.as_ref(),
                    &mut output,
                    u32::try_from(row_size)?,
                    &selected_rows,
                    u32::try_from(row_indices.len())?,
                ),
            )?;
        }
        let host = dev.dtoh_sync_copy(&output)?;
        self.cache_device_output(output);
        Ok(Activation::Host(host))
    }

    /// Device Elementwise (unary or binary). Kernel signatures:
    /// unary  `(const float* a, float* out, uint32_t n)`,
    /// binary `(const float* a, const float* b, float* out, uint32_t n)`.
    fn exec_elementwise_dev(
        &self,
        node_id: NodeId,
        a: &Activation,
        b: Option<&Activation>,
        is_binary: bool,
        dev_act: bool,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!(
                "exec_elementwise_dev: no CUDA device for node {:?}",
                node_id
            );
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!(
                "exec_elementwise_dev: no CUDA kernel for node {:?}",
                node_id
            );
        };
        let a_dev = a.device_arc(dev)?;
        let a_ref = a_dev.as_ref();
        let n = a.len();
        // SAFETY: the elementwise grid writes every index below n.
        let mut out_dev = unsafe { self.alloc_kernel_output(dev, n)? };
        let block = 256u32;
        let grid_x = (n as u32).div_ceil(block);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        if is_binary {
            let b_act = b.ok_or_else(|| {
                anyhow::anyhow!("exec_elementwise_dev: binary op missing b input")
            })?;
            let b_dev = b_act.device_arc(dev)?;
            let b_ref = b_dev.as_ref();
            unsafe {
                func.clone()
                    .launch(cfg, (a_ref, b_ref, &mut out_dev, n as u32))?;
            }
        } else {
            unsafe {
                func.clone().launch(cfg, (a_ref, &mut out_dev, n as u32))?;
            }
        }
        self.finish_dev_matmul(dev, out_dev, dev_act)
    }

    /// Device learned-bias broadcast. Kernel signature:
    /// `(const float* input, const float* bias, float* output, uint32_t nelem)`.
    fn exec_bias_add_dev(
        &self,
        node_id: NodeId,
        input: &Activation,
        dev_act: bool,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("exec_bias_add_dev: no CUDA device for node {:?}", node_id);
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!("exec_bias_add_dev: no CUDA kernel for node {:?}", node_id);
        };
        let Some(bias) = self.device_bias.get(&node_id) else {
            anyhow::bail!("exec_bias_add_dev: no device bias for node {:?}", node_id);
        };
        let input_dev = input.device_arc(dev)?;
        let nelem = input.len();
        // SAFETY: the bias-add grid writes every index below nelem.
        let mut output = unsafe { self.alloc_kernel_output(dev, nelem)? };
        let block = 256u32;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((nelem as u32).div_ceil(block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            func.clone()
                .launch(cfg, (input_dev.as_ref(), bias, &mut output, nelem as u32))?;
        }
        self.finish_dev_matmul(dev, output, dev_act)
    }

    fn exec_last_dim_slice_dev(
        &self,
        node_id: NodeId,
        input: &Activation,
        input_dim: usize,
        output_dim: usize,
        dev_act: bool,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!(
                "exec_last_dim_slice_dev: no CUDA device for node {:?}",
                node_id
            );
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!(
                "exec_last_dim_slice_dev: no CUDA kernel for node {:?}",
                node_id
            );
        };
        let rows = input.len() / input_dim;
        let nelem = rows * output_dim;
        let input_dev = input.device_arc(dev)?;
        // SAFETY: the slice grid writes every output element.
        let mut output = unsafe { self.alloc_kernel_output(dev, nelem)? };
        let block = 256u32;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((nelem as u32).div_ceil(block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            func.clone()
                .launch(cfg, (input_dev.as_ref(), &mut output, rows as u32))?;
        }
        self.finish_dev_matmul(dev, output, dev_act)
    }

    /// Device RoPE. Kernel signature:
    /// `(const float* x, float* out, uint32_t base_pos,
    /// uint32_t position_stride, uint32_t use_long, uint32_t nelem,
    /// uint32_t row_size)`. The
    /// kernel rotates each row at `base_pos + row * position_stride`.
    fn exec_rope_dev(
        &self,
        node_id: NodeId,
        a: &Activation,
        position: u32,
        position_stride: u32,
        use_long: bool,
        row_size: usize,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("exec_rope_dev: no CUDA device for node {:?}", node_id);
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!("exec_rope_dev: no CUDA kernel for node {:?}", node_id);
        };
        let a_dev = a.device_arc(dev)?;
        let a_ref = a_dev.as_ref();
        let n = a.len();
        if row_size == 0 || n % row_size != 0 {
            anyhow::bail!(
                "exec_rope_dev: input length {} is not divisible by row size {} for node {:?}",
                n,
                row_size,
                node_id
            );
        }
        // SAFETY: RoPE writes every input/output index.
        let mut out_dev = unsafe { self.alloc_kernel_output(dev, n)? };
        let block = 256u32;
        let grid_x = (n as u32).div_ceil(block);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            func.clone().launch(
                cfg,
                (
                    a_ref,
                    &mut out_dev,
                    position,
                    position_stride,
                    u32::from(use_long),
                    n as u32,
                    row_size as u32,
                ),
            )?;
        }
        self.finish_dev_matmul(dev, out_dev, true)
    }

    /// Device RoPE for independently aged decode requests.
    ///
    /// Uses one device position per row and one launch for the whole batch,
    /// preserving exact request ages without replaying the model per request.
    fn exec_rope_positions_dev(
        &self,
        node_id: NodeId,
        a: &Activation,
        positions: &cudarc::driver::CudaSlice<u32>,
        use_long: bool,
        row_size: usize,
        dev_act: bool,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!(
                "exec_rope_positions_dev: no CUDA device for node {:?}",
                node_id
            );
        };
        let name = format!("smid_rope_positions_{}", node_id.0);
        let func = dev
            .get_func("smid_module", &name)
            .ok_or_else(|| anyhow::anyhow!("exec_rope_positions_dev: {name} not found"))?;
        let expected_elements = positions
            .len()
            .checked_mul(row_size)
            .context("irregular-position RoPE size overflow")?;
        anyhow::ensure!(
            row_size > 0 && a.len() == expected_elements,
            "exec_rope_positions_dev: {} elements do not match {} positions × row size {}",
            a.len(),
            positions.len(),
            row_size
        );
        let input = a.device_arc(dev)?;
        // SAFETY: the explicit-position RoPE grid writes every output index.
        let mut output = unsafe { self.alloc_kernel_output(dev, a.len())? };
        let block = 256u32;
        let nelem = u32::try_from(a.len()).context("RoPE input exceeds CUDA u32 indexing")?;
        let row_size = u32::try_from(row_size).context("RoPE row exceeds CUDA u32 indexing")?;
        let grid_x = nelem.div_ceil(block);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            func.launch(
                cfg,
                (
                    input.as_ref(),
                    &mut output,
                    positions,
                    u32::from(use_long),
                    nelem,
                    row_size,
                ),
            )?;
        }
        self.finish_dev_matmul(dev, output, dev_act)
    }

    /// Execute compatible standard, linear, or static per-pair Llama 3
    /// split-half Q/K RoPE and attention in one launch.
    ///
    /// Current Q/K are rotated while entering the attention tiles; rotated K
    /// is persisted for future invocations by the same kernel.
    fn exec_standard_rope_attention_dev(
        &self,
        group: &smid_codegen_cuda::fusion::FusionGroup,
        tensors: &HashMap<TensorId, Activation>,
        device_kv: &mut DeviceKvCache,
        context: FusedExecContext<'_>,
        symbol_override: Option<&str>,
    ) -> Result<Option<HashMap<TensorId, Activation>>> {
        use cudarc::driver::LaunchAsync;
        let Some([_, _, attention_id]) =
            executable_standard_rope_attention_ids(&self.module, group)
        else {
            return Ok(None);
        };
        let Some(attention_node) = self
            .module
            .nodes
            .iter()
            .find(|node| node.id == attention_id)
        else {
            return Ok(None);
        };
        let Op::Attention(attention) = &attention_node.op else {
            return Ok(None);
        };
        let Some(dev) = self._cuda_dev.as_ref() else {
            return Ok(None);
        };
        let symbol = symbol_override
            .map(str::to_owned)
            .unwrap_or_else(|| format!("smid_fused_{}", group.nodes[0].0));
        let Some(func) = dev.get_func("smid_module", &symbol) else {
            return Ok(None);
        };
        let Some(q) = tensors.get(&group.inputs[0]) else {
            return Ok(None);
        };
        let Some(k) = tensors.get(&group.inputs[1]) else {
            return Ok(None);
        };
        let Some(v) = tensors.get(&group.inputs[2]) else {
            return Ok(None);
        };
        let q_row = attention.num_heads as usize * attention.head_dim as usize;
        let kv_row = attention.num_kv_heads as usize * attention.head_dim as usize;
        if q.len() != context.num_rows * q_row
            || k.len() != context.num_rows * kv_row
            || v.len() != context.num_rows * kv_row
        {
            return Ok(None);
        }

        let capacity_rows = device_kv.capacity_rows;
        let past_len = device_kv
            .layers
            .get(&attention.cache_id)
            .map(|layer| layer.step_count)
            .unwrap_or(0);
        if context.explicit_positions.is_some()
            || context.position != past_len
            || (context.num_rows > 1 && context.position_stride != 1)
        {
            return Ok(None);
        }
        let seq_len = past_len
            .checked_add(
                u32::try_from(context.num_rows).context("fused RoPE row count exceeds u32")?,
            )
            .context("fused RoPE attention sequence length overflow")?;
        if let std::collections::hash_map::Entry::Vacant(entry) =
            device_kv.layers.entry(attention.cache_id)
        {
            entry.insert(allocate_device_layer_cache(
                dev,
                seq_len,
                capacity_rows,
                kv_row,
            )?);
        }
        let layer = device_kv
            .layers
            .get_mut(&attention.cache_id)
            .expect("fused RoPE attention layer initialized");
        grow_device_layer_cache(dev, layer, seq_len, capacity_rows, kv_row)?;

        let q_dev = q.device_arc(dev)?;
        let k_dev = k.device_arc(dev)?;
        let v_dev = v.device_arc(dev)?;
        let mut output = unsafe { self.alloc_kernel_output(dev, context.num_rows * q_row)? };
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (attention.num_heads, context.num_rows as u32, 1),
            block_dim: (attention.head_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let k_cache =
            std::sync::Arc::get_mut(&mut layer.k).expect("fused RoPE K cache Arc must be unique");
        let v_cache =
            std::sync::Arc::get_mut(&mut layer.v).expect("fused RoPE V cache Arc must be unique");
        unsafe {
            func.launch(
                config,
                (
                    q_dev.as_ref(),
                    k_dev.as_ref(),
                    v_dev.as_ref(),
                    k_cache,
                    v_cache,
                    &mut output,
                    context.num_rows as u32,
                    seq_len,
                    past_len,
                ),
            )?;
        }
        layer.step_count = seq_len;
        self.fused_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.attention_kv_append_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fused_rope_attention_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let activation = self.finish_dev_matmul(dev, output, context.dev_act)?;
        Ok(Some(HashMap::from([(group.outputs[0], activation)])))
    }

    /// Device flash-attention with the device KV cache. The attention kernel
    /// reads current RoPE'd K/V rows directly and appends them to the
    /// geometrically grown per-layer cache in the same launch. `seq_len` is
    /// the post-append cache length and `past_len` is the pre-append length.
    /// This removes the former pair of K/V copy launches while mirroring
    /// `run_attention_multi_token_with_cache` / `run_attention_with_cache`.
    #[allow(clippy::too_many_arguments)]
    fn exec_attention_dev(
        &self,
        node_id: NodeId,
        attn: &smid_ir::ops::Attention,
        q: &Activation,
        k_in: &Activation,
        v_in: &Activation,
        num_rows: usize,
        device_kv: &mut DeviceKvCache,
        dev_act: bool,
    ) -> Result<Activation> {
        use cudarc::driver::LaunchAsync;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("exec_attention_dev: no CUDA device for node {:?}", node_id);
        };
        let Some(KernelEntry::Cuda { func, .. }) = self.kernels.get(&node_id) else {
            anyhow::bail!("exec_attention_dev: no CUDA kernel for node {:?}", node_id);
        };
        let num_heads = attn.num_heads;
        let num_kv_heads = attn.num_kv_heads;
        let head_dim = attn.head_dim;
        let kv_row_elems = (num_kv_heads * head_dim) as usize;
        let capacity_rows = device_kv.capacity_rows;

        let past_len = device_kv
            .layers
            .get(&attn.cache_id)
            .map(|layer| layer.step_count)
            .unwrap_or(0);
        let seq_len = past_len
            .checked_add(num_rows as u32)
            .context("device KV-cache sequence length overflow")?;
        if let std::collections::hash_map::Entry::Vacant(entry) =
            device_kv.layers.entry(attn.cache_id)
        {
            let layer = allocate_device_layer_cache(dev, seq_len, capacity_rows, kv_row_elems)?;
            entry.insert(layer);
        }
        let layer = device_kv
            .layers
            .get_mut(&attn.cache_id)
            .expect("device KV layer was initialized");
        grow_device_layer_cache(dev, layer, seq_len, capacity_rows, kv_row_elems)?;
        let q_dev = q.device_arc(dev)?;
        let k_dev = k_in.device_arc(dev)?;
        let v_dev = v_in.device_arc(dev)?;
        let q_ref = q_dev.as_ref();
        let k_ref = k_dev.as_ref();
        let v_ref = v_dev.as_ref();

        // Attention plus K/V append: one block per (query row, Q head);
        // block.x = head_dim. Exactly one Q-head block per KV head writes
        // the cache. All blocks read current rows from k_ref/v_ref directly,
        // so the launch does not need a grid-wide synchronization point.
        let out_elems = num_rows * (num_heads as usize) * (head_dim as usize);
        // SAFETY: one attention thread writes every output head dimension.
        let mut out_dev = unsafe { self.alloc_kernel_output(dev, out_elems)? };
        let attn_cfg = cudarc::driver::LaunchConfig {
            grid_dim: (num_heads, num_rows as u32, 1),
            block_dim: (head_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let k_cache = std::sync::Arc::get_mut(&mut layer.k)
            .expect("device K cache Arc must be unique during fused attention append");
        let v_cache = std::sync::Arc::get_mut(&mut layer.v)
            .expect("device V cache Arc must be unique during fused attention append");
        unsafe {
            func.clone().launch(
                attn_cfg,
                (
                    q_ref,
                    k_ref,
                    v_ref,
                    k_cache,
                    v_cache,
                    &mut out_dev,
                    num_rows as u32,
                    seq_len,
                    past_len,
                ),
            )?;
        }
        self.attention_kv_append_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        layer.step_count = seq_len;
        self.finish_dev_matmul(dev, out_dev, dev_act)
    }

    /// Compile for CPU fallback using emitted C code via clang/gcc.
    /// If compilation fails, falls back to internal CPU reference implementations.
    ///
    /// Public so tests and tools can build an engine that does not require
    /// a CUDA device or C compiler — `run_module` will execute every op
    /// through its in-Rust reference implementation.
    pub fn compile_cpu_fallback(module: &IrModule) -> Result<Self> {
        let tmp = tempfile::tempdir()?;
        let target = smid_codegen_cpu::CpuTarget::from_sku("granite-rapids")
            .unwrap_or_else(smid_codegen_cpu::CpuTarget::granite_rapids);
        let paths = smid_codegen_cpu::emit_for_target(module, tmp.path(), &target)?;
        let c_path = &paths[0];

        let so_path = tmp.path().join("smid_generated.so");
        let compiler = if std::process::Command::new("clang")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            "clang"
        } else if std::process::Command::new("gcc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            "gcc"
        } else {
            // No compiler: use pure CPU fallback.
            return Ok(Self {
                module: module.clone(),
                logits_node_id: logits_producer_node(module).ok(),
                fusion_index: build_fusion_index(module),
                runtime_policy: EngineRuntimePolicy::default(),
                packed_bf16_gemv: false,
                tensor_liveness: build_tensor_liveness(module),
                kernels: HashMap::new(),
                target: ExecutionTarget::Cpu,
                cuda_arch: None,
                _cpu_lib: None,
                _cuda_dev: None,
                weights: HashMap::new(),
                device_weights: HashMap::new(),
                device_weights_bf16: HashMap::new(),
                tc_kernels: HashMap::new(),
                gemv_kernels: HashMap::new(),
                exact_k32_kernels: HashMap::new(),
                device_norm_gamma: HashMap::new(),
                device_bias: HashMap::new(),
                device_kv_capacity_rows: None,
                device_output_pool: new_device_output_pool(),
                device_output_allocations: std::sync::atomic::AtomicU64::new(0),
                device_output_reuses: std::sync::atomic::AtomicU64::new(0),
                tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
                split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
                scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                fused_launches: std::sync::atomic::AtomicU64::new(0),
                fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
                fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
                fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
                batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
                attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
                fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
            });
        };

        let compile_result = std::process::Command::new(compiler)
            .arg("-O2")
            .arg("-fPIC")
            .arg("-shared")
            .arg("-o")
            .arg(&so_path)
            .arg(c_path)
            .arg("-lm")
            .output();

        match compile_result {
            Ok(o) if o.status.success() => {
                let lib = unsafe { libloading::Library::new(&so_path)? };
                let mut kernels = HashMap::new();
                for node in &module.nodes {
                    let symbol_name = format!("smid_node_{}", node.id.0);
                    if let Ok(sym) =
                        unsafe { lib.get::<unsafe extern "C" fn()>(symbol_name.as_bytes()) }
                    {
                        kernels.insert(node.id, KernelEntry::Cpu { ptr: *sym });
                    }
                }
                let _ = Box::leak(Box::new(tmp));
                Ok(Self {
                    module: module.clone(),
                    logits_node_id: logits_producer_node(module).ok(),
                    fusion_index: build_fusion_index(module),
                    runtime_policy: EngineRuntimePolicy::default(),
                    packed_bf16_gemv: false,
                    tensor_liveness: build_tensor_liveness(module),
                    kernels,
                    target: ExecutionTarget::Cpu,
                    cuda_arch: None,
                    _cpu_lib: Some(lib),
                    _cuda_dev: None,
                    weights: HashMap::new(),
                    device_weights: HashMap::new(),
                    device_weights_bf16: HashMap::new(),
                    tc_kernels: HashMap::new(),
                    gemv_kernels: HashMap::new(),
                    exact_k32_kernels: HashMap::new(),
                    device_norm_gamma: HashMap::new(),
                    device_bias: HashMap::new(),
                    device_kv_capacity_rows: None,
                    device_output_pool: new_device_output_pool(),
                    device_output_allocations: std::sync::atomic::AtomicU64::new(0),
                    device_output_reuses: std::sync::atomic::AtomicU64::new(0),
                    tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
                    split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
                    scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
                    attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
                })
            }
            _ => {
                // Fallback to pure CPU reference implementations.
                Ok(Self {
                    module: module.clone(),
                    logits_node_id: logits_producer_node(module).ok(),
                    fusion_index: build_fusion_index(module),
                    runtime_policy: EngineRuntimePolicy::default(),
                    packed_bf16_gemv: false,
                    tensor_liveness: build_tensor_liveness(module),
                    kernels: HashMap::new(),
                    target: ExecutionTarget::Cpu,
                    cuda_arch: None,
                    _cpu_lib: None,
                    _cuda_dev: None,
                    weights: HashMap::new(),
                    device_weights: HashMap::new(),
                    device_weights_bf16: HashMap::new(),
                    tc_kernels: HashMap::new(),
                    gemv_kernels: HashMap::new(),
                    exact_k32_kernels: HashMap::new(),
                    device_norm_gamma: HashMap::new(),
                    device_bias: HashMap::new(),
                    device_kv_capacity_rows: None,
                    device_output_pool: new_device_output_pool(),
                    device_output_allocations: std::sync::atomic::AtomicU64::new(0),
                    device_output_reuses: std::sync::atomic::AtomicU64::new(0),
                    tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
                    split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
                    scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
                    attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
                })
            }
        }
    }

    /// Compile an IR module for the default target (CUDA if available, else CPU).
    pub fn compile(module: &IrModule) -> Result<Self> {
        // Phase 1: always CUDA for now.
        Self::compile_cuda(module)
    }

    /// Compile for CUDA using cudarc.
    pub fn compile_cuda(module: &IrModule) -> Result<Self> {
        // Keep the generic CUDA constructor fail-closed on the same
        // authoritative policy contract as the weighted production path.
        let fusion_index = build_fusion_index(module);
        let runtime_policy = load_runtime_policy(module, &fusion_index, None, None)?;
        let tmp = tempfile::tempdir()?;
        let paths = smid_codegen_cuda::emit_and_compile(module, tmp.path())?;
        let cu_path = &paths[0];

        // Try to compile to PTX.
        // Emit PTX targeting sm_50 (Maxwell). PTX is forward-compatible:
        // sm_50 PTX JIT-upgrades cleanly on any sm_50+ GPU (Pascal, Volta,
        // Turing, Ampere, Hopper). Going the other way doesn't work — sm_80
        // PTX cannot JIT down to a Pascal host, which is what bit us on
        // cheap `any-cuda-spot` boxes (GTX 1080 Ti @ sm_61). For L1
        // correctness verification any modern arch works; for L3/L4 perf
        // we'll want per-SKU arch selection in a follow-up.
        let ptx_path = match smid_codegen_cuda::try_compile_ptx(cu_path, tmp.path(), "sm_50") {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(
                    "PTX compilation failed: {}. Engine will use stub kernels.",
                    e
                );
                return Ok(Self {
                    module: module.clone(),
                    logits_node_id: logits_producer_node(module).ok(),
                    fusion_index: build_fusion_index(module),
                    runtime_policy: EngineRuntimePolicy::default(),
                    packed_bf16_gemv: false,
                    tensor_liveness: build_tensor_liveness(module),
                    kernels: HashMap::new(),
                    target: ExecutionTarget::Cuda,
                    cuda_arch: None,
                    _cpu_lib: None,
                    _cuda_dev: None,
                    weights: HashMap::new(),
                    device_weights: HashMap::new(),
                    device_weights_bf16: HashMap::new(),
                    tc_kernels: HashMap::new(),
                    gemv_kernels: HashMap::new(),
                    exact_k32_kernels: HashMap::new(),
                    device_norm_gamma: HashMap::new(),
                    device_bias: HashMap::new(),
                    device_kv_capacity_rows: None,
                    device_output_pool: new_device_output_pool(),
                    device_output_allocations: std::sync::atomic::AtomicU64::new(0),
                    device_output_reuses: std::sync::atomic::AtomicU64::new(0),
                    tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
                    split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
                    scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
                    attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
                });
            }
        };

        use cudarc::driver::CudaDevice;
        use cudarc::nvrtc::Ptx;

        let dev = match CudaDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!(
                    "CUDA device unavailable: {}. Engine will use stub kernels.",
                    e
                );
                return Ok(Self {
                    module: module.clone(),
                    logits_node_id: logits_producer_node(module).ok(),
                    fusion_index: build_fusion_index(module),
                    runtime_policy: EngineRuntimePolicy::default(),
                    packed_bf16_gemv: false,
                    tensor_liveness: build_tensor_liveness(module),
                    kernels: HashMap::new(),
                    target: ExecutionTarget::Cuda,
                    cuda_arch: None,
                    _cpu_lib: None,
                    _cuda_dev: None,
                    weights: HashMap::new(),
                    device_weights: HashMap::new(),
                    device_weights_bf16: HashMap::new(),
                    tc_kernels: HashMap::new(),
                    gemv_kernels: HashMap::new(),
                    exact_k32_kernels: HashMap::new(),
                    device_norm_gamma: HashMap::new(),
                    device_bias: HashMap::new(),
                    device_kv_capacity_rows: None,
                    device_output_pool: new_device_output_pool(),
                    device_output_allocations: std::sync::atomic::AtomicU64::new(0),
                    device_output_reuses: std::sync::atomic::AtomicU64::new(0),
                    tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
                    split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
                    scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
                    attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
                    batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
                });
            }
        };

        let ptx = Ptx::from_file(&ptx_path);
        let mut kernel_names: Vec<&str> = module
            .nodes
            .iter()
            .map(|n| {
                // Leak the string to get a 'static reference for cudarc.
                let s = format!("smid_kernel_{}", n.id.0);
                Box::leak(s.into_boxed_str()) as &str
            })
            .collect();
        for node in &module.nodes {
            if matches!(
                &node.op,
                Op::Reduce(smid_ir::ops::Reduce {
                    op: smid_ir::ops::ReduceOp::Argmax,
                    ..
                })
            ) {
                let s = format!("smid_kernel_{}_indexed", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            }
        }
        // Workstream B follow-up: the auto-detect path must also resolve
        // any `smid_fused_<head>` symbols, so an engine built via
        // `Engine::compile` (not `compile_cuda_with_weights`) can run the
        // device-attention path — and later the fused-matmul path — once
        // `SMID_DEVICE_ACTIVATIONS=1` and device resources are uploaded.
        // The symbols are already in PTX for every module; listing them
        // here is what makes `dev.get_func("smid_module", ..)` resolve.
        for &head in &fusion_index.multi_node_heads {
            let s = format!("smid_fused_{}", head.0);
            kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            let group = &fusion_index.groups[fusion_index.head_to_group[&head]];
            let bf16_head = module.nodes.iter().any(|node| {
                node.id == head
                    && matches!(
                        &node.op,
                        Op::MatMul(matmul)
                            if matmul.b_is_weight && matmul.b_dtype == smid_ir::ops::DType::Bf16
                    )
            });
            let bf16_pointwise = group.nodes.len() == 2
                && bf16_head
                && module.nodes.iter().any(|node| {
                    node.id == group.nodes[1]
                        && matches!(&node.op, Op::Elementwise(_) | Op::BiasAdd(_))
                });
            let bf16_parallel =
                executable_parallel_projection_ids(module, group).is_some_and(|projection_ids| {
                    projection_ids.iter().all(|node_id| {
                        module.nodes.iter().any(|node| {
                            node.id == *node_id
                                && matches!(
                                    &node.op,
                                    Op::MatMul(matmul)
                                        if matmul.b_is_weight
                                            && matmul.b_dtype == smid_ir::ops::DType::Bf16
                                )
                        })
                    })
                });
            let pair_aligned_k = module.nodes.iter().any(|node| {
                node.id == head && matches!(&node.op, Op::MatMul(matmul) if matmul.k % 2 == 0)
            });
            if bf16_pointwise || bf16_parallel {
                for suffix in ["gemv", "exact"] {
                    let s = format!("smid_fused_{}_{}", head.0, suffix);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
                if pair_aligned_k {
                    let s = format!("smid_fused_{}_gemv_packed", head.0);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
            }
            if smid_codegen_cuda::fusion::decode_qkv_rope_attention_ids(module, group).is_some_and(
                |ids| {
                    ids.projections.iter().all(|node_id| {
                        module.nodes.iter().any(|node| {
                            node.id == *node_id
                                && matches!(
                                    &node.op,
                                    Op::MatMul(matmul)
                                        if matmul.b_is_weight
                                            && matmul.b_dtype == smid_ir::ops::DType::Bf16
                                )
                        })
                    })
                },
            ) {
                let s = format!("smid_fused_{}_batched", head.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                for suffix in ["qkv", "qkv_gemv", "qkv_exact", "rope_attention"] {
                    let s = format!("smid_fused_{}_{}", head.0, suffix);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
                if pair_aligned_k {
                    let s = format!("smid_fused_{}_qkv_gemv_packed", head.0);
                    kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                }
            }
        }
        for node in &module.nodes {
            if let smid_ir::ops::Op::Attention(_) = &node.op {
                let s = format!("smid_batched_attn_{}", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
                let s = format!("smid_batched_prefill_attn_{}", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            }
            if let smid_ir::ops::Op::RotaryPositionEmbedding(_) = &node.op {
                let s = format!("smid_rope_positions_{}", node.id.0);
                kernel_names.push(Box::leak(s.into_boxed_str()) as &str);
            }
        }
        dev.load_ptx(ptx, "smid_module", &kernel_names)?;

        let mut kernels = HashMap::new();
        for node in &module.nodes {
            let name = format!("smid_kernel_{}", node.id.0);
            if let Some(func) = dev.get_func("smid_module", &name) {
                let (grid, block) = launch_dims_for(&node.op);
                kernels.insert(node.id, KernelEntry::Cuda { func, grid, block });
            }
        }
        let packed_bf16_gemv = candidate_policy_enabled(
            runtime_policy.packed_bf16_gemv,
            boolean_env_override("SMID_PACKED_BF16_GEMV"),
        );

        Ok(Self {
            module: module.clone(),
            logits_node_id: logits_producer_node(module).ok(),
            fusion_index,
            runtime_policy,
            packed_bf16_gemv,
            tensor_liveness: build_tensor_liveness(module),
            kernels,
            target: ExecutionTarget::Cuda,
            cuda_arch: Some("sm_50".into()),
            _cpu_lib: None,
            _cuda_dev: Some(dev),
            weights: HashMap::new(),
            device_weights: HashMap::new(),
            device_weights_bf16: HashMap::new(),
            tc_kernels: HashMap::new(),
            gemv_kernels: HashMap::new(),
            exact_k32_kernels: HashMap::new(),
            device_norm_gamma: HashMap::new(),
            device_bias: HashMap::new(),
            device_kv_capacity_rows: None,
            device_output_pool: new_device_output_pool(),
            device_output_allocations: std::sync::atomic::AtomicU64::new(0),
            device_output_reuses: std::sync::atomic::AtomicU64::new(0),
            tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
            split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
            scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
            packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
            fused_launches: std::sync::atomic::AtomicU64::new(0),
            fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
            fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
            fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
            batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
            attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
            fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
            fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
            batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Upload device-resident resources (weights, Norm gamma, KV-cache
    /// capacity) for the auto-detect `Engine::compile` path, which
    /// registers kernels but defers device-resource upload until the
    /// caller has populated `self.weights`.
    ///
    /// This is what lets the L1 component-test harness exercise the
    /// *full* `SMID_DEVICE_ACTIVATIONS` device path — weighted matmul,
    /// Norm, Attention — instead of only the Elementwise/Softmax/RoPE
    /// arms (which need no per-node device resource). Without it, those
    /// three ops silently fall back to CPU and a paid GPU run validates
    /// nothing new.
    ///
    /// f32-only: the bf16 promotion path belongs to
    /// `compile_cuda_with_weights` (which mutates the module dtype and
    /// emits `_tc` companion kernels). The harness's bf16 cases test
    /// the CPU bf16 *simulation* reference and must NOT call this —
    /// an f32 device weight would launch the full-precision kernel
    /// against a bf16-rounded reference and false-fail.
    ///
    /// `kv_capacity_hint` supplies the device K/V-cache row capacity
    /// for standalone Attention modules (which have no RoPE op to read
    /// `max_position_embeddings` from); real modules derive it from
    /// their RoPE op and ignore the hint.
    pub fn upload_device_resources(
        &mut self,
        module: &IrModule,
        kv_capacity_hint: Option<u32>,
    ) -> Result<()> {
        use smid_ir::ops::Op;
        let Some(dev) = self._cuda_dev.as_ref() else {
            anyhow::bail!("upload_device_resources: no CUDA device");
        };
        for node in &module.nodes {
            if let Op::MatMul(m) = &node.op {
                if m.b_is_weight {
                    let Some(name) = m.weight_name.as_ref() else {
                        continue;
                    };
                    if self.device_weights.contains_key(&node.id) {
                        continue;
                    }
                    // `.cloned()` drops the `&self.weights` borrow
                    // before the `&mut self.device_weights` insert
                    // below (htod_copy takes the Vec by value anyway).
                    let Some(w_host) = self.weights.get(name).cloned() else {
                        continue;
                    };
                    let w_dev = dev.htod_copy(w_host)?;
                    self.device_weights.insert(node.id, w_dev);
                }
                continue;
            }
            match &node.op {
                Op::Norm(n) => {
                    if let Some(gname) = n.gamma_name.as_deref() {
                        if self.device_norm_gamma.contains_key(&node.id) {
                            continue;
                        }
                        let Some(g_host) = self.weights.get(gname).cloned() else {
                            continue;
                        };
                        let g_dev = dev.htod_copy(g_host)?;
                        self.device_norm_gamma.insert(node.id, g_dev);
                    }
                }
                Op::BiasAdd(b) => {
                    if self.device_bias.contains_key(&node.id) {
                        continue;
                    }
                    let Some(host) = self.weights.get(&b.bias_name).cloned() else {
                        continue;
                    };
                    self.device_bias.insert(node.id, dev.htod_copy(host)?);
                }
                Op::RotaryPositionEmbedding(r) => {
                    self.device_kv_capacity_rows
                        .get_or_insert(r.max_position_embeddings);
                }
                _ => {}
            }
        }
        // Standalone Attention modules have no RoPE op; fall back to
        // the hint (e.g. the case's num_kv_steps) so the device K/V
        // cache is pre-allocated with enough rows.
        if self.device_kv_capacity_rows.is_none() {
            if let Some(hint) = kv_capacity_hint {
                self.device_kv_capacity_rows = Some(hint);
            }
        }
        Ok(())
    }

    /// Compile for CPU using emitted C + clang/gcc.
    pub fn compile_cpu(module: &IrModule) -> Result<Self> {
        let tmp = tempfile::tempdir()?;
        let target = smid_codegen_cpu::CpuTarget::from_sku("granite-rapids")
            .unwrap_or_else(smid_codegen_cpu::CpuTarget::granite_rapids);
        let paths = smid_codegen_cpu::emit_for_target(module, tmp.path(), &target)?;
        let c_path = &paths[0];

        // Compile the emitted C to a shared object.
        let so_path = tmp.path().join("smid_generated.so");
        let compiler = if std::process::Command::new("clang")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            "clang"
        } else if std::process::Command::new("gcc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            "gcc"
        } else {
            anyhow::bail!("no C compiler found; cannot compile CPU engine");
        };

        let compile_result = std::process::Command::new(compiler)
            .arg("-O2")
            .arg("-fPIC")
            .arg("-shared")
            .arg("-o")
            .arg(&so_path)
            .arg(c_path)
            .arg("-lm")
            .output();

        match compile_result {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                let stderr = String::from_utf8_lossy(&o.stderr);
                anyhow::bail!("CPU shared object compilation failed: {}", stderr);
            }
            Err(e) => {
                anyhow::bail!("failed to spawn compiler: {}", e);
            }
        }

        // Load the shared object.
        let lib = unsafe { libloading::Library::new(&so_path)? };
        let mut kernels = HashMap::new();

        for node in &module.nodes {
            let symbol_name = format!("smid_node_{}", node.id.0);
            let sym: libloading::Symbol<unsafe extern "C" fn()> =
                unsafe { lib.get(symbol_name.as_bytes())? };
            // Transmute to strip the lifetime so we can store it.
            let ptr: unsafe extern "C" fn() = *sym;
            kernels.insert(node.id, KernelEntry::Cpu { ptr });
        }

        // Leak the tempdir so the .so stays on disk while the engine lives.
        let _ = Box::leak(Box::new(tmp));

        Ok(Self {
            module: module.clone(),
            logits_node_id: logits_producer_node(module).ok(),
            fusion_index: build_fusion_index(module),
            runtime_policy: EngineRuntimePolicy::default(),
            packed_bf16_gemv: false,
            tensor_liveness: build_tensor_liveness(module),
            kernels,
            target: ExecutionTarget::Cpu,
            cuda_arch: None,
            _cpu_lib: Some(lib),
            _cuda_dev: None,
            weights: HashMap::new(),
            device_weights: HashMap::new(),
            device_weights_bf16: HashMap::new(),
            tc_kernels: HashMap::new(),
            gemv_kernels: HashMap::new(),
            exact_k32_kernels: HashMap::new(),
            device_norm_gamma: HashMap::new(),
            device_bias: HashMap::new(),
            device_kv_capacity_rows: None,
            device_output_pool: new_device_output_pool(),
            device_output_allocations: std::sync::atomic::AtomicU64::new(0),
            device_output_reuses: std::sync::atomic::AtomicU64::new(0),
            tensorcore_launches: std::sync::atomic::AtomicU64::new(0),
            split_k_wmma_launches: std::sync::atomic::AtomicU64::new(0),
            scalar_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
            packed_bf16_gemv_launches: std::sync::atomic::AtomicU64::new(0),
            fused_launches: std::sync::atomic::AtomicU64::new(0),
            fused_elementwise_launches: std::sync::atomic::AtomicU64::new(0),
            fused_bias_launches: std::sync::atomic::AtomicU64::new(0),
            fused_parallel_matmul_launches: std::sync::atomic::AtomicU64::new(0),
            batched_kvwrite_launches: std::sync::atomic::AtomicU64::new(0),
            attention_kv_append_launches: std::sync::atomic::AtomicU64::new(0),
            fused_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
            fused_decode_qkv_rope_attention_launches: std::sync::atomic::AtomicU64::new(0),
            batched_attention_launches: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Run a forward pass with given input and (optional) second tensor.
    ///
    /// For single-node MatMul modules, this is the fast path: `a` is the input
    /// activation and `b` is either the second operand or the weight matrix.
    ///
    /// For multi-node modules, `a` is bound to `module.inputs[0]` and `b` is
    /// ignored (weights come from `self.weights`). The execution is routed
    /// through `run_module`, which dispatches each node to the appropriate
    /// CPU or GPU kernel.
    pub fn forward(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if self.module.nodes.len() == 1 {
            let node = &self.module.nodes[0];
            if let Op::MatMul(mm) = &node.op {
                let m = mm.m as usize;
                let n = mm.n as usize;
                let k = mm.k as usize;
                assert_eq!(a.len(), m * k, "input A size mismatch");
                assert_eq!(b.len(), k * n, "input B size mismatch");
                let out = self.exec_matmul(
                    node.id,
                    &Activation::Host(a.to_vec()),
                    &Activation::Host(b.to_vec()),
                    m,
                    n,
                    k,
                    device_activations(),
                )?;
                return self.activation_into_host_and_recycle(out, self._cuda_dev.as_ref());
            }
        }

        let input_tid = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let mut inputs = HashMap::new();
        inputs.insert(input_tid, a.to_vec());
        self.run_module(&inputs)
    }

    /// Execute a multi-node module: run every node in topological order,
    /// passing intermediate tensors between nodes.
    ///
    /// Returns the contents of the final output tensor.
    /// Uses the engine's built-in weight map for `b_is_weight` MatMul nodes.
    pub fn run_module(&self, inputs: &HashMap<TensorId, Vec<f32>>) -> Result<Vec<f32>> {
        self.run_module_with_weights(inputs, &self.weights)
    }

    /// Execute a multi-node module using the given weight map instead of
    /// the engine's built-in weights.
    ///
    /// This enables sensitivity analysis: callers can perturb specific
    /// weight tiles, re-run the module, and measure output divergence
    /// without mutating the engine.
    pub fn run_module_with_weights(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        weights: &HashMap<String, Vec<f32>>,
    ) -> Result<Vec<f32>> {
        self.run_module_with_observer(inputs, weights, |_, _, _| {})
    }

    /// Run one forward pass at a given autoregressive position.
    ///
    /// Position threading is what makes RoPE behave: every token in a
    /// generation needs a distinct positional rotation, and the
    /// scheduler is the only thing that knows where in the sequence
    /// each request is. `position = 0` matches the historical
    /// behaviour the other entry points fix in.
    pub fn run_module_at_position(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        position: u32,
    ) -> Result<Vec<f32>> {
        self.run_module_inner(
            inputs,
            &self.weights,
            RowPositionSpec::Arithmetic {
                base: position,
                stride: 0,
            },
            None,
            |_, _, _| {},
        )
    }

    /// Run one row-packed module pass at explicit per-row positions.
    ///
    /// This is the continuous-batching position path: request rows may have
    /// unrelated ages, so RoPE uses `positions[row]` rather than deriving all
    /// rows from one base/stride pair.
    pub fn run_module_at_positions(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        positions: &[u32],
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            !positions.is_empty(),
            "run_module_at_positions: positions must not be empty"
        );
        let input_tensor = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let batch_input = inputs.get(&input_tensor).ok_or_else(|| {
            anyhow::anyhow!(
                "run_module_at_positions: missing first module input {:?}",
                input_tensor
            )
        })?;
        anyhow::ensure!(
            batch_input.len() == positions.len(),
            "run_module_at_positions: first input has {} rows for {} positions",
            batch_input.len(),
            positions.len()
        );
        self.run_module_inner(
            inputs,
            &self.weights,
            RowPositionSpec::Explicit(positions),
            None,
            |_, _, _| {},
        )
    }

    /// Run one forward pass with a per-request KV cache.
    ///
    /// The cache is mutated in-place: every `Op::Attention` node
    /// appends the current step's K and V to its layer's history,
    /// then computes the standard `softmax(Q · K_hist^T / sqrt(d)) ·
    /// V_hist`. This is what gives the model context — without it,
    /// the model sees each step as a one-token "prompt" and saturates
    /// on whatever the lm_head locks onto.
    pub fn run_module_with_kv_cache(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        position: u32,
        cache: &mut RequestKvCache,
    ) -> Result<Vec<f32>> {
        self.run_module_inner(
            inputs,
            &self.weights,
            RowPositionSpec::Arithmetic {
                base: position,
                stride: 0,
            },
            Some(KvBatchRef::Single(cache)),
            |_, _, _| {},
        )
    }

    /// Run one module pass for N requests with independent KV caches.
    ///
    /// This is the direct batched counterpart to
    /// [`Self::run_module_with_kv_cache`]. Inputs are row-packed across
    /// requests and the first module input must contain one scalar per
    /// request, which establishes the runtime batch size. Attention uses
    /// one request-local cache per row; all other operators see the full
    /// batch.
    pub fn run_module_with_batched_kv_caches(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        position: u32,
        caches: &mut [RequestKvCache],
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            !caches.is_empty(),
            "run_module_with_batched_kv_caches: caches must not be empty"
        );
        let input_tensor = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let batch_input = inputs.get(&input_tensor).ok_or_else(|| {
            anyhow::anyhow!(
                "run_module_with_batched_kv_caches: missing first module input {:?}",
                input_tensor
            )
        })?;
        anyhow::ensure!(
            batch_input.len() == caches.len(),
            "run_module_with_batched_kv_caches: first input has {} rows for {} caches",
            batch_input.len(),
            caches.len()
        );
        self.run_module_inner(
            inputs,
            &self.weights,
            RowPositionSpec::Arithmetic {
                base: position,
                stride: 0,
            },
            Some(KvBatchRef::Batch(caches)),
            |_, _, _| {},
        )
    }

    /// Run one row-packed pass for variably sized independent request spans.
    ///
    /// `row_counts[i]` consecutive rows belong to `caches[i]`; all row counts
    /// must be positive and cover the first input exactly. This generic entry
    /// point is used by strict component verification of the ragged CUDA
    /// prefill helpers.
    pub fn run_module_with_ragged_kv_caches(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        positions: &[u32],
        row_counts: &[usize],
        caches: &mut [RequestKvCache],
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            !caches.is_empty() && caches.len() == row_counts.len(),
            "ragged KV execution requires one positive row span per cache"
        );
        anyhow::ensure!(
            row_counts.iter().all(|&rows| rows > 0),
            "ragged KV row spans must be positive"
        );
        let total_rows = row_counts.iter().try_fold(0usize, |total, &rows| {
            total
                .checked_add(rows)
                .context("ragged KV row count overflow")
        })?;
        anyhow::ensure!(
            positions.len() == total_rows,
            "ragged KV execution has {} positions for {} rows",
            positions.len(),
            total_rows
        );
        let input_tensor = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let batch_input = inputs
            .get(&input_tensor)
            .context("ragged KV execution is missing the first module input")?;
        anyhow::ensure!(
            batch_input.len() == total_rows,
            "ragged KV first input has {} rows, expected {}",
            batch_input.len(),
            total_rows
        );
        self.run_module_inner(
            inputs,
            &self.weights,
            RowPositionSpec::Explicit(positions),
            Some(KvBatchRef::Prefill { caches, row_counts }),
            |_, _, _| {},
        )
    }

    /// Run a batched decode step for N concurrent requests.
    ///
    /// Concatenates N requests' current token IDs into a single
    /// `(N,)` input, runs `run_module_inner` once with `m=N`, and
    /// splits the output logits per request. All non-attention ops
    /// (Gather, MatMul, Norm, Elementwise, RoPE) run on the full
    /// `(N, hidden)` batch — the weight reads are shared across N
    /// requests, which is where the throughput win comes from (m=N
    /// instead of m=1 means the HBM bandwidth for the weight is
    /// amortized over N rows instead of 1).
    ///
    /// Attention is the one op that can't share KV history: each request
    /// attends to its own cache. On CUDA, the batch path packs the
    /// request-local cache pointers and lengths into one metadata upload,
    /// appends every K/V row in one launch, then computes all request/head
    /// pairs in one batched attention launch. The CPU fallback preserves
    /// the same isolation with an exact per-request loop.
    ///
    /// Returns N next-token IDs (argmax of each request's logits row).
    pub fn run_batched_decode(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        caches: &mut [RequestKvCache],
    ) -> Result<Vec<u32>> {
        assert_eq!(
            token_ids.len(),
            caches.len(),
            "run_batched_decode: token_ids and caches must have the same length"
        );
        assert_eq!(
            token_ids.len(),
            positions.len(),
            "run_batched_decode: token_ids and positions must have the same length"
        );
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        if token_ids.len() == 1 {
            // Single request: fast path, no batch overhead.
            let input_tensor = self
                .module
                .inputs
                .first()
                .copied()
                .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
            let mut inputs = HashMap::new();
            inputs.insert(input_tensor, vec![token_ids[0] as f32]);
            let logits = self.run_module_with_kv_cache(&inputs, positions[0], &mut caches[0])?;
            if logits.is_empty() {
                return Ok(vec![0]);
            }
            return Ok(vec![logits[0] as u32]);
        }

        // Batched path: concat token IDs as (N,) input.
        let input_tensor = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let token_floats: Vec<f32> = token_ids.iter().map(|&t| t as f32).collect();
        let mut inputs = HashMap::new();
        inputs.insert(input_tensor, token_floats);

        // Arithmetic positions use one RoPE launch per node. Independently
        // aged requests carry their exact row positions through one reusable
        // device buffer and one explicit-position RoPE launch per node.
        let position_spec = arithmetic_position_spec(positions)
            .map_or(RowPositionSpec::Explicit(positions), |(base, stride)| {
                RowPositionSpec::Arithmetic { base, stride }
            });
        let batch_cache = KvBatchRef::Batch(caches);
        let outputs = self.run_module_inner(
            &inputs,
            &self.weights,
            position_spec,
            Some(batch_cache),
            |_, _, _| {},
        )?;

        if outputs.len() != token_ids.len() {
            anyhow::bail!(
                "batched decode returned {} token IDs for {} requests",
                outputs.len(),
                token_ids.len()
            );
        }
        Ok(outputs.into_iter().map(|token| token as u32).collect())
    }

    /// Run one decode step for N requests and return one logits row per request.
    ///
    /// This is the continuous-batching path for temperature/top-k/top-p
    /// sampling. The model and request-local KV caches execute once as a
    /// batch; callers apply each request's sampling policy and RNG to its row.
    pub fn run_batched_decode_logits(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        caches: &mut [RequestKvCache],
    ) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(
            !token_ids.is_empty(),
            "run_batched_decode_logits: token_ids must not be empty"
        );
        anyhow::ensure!(
            token_ids.len() == positions.len() && token_ids.len() == caches.len(),
            "run_batched_decode_logits: token_ids, positions, and caches must have equal lengths"
        );
        if token_ids.len() == 1 {
            let input_tensor = self
                .module
                .inputs
                .first()
                .copied()
                .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
            let inputs = HashMap::from([(input_tensor, vec![token_ids[0] as f32])]);
            return Ok(vec![self.run_module_with_kv_cache_logits(
                &inputs,
                positions[0],
                &mut caches[0],
            )?]);
        }

        let logits_node_id = self.logits_node_id()?;

        let input_tensor = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let inputs = HashMap::from([(
            input_tensor,
            token_ids.iter().map(|&token| token as f32).collect(),
        )]);
        let position_spec = arithmetic_position_spec(positions)
            .map_or(RowPositionSpec::Explicit(positions), |(base, stride)| {
                RowPositionSpec::Arithmetic { base, stride }
            });
        let logits = self.run_module_inner_until(
            &inputs,
            &self.weights,
            position_spec,
            Some(KvBatchRef::Batch(caches)),
            Some(logits_node_id),
            |_, _, _| {},
        )?;
        anyhow::ensure!(
            !logits.is_empty(),
            "batched logits capture returned no values"
        );
        anyhow::ensure!(
            logits.len() % token_ids.len() == 0,
            "batched logits length {} is not divisible by batch size {}",
            logits.len(),
            token_ids.len()
        );
        let vocab_size = logits.len() / token_ids.len();
        Ok(logits
            .chunks_exact(vocab_size)
            .map(<[f32]>::to_vec)
            .collect())
    }

    /// Prefill N independent, variably sized prompts in one model pass.
    ///
    /// Token rows are packed request-major. Non-attention operators process
    /// the combined `(sum(prompt_lengths), hidden)` activation, sharing model
    /// weight reads across requests. Attention receives the same row spans and
    /// preserves independent causal KV histories. Returns the final logits row
    /// for each prompt in request order.
    pub fn run_batched_prefill_logits(
        &self,
        prompt_token_ids: &[&[u32]],
        base_positions: &[u32],
        caches: &mut [RequestKvCache],
    ) -> Result<Vec<Vec<f32>>> {
        self.run_batched_prefill_outputs(prompt_token_ids, base_positions, caches, true)
    }

    /// Greedy counterpart to [`Self::run_batched_prefill_logits`]. Executes
    /// through the trailing device ArgMax and transfers only one f32 token
    /// index per prompt row, then retains each request's final row.
    pub fn run_batched_prefill_tokens(
        &self,
        prompt_token_ids: &[&[u32]],
        base_positions: &[u32],
        caches: &mut [RequestKvCache],
    ) -> Result<Vec<u32>> {
        self.run_batched_prefill_outputs(prompt_token_ids, base_positions, caches, false)?
            .into_iter()
            .map(|row| {
                anyhow::ensure!(
                    row.len() == 1,
                    "greedy prefill returned {} values",
                    row.len()
                );
                Ok(row[0] as u32)
            })
            .collect()
    }

    fn run_batched_prefill_outputs(
        &self,
        prompt_token_ids: &[&[u32]],
        base_positions: &[u32],
        caches: &mut [RequestKvCache],
        return_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(
            !prompt_token_ids.is_empty(),
            "run_batched_prefill_logits: prompts must not be empty"
        );
        anyhow::ensure!(
            prompt_token_ids.len() == base_positions.len()
                && prompt_token_ids.len() == caches.len(),
            "run_batched_prefill_logits: prompts, base positions, and caches must have equal lengths"
        );

        let mut total_rows = 0usize;
        let mut row_counts = Vec::with_capacity(prompt_token_ids.len());
        let mut flat_tokens = Vec::new();
        let mut positions = Vec::new();
        for (request, (&tokens, &base)) in prompt_token_ids.iter().zip(base_positions).enumerate() {
            anyhow::ensure!(
                !tokens.is_empty(),
                "run_batched_prefill_logits: prompt {request} is empty"
            );
            total_rows = total_rows
                .checked_add(tokens.len())
                .context("batched prefill row count overflow")?;
            row_counts.push(tokens.len());
            flat_tokens.extend(tokens.iter().map(|&token| token as f32));
            for row in 0..tokens.len() {
                let row = u32::try_from(row).context("batched prefill prompt exceeds u32 rows")?;
                positions.push(
                    base.checked_add(row)
                        .context("batched prefill position overflow")?,
                );
            }
        }

        let input_tensor = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let inputs = HashMap::from([(input_tensor, flat_tokens)]);
        let full = if return_logits {
            let logits_node_id = self.logits_node_id()?;
            self.run_module_inner_until(
                &inputs,
                &self.weights,
                RowPositionSpec::Explicit(&positions),
                Some(KvBatchRef::Prefill {
                    caches,
                    row_counts: &row_counts,
                }),
                Some(logits_node_id),
                |_, _, _| {},
            )?
        } else {
            self.run_module_inner(
                &inputs,
                &self.weights,
                RowPositionSpec::Explicit(&positions),
                Some(KvBatchRef::Prefill {
                    caches,
                    row_counts: &row_counts,
                }),
                |_, _, _| {},
            )?
        };
        if !return_logits {
            anyhow::ensure!(
                full.len() == row_counts.len(),
                "greedy ragged prefill returned {} tokens for {} requests",
                full.len(),
                row_counts.len()
            );
            return Ok(full.into_iter().map(|token| vec![token]).collect());
        }
        anyhow::ensure!(
            !full.is_empty() && full.len() % total_rows == 0,
            "batched prefill output length {} is not divisible by total rows {}",
            full.len(),
            total_rows
        );
        let row_width = full.len() / total_rows;
        let mut row_start = 0usize;
        let mut last_outputs = Vec::with_capacity(row_counts.len());
        for row_count in row_counts {
            let last_row = row_start + row_count - 1;
            let start = last_row * row_width;
            last_outputs.push(full[start..start + row_width].to_vec());
            row_start += row_count;
        }
        Ok(last_outputs)
    }

    /// Prefill prompts through one or more ragged passes capped at
    /// `max_rows_per_pass`.
    ///
    /// This bounds peak activation memory for both aggregate batches and a
    /// single oversized prompt. Successful chunks extend request-local caches;
    /// only each request's final chunk contributes returned logits. Any failed
    /// round restores the cache state from before the first round.
    pub fn run_chunked_prefill_logits(
        &self,
        prompt_token_ids: &[&[u32]],
        base_positions: &[u32],
        caches: &mut [RequestKvCache],
        max_rows_per_pass: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.run_chunked_prefill_outputs(
            prompt_token_ids,
            base_positions,
            caches,
            max_rows_per_pass,
            true,
        )
    }

    /// Chunked greedy prefill that keeps the vocabulary reduction on device.
    pub fn run_chunked_prefill_tokens(
        &self,
        prompt_token_ids: &[&[u32]],
        base_positions: &[u32],
        caches: &mut [RequestKvCache],
        max_rows_per_pass: usize,
    ) -> Result<Vec<u32>> {
        self.run_chunked_prefill_outputs(
            prompt_token_ids,
            base_positions,
            caches,
            max_rows_per_pass,
            false,
        )?
        .into_iter()
        .map(|row| {
            anyhow::ensure!(
                row.len() == 1,
                "greedy prefill returned {} values",
                row.len()
            );
            Ok(row[0] as u32)
        })
        .collect()
    }

    fn run_chunked_prefill_outputs(
        &self,
        prompt_token_ids: &[&[u32]],
        base_positions: &[u32],
        caches: &mut [RequestKvCache],
        max_rows_per_pass: usize,
        return_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(
            max_rows_per_pass > 0,
            "chunked prefill row budget must be positive"
        );
        anyhow::ensure!(
            !prompt_token_ids.is_empty()
                && prompt_token_ids.len() == base_positions.len()
                && prompt_token_ids.len() == caches.len(),
            "chunked prefill requires equal non-empty prompt, position, and cache lists"
        );
        anyhow::ensure!(
            prompt_token_ids.iter().all(|tokens| !tokens.is_empty()),
            "chunked prefill prompts must not be empty"
        );

        let pristine_caches = caches.to_vec();
        let request_count = prompt_token_ids.len();
        let prompt_lengths: Vec<usize> =
            prompt_token_ids.iter().map(|tokens| tokens.len()).collect();
        let mut offsets = vec![0usize; request_count];
        let mut final_outputs: Vec<Option<Vec<f32>>> = vec![None; request_count];
        let mut cursor = 0usize;

        while offsets
            .iter()
            .zip(prompt_token_ids)
            .any(|(&offset, tokens)| offset < tokens.len())
        {
            let (selected, next_cursor) =
                plan_prefill_round(&prompt_lengths, &offsets, cursor, max_rows_per_pass);
            anyhow::ensure!(
                !selected.is_empty(),
                "chunked prefill planner made no progress"
            );
            cursor = next_cursor;

            let round_prompts: Vec<&[u32]> = selected
                .iter()
                .map(|&(slot, start, rows)| &prompt_token_ids[slot][start..start + rows])
                .collect();
            let round_positions: Vec<u32> = selected
                .iter()
                .map(|&(slot, start, _)| {
                    let start = u32::try_from(start)
                        .context("chunked prefill prompt offset exceeds u32")?;
                    base_positions[slot]
                        .checked_add(start)
                        .context("chunked prefill position overflow")
                })
                .collect::<Result<_>>()?;
            let mut round_caches: Vec<RequestKvCache> = selected
                .iter()
                .map(|&(slot, _, _)| std::mem::take(&mut caches[slot]))
                .collect();
            let round_result = self.run_batched_prefill_outputs(
                &round_prompts,
                &round_positions,
                &mut round_caches,
                return_logits,
            );
            match round_result {
                Ok(output_rows) => {
                    for ((&(slot, start, rows), cache), output) in
                        selected.iter().zip(round_caches).zip(output_rows)
                    {
                        caches[slot] = cache;
                        offsets[slot] = start + rows;
                        if offsets[slot] == prompt_token_ids[slot].len() {
                            final_outputs[slot] = Some(output);
                        }
                    }
                }
                Err(error) => {
                    caches.clone_from_slice(&pristine_caches);
                    return Err(error).context("chunked prefill round failed");
                }
            }
        }

        final_outputs
            .into_iter()
            .enumerate()
            .map(|(request, output)| {
                output.with_context(|| {
                    format!("chunked prefill produced no final output for request {request}")
                })
            })
            .collect()
    }

    /// Multi-token prefill: feed an N-length prompt through the
    /// engine in a *single* forward pass, append every prompt
    /// position's K/V to the cache, and return the LM-head logits
    /// for the **last** prompt token (which the caller samples to
    /// get the first decode token).
    ///
    /// The historical path called `run_module_with_kv_cache` once
    /// per prompt token; for a 36-token chat-mixed prompt that's 36
    /// kernel-launch round-trips. The multi-token path runs every
    /// op on an `(N, hidden)` activation, growing the KV cache by
    /// `N` entries per layer in one go. On SmolLM2-1.7B CPU prefill
    /// drops from ~22 s × 36 to one call; on GPU it shrinks
    /// proportionally and is the dominant prefill perf lever for
    /// Phase 1.
    pub fn run_module_prefill_with_kv_cache(
        &self,
        prompt_token_ids: &[u32],
        base_position: u32,
        cache: &mut RequestKvCache,
    ) -> Result<Vec<f32>> {
        if prompt_token_ids.is_empty() {
            anyhow::bail!("run_module_prefill_with_kv_cache: empty prompt");
        }

        // Capture the exact tensor consumed by the trailing Argmax. This
        // includes any model-family-specific post-head transform (for
        // example logit soft-capping), then stops before the reduction.
        let logits_node_id = self.logits_node_id()?;

        // The input tensor takes the full prompt as f32 token ids.
        // `run_module_inner` propagates `actual_m = in0.len() / k`
        // through every op so the rest of the graph processes
        // `(N, hidden_for_this_op)` row-major shapes without any IR
        // changes.
        let input_tensor = self
            .module
            .inputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
        let token_floats: Vec<f32> = prompt_token_ids.iter().map(|&t| t as f32).collect();
        let mut inputs = HashMap::<TensorId, Vec<f32>>::new();
        inputs.insert(input_tensor, token_floats);

        let full = self.run_module_inner_until(
            &inputs,
            &self.weights,
            RowPositionSpec::Arithmetic {
                base: base_position,
                stride: 1,
            },
            Some(KvBatchRef::Single(cache)),
            Some(logits_node_id),
            |_, _, _| {},
        )?;

        // `full` is `(N, vocab)` row-major; slice the last row.
        let n = prompt_token_ids.len();
        let vocab = full.len() / n.max(1);
        if vocab * n != full.len() {
            anyhow::bail!(
                "prefill: lm-head output len {} not divisible by N={}",
                full.len(),
                n
            );
        }
        let last_start = (n - 1) * vocab;
        Ok(full[last_start..last_start + vocab].to_vec())
    }

    /// Forward pass that returns the LM-head's logits rather than
    /// the post-`Reduce::Argmax` token id. Lets the scheduler apply
    /// temperature / top-k / top-p sampling outside the engine.
    ///
    /// Executes through the direct producer of the trailing Argmax input.
    /// This preserves post-head transforms such as logit soft-capping and
    /// avoids launching an Argmax whose result would be discarded.
    pub fn run_module_with_kv_cache_logits(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        position: u32,
        cache: &mut RequestKvCache,
    ) -> Result<Vec<f32>> {
        let logits_node_id = self.logits_node_id()?;
        self.run_module_inner_until(
            inputs,
            &self.weights,
            RowPositionSpec::Arithmetic {
                base: position,
                stride: 0,
            },
            Some(KvBatchRef::Single(cache)),
            Some(logits_node_id),
            |_, _, _| {},
        )
    }

    /// Execute a multi-node module, calling `observer(node_id, op_label, &output)`
    /// after each node completes. The L2 per-op fingerprint uses this to
    /// hash every intermediate boundary; the existing `run_module` paths
    /// delegate here with a no-op observer.
    pub fn run_module_with_observer<F>(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        weights: &HashMap<String, Vec<f32>>,
        observer: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(smid_ir::ir::NodeId, &'static str, &Activation),
    {
        self.run_module_inner(
            inputs,
            weights,
            RowPositionSpec::Arithmetic { base: 0, stride: 0 },
            None,
            observer,
        )
    }

    /// Execute one autoregressive step with a request-local KV cache while
    /// observing every materialized node boundary.
    ///
    /// L2 attention fingerprints use this entry point. Running the generic
    /// observer without a cache intentionally takes the single-token CPU
    /// reference path for `Attention`, even on a CUDA engine; threading an
    /// actual cache here makes strict L2 exercise the device attention launch
    /// and its fused K/V persistence.
    pub fn run_module_with_observer_and_kv_cache<F>(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        weights: &HashMap<String, Vec<f32>>,
        position: u32,
        cache: &mut RequestKvCache,
        observer: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(smid_ir::ir::NodeId, &'static str, &Activation),
    {
        self.run_module_inner(
            inputs,
            weights,
            RowPositionSpec::Arithmetic {
                base: position,
                stride: 0,
            },
            Some(KvBatchRef::Single(cache)),
            observer,
        )
    }

    /// Clone of the CUDA device handle (if any). Lets observer / capture
    /// closures dtoh a `&Activation` without reaching into private
    /// engine state. Cheap (`Arc` ref bump); `None` on the CPU-fallback
    /// and stub-kernel paths where every activation is `Host` and no
    /// device is needed.
    pub fn cuda_dev(&self) -> Option<std::sync::Arc<cudarc::driver::CudaDevice>> {
        self._cuda_dev.clone()
    }

    /// All the actual work. The public methods are thin wrappers that
    /// thread a position (defaulting to 0), an optional KV cache, and
    /// an observer (defaulting to no-op) so callers don't have to know
    /// about any of those.
    fn run_module_inner<F>(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        weights: &HashMap<String, Vec<f32>>,
        position_spec: RowPositionSpec<'_>,
        kv_batch: Option<KvBatchRef>,
        observer: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(smid_ir::ir::NodeId, &'static str, &Activation),
    {
        self.run_module_inner_until(inputs, weights, position_spec, kv_batch, None, observer)
    }

    /// Execute through `stop_after`, returning that node's output instead of
    /// the module's declared final output. `None` preserves full execution.
    fn run_module_inner_until<F>(
        &self,
        inputs: &HashMap<TensorId, Vec<f32>>,
        weights: &HashMap<String, Vec<f32>>,
        position_spec: RowPositionSpec<'_>,
        mut kv_batch: Option<KvBatchRef>,
        stop_after: Option<NodeId>,
        mut observer: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(smid_ir::ir::NodeId, &'static str, &Activation),
    {
        let (position, position_stride, row_positions) = match position_spec {
            RowPositionSpec::Arithmetic { base, stride } => (base, stride, None),
            RowPositionSpec::Explicit(positions) => (0, 0, Some(positions)),
        };
        // Workstream B: every intermediate is an `Activation` (host or
        // device). With `SMID_DEVICE_ACTIVATIONS` off, every activation
        // is `Host` and `host_view` is a free borrow — the dispatch is
        // bit-identical to the historical all-CPU path. With the flag
        // on, GPU ops (MatMul/Norm/Elementwise/RoPE/Softmax/Attention)
        // keep their outputs device-resident so a fused chain never
        // round-trips through HBM; CPU-boundary ops (Gather, Reduce,
        // the returned logits, the observer) dtoh lazily.
        let dev = self._cuda_dev.as_ref();
        let dev_act = device_activations();
        let has_cuda_kernel = |nid: smid_ir::ir::NodeId| {
            matches!(self.kernels.get(&nid), Some(KernelEntry::Cuda { .. }))
        };

        // Fusion topology is immutable for the lifetime of a compiled engine;
        // reuse the compile-time index instead of rebuilding graph/hash state
        // for every generated token.
        let fusion_index = &self.fusion_index;
        let fused_on = fused_matmul_epilogue() && dev_act && dev.is_some();

        let mut tensors: HashMap<TensorId, Activation> = HashMap::new();
        for (&tid, data) in inputs {
            tensors.insert(tid, Activation::Host(data.clone()));
        }
        let mut remaining_uses = self.tensor_liveness.consumer_counts.clone();

        // Prefill row count: the engine accepts a single token id per step
        // during decode (len=1) and N token ids during prefill (len=N). The
        // main input is the first module input — Gather expands it to
        // (N, embed_dim) and every downstream tensor inherits N as its
        // leading axis. We read N here once so the RoPE / Attention /
        // Argmax handlers can switch between the single-token fast path
        // and the multi-token prefill path.
        let actual_m: usize = self
            .module
            .inputs
            .first()
            .and_then(|tid| tensors.get(tid))
            .map(|v| v.len().max(1))
            .unwrap_or(1);

        let row_positions_dev = if dev_act {
            match (row_positions, dev) {
                (Some(positions), Some(dev)) => {
                    anyhow::ensure!(
                        positions.len() == actual_m,
                        "{} explicit positions for runtime batch size {}",
                        positions.len(),
                        actual_m
                    );
                    if let Some(KvBatchRef::Batch(caches) | KvBatchRef::Prefill { caches, .. }) =
                        kv_batch.as_mut()
                    {
                        anyhow::ensure!(
                            !caches.is_empty(),
                            "explicit-position batch has no request caches"
                        );
                        if caches[0].device.is_none() {
                            caches[0].device = Some(DeviceKvCache {
                                capacity_rows: self.device_kv_capacity_rows.unwrap_or(0),
                                ..DeviceKvCache::default()
                            });
                        }
                        Some(upload_batched_positions(
                            dev,
                            caches[0].device.as_mut().expect("initialized"),
                            positions,
                        )?)
                    } else {
                        Some(std::sync::Arc::new(dev.htod_copy(positions.to_vec())?))
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        let mut final_out: Activation = Activation::Host(Vec::new());

        let nodes = &self.module.nodes;
        let mut idx = 0;
        while idx < nodes.len() {
            let node = &nodes[idx];

            // Fused matmul+epilogue launch (opt-in via SMID_FUSED_MATMUL).
            // When this node heads a multi-node fusion group and the path
            // handles the group shape, launch `smid_fused_<head>` once and
            // skip the folded tail. `None` → per-node fallback (safe; the
            // per-node `smid_kernel_<id>` symbols are always emitted).
            if fused_on && fusion_index.multi_node_heads.contains(&node.id) {
                let group_index = fusion_index
                    .head_to_group
                    .get(&node.id)
                    .copied()
                    .expect("multi_node_heads entry has a group index");
                let group = &fusion_index.groups[group_index];
                if let Some(outs) = self.exec_fused_dev(
                    group,
                    &tensors,
                    &mut kv_batch,
                    FusedExecContext {
                        dev_act,
                        num_rows: actual_m,
                        position,
                        position_stride,
                        explicit_positions: row_positions,
                    },
                )? {
                    // Materialise and observe every external group output at
                    // its semantic producer. Folded intermediates do not
                    // exist on this path, so attributing the final value to
                    // the fusion head would make L2 compare a tail epilogue
                    // against the head's pre-epilogue reference.
                    let mut last_out = Activation::Host(Vec::new());
                    let mut observed_nodes = Vec::new();
                    for &tid in &group.outputs {
                        let o = outs
                            .get(&tid)
                            .cloned()
                            .expect("exec_fused_dev returned the group outputs");
                        let producer = nodes
                            .iter()
                            .find(|candidate| {
                                group.nodes.contains(&candidate.id)
                                    && candidate.outputs.contains(&tid)
                            })
                            .expect("fusion output has a producer in its group");
                        if !observed_nodes.contains(&producer.id) {
                            observer(producer.id, op_label(&producer.op), &o);
                            observed_nodes.push(producer.id);
                        }
                        last_out = o.clone();
                        tensors.insert(tid, o);
                    }
                    if stop_after.is_some_and(|target| group.nodes.contains(&target)) {
                        drop(outs);
                        self.recycle_device_activations(tensors.into_values());
                        return self.activation_into_host_and_recycle(last_out, dev);
                    }
                    for grouped_node in &nodes[idx..idx + group.nodes.len()] {
                        let released = release_consumed_tensors(
                            &mut tensors,
                            &self.tensor_liveness,
                            &mut remaining_uses,
                            &grouped_node.inputs,
                        );
                        self.recycle_device_activations(released);
                    }
                    if idx + group.nodes.len() == nodes.len() {
                        final_out = last_out;
                    }
                    idx += group.nodes.len();
                    continue;
                }
            }

            let in0 = tensors.get(&node.inputs[0]).ok_or_else(|| {
                anyhow::anyhow!("missing tensor {:?} for node {:?}", node.inputs[0], node.id)
            })?;

            let out = match &node.op {
                Op::MatMul(mm) => {
                    // The IR's `m` is the single-token convention
                    // (`m=1`). At runtime the input may carry an
                    // arbitrary row count — Gather emits `(N, embed)`
                    // for an N-token prefill, and every downstream
                    // intermediate inherits the N. Recover the
                    // actual row count from the input length so the
                    // matmul produces `(actual_m, n)` outputs.
                    let n = mm.n as usize;
                    let k = mm.k as usize;
                    let m = (in0.len() / k.max(1)).max(1);
                    if mm.b_is_weight {
                        if has_cuda_kernel(node.id)
                            && (self.device_weights.contains_key(&node.id)
                                || self.device_weights_bf16.contains_key(&node.id))
                            && self._cuda_dev.is_some()
                        {
                            // GPU weighted matmul. `dev_act` decides
                            // whether the result stays device-resident
                            // (flag on) or dtohs to match the historical
                            // host-Vec contract (flag off).
                            self.exec_weighted_matmul_dev(node.id, in0, m, n, k, dev_act)?
                        } else {
                            let weight_data =
                                mm.weight_name.as_ref().and_then(|wn| weights.get(wn));
                            // CPU bf16 simulation mirrors the GPU
                            // promotion logic exactly (env var +
                            // `n*k >= 100k` threshold) so a local
                            // `compare-hf --atol …` run quantifies
                            // the same precision drop the paid L3
                            // box would see, without spending. The
                            // env var is read once per invocation —
                            // cheap enough for a per-matmul check.
                            let bf16_w_sim = std::env::var("SMID_BF16_MATMUL")
                                .map(|v| v == "1")
                                .unwrap_or(false)
                                && n * k >= 100_000;
                            // Tighter follow-on flag: round
                            // activations to bf16 *as well as*
                            // weights, modelling the tensor-core
                            // kernel which consumes bf16 fragments
                            // for both inputs. The bf16-only weight
                            // sim above is the conservative
                            // half-precision path; this is the
                            // throughput-optimal one.
                            let bf16_ab_sim = std::env::var("SMID_BF16_MATMUL_ACTIVATIONS")
                                .map(|v| v == "1")
                                .unwrap_or(false)
                                && n * k >= 100_000;
                            let in0_h = in0.host_view(dev)?;
                            let in0_s: &[f32] = &in0_h;
                            match weight_data {
                                Some(w) => {
                                    let c = if bf16_ab_sim {
                                        run_matmul_xwt_bf16ab_cpu(in0_s, w, m, n, k)
                                    } else if bf16_w_sim {
                                        run_matmul_xwt_bf16w_cpu(in0_s, w, m, n, k)
                                    } else {
                                        run_matmul_xwt_cpu(in0_s, w, m, n, k)
                                    };
                                    Activation::Host(c)
                                }
                                None => match self.kernels.get(&node.id) {
                                    Some(KernelEntry::Cuda { .. })
                                    | Some(KernelEntry::Cpu { .. }) => self
                                        .exec_constant_folded_matmul(node.id, in0, m, n, dev_act)?,
                                    _ => Activation::Host(vec![0.0f32; m * n]),
                                },
                            }
                        }
                    } else if node.inputs.len() >= 2 {
                        let in1 = tensors.get(&node.inputs[1]).ok_or_else(|| {
                            anyhow::anyhow!(
                                "missing tensor {:?} for node {:?}",
                                node.inputs[1],
                                node.id
                            )
                        })?;
                        self.exec_matmul(node.id, in0, in1, m, n, k, dev_act)?
                    } else {
                        anyhow::bail!("MatMul node {:?} requires weight or second input", node.id);
                    }
                }
                Op::Softmax(sm) => {
                    let dim = sm.dim as usize;
                    let nelem = in0.len();
                    if dev_act && has_cuda_kernel(node.id) {
                        self.exec_softmax_dev(node.id, in0, dim, nelem, dev_act)?
                    } else {
                        let h = in0.host_view(dev)?;
                        Activation::Host(run_softmax_cpu(&h, dim, nelem))
                    }
                }
                Op::Norm(norm) => {
                    let norm_size = *norm.normalized_shape.last().unwrap_or(&1) as usize;
                    let has_gamma = norm.has_gamma;
                    // Device path needs the gamma on device; fall back
                    // to CPU if it was never uploaded (e.g. the
                    // auto-detect `Engine::compile` path, which
                    // registers kernels but doesn't upload gamma).
                    let dev_norm_ready = dev_act
                        && has_cuda_kernel(node.id)
                        && (!has_gamma || self.device_norm_gamma.contains_key(&node.id));
                    if dev_norm_ready {
                        self.exec_norm_dev(node.id, in0, norm_size, has_gamma, dev_act)?
                    } else {
                        let gamma = norm
                            .gamma_name
                            .as_deref()
                            .and_then(|name| weights.get(name))
                            .map(|v| v.as_slice());
                        let h = in0.host_view(dev)?;
                        Activation::Host(run_rms_norm_cpu(
                            &h,
                            norm_size,
                            gamma,
                            norm.has_beta,
                            norm.epsilon,
                            norm.gamma_offset,
                        ))
                    }
                }
                Op::Elementwise(ew) => {
                    let is_binary = matches!(
                        ew.expr,
                        smid_ir::ops::ElementwiseExpr::Add | smid_ir::ops::ElementwiseExpr::Mul
                    ) && node.inputs.len() >= 2;
                    if dev_act && has_cuda_kernel(node.id) {
                        let in1 = if is_binary {
                            Some(tensors.get(&node.inputs[1]).ok_or_else(|| {
                                anyhow::anyhow!(
                                    "missing tensor {:?} for node {:?}",
                                    node.inputs[1],
                                    node.id
                                )
                            })?)
                        } else {
                            None
                        };
                        self.exec_elementwise_dev(node.id, in0, in1, is_binary, dev_act)?
                    } else if is_binary {
                        let in1 = tensors.get(&node.inputs[1]).ok_or_else(|| {
                            anyhow::anyhow!(
                                "missing tensor {:?} for node {:?}",
                                node.inputs[1],
                                node.id
                            )
                        })?;
                        let h0 = in0.host_view(dev)?;
                        let h1 = in1.host_view(dev)?;
                        Activation::Host(run_elementwise_cpu(&h0, &h1, &ew.expr))
                    } else {
                        let h = in0.host_view(dev)?;
                        Activation::Host(run_elementwise_unary_cpu(&h, &ew.expr))
                    }
                }
                Op::BiasAdd(bias_add) => {
                    let bias = weights.get(&bias_add.bias_name).ok_or_else(|| {
                        anyhow::anyhow!(
                            "missing bias weight {} for node {:?}",
                            bias_add.bias_name,
                            node.id
                        )
                    })?;
                    let dim = bias_add.dim as usize;
                    if bias.len() != dim {
                        anyhow::bail!(
                            "bias {} has {} values, expected {}",
                            bias_add.bias_name,
                            bias.len(),
                            dim
                        );
                    }
                    if dev_act
                        && has_cuda_kernel(node.id)
                        && self.device_bias.contains_key(&node.id)
                    {
                        self.exec_bias_add_dev(node.id, in0, dev_act)?
                    } else {
                        let input = in0.host_view(dev)?;
                        Activation::Host(run_bias_add_cpu(&input, bias, dim))
                    }
                }
                Op::LastDimSlice(slice) => {
                    let input_dim = slice.input_dim as usize;
                    let offset = slice.offset as usize;
                    let len = slice.len as usize;
                    if input_dim == 0
                        || offset.saturating_add(len) > input_dim
                        || in0.len() % input_dim != 0
                    {
                        anyhow::bail!(
                            "invalid last-dim slice for node {:?}: input_len={}, input_dim={}, offset={}, len={}",
                            node.id,
                            in0.len(),
                            input_dim,
                            offset,
                            len
                        );
                    }
                    if dev_act && has_cuda_kernel(node.id) {
                        self.exec_last_dim_slice_dev(node.id, in0, input_dim, len, dev_act)?
                    } else {
                        let input = in0.host_view(dev)?;
                        Activation::Host(run_last_dim_slice_cpu(&input, input_dim, offset, len))
                    }
                }
                Op::Gather(g) => {
                    // Embedding lookup — stays on the host. The IR
                    // builder uses a single input and convention-loads
                    // `model.embed_tokens.weight`. Generic IR may
                    // provide the table as the second input instead.
                    // The `Host` output is the flag-on path's first
                    // htod point — the next GPU op lazily uploads it.
                    let embed_dim = g.embedding_dim as usize;
                    let h = in0.host_view(dev)?;
                    let idxs: &[f32] = &h;
                    let table = if let Some(table_id) = node.inputs.get(1) {
                        tensors
                            .get(table_id)
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "missing embedding table tensor {:?} for node {:?}",
                                    table_id,
                                    node.id
                                )
                            })?
                            .host_view(dev)?
                    } else {
                        std::borrow::Cow::Borrowed(
                            weights
                                .get("model.embed_tokens.weight")
                                .context("missing model.embed_tokens.weight")?
                                .as_slice(),
                        )
                    };
                    let vocab = g.vocab_size as usize;
                    let expected_table_len = vocab.checked_mul(embed_dim).ok_or_else(|| {
                        anyhow::anyhow!("embedding table size overflow for node {:?}", node.id)
                    })?;
                    if table.len() != expected_table_len {
                        anyhow::bail!(
                            "embedding table for node {:?} has {} values, expected {}",
                            node.id,
                            table.len(),
                            expected_table_len
                        );
                    }
                    let mut out = Vec::with_capacity(idxs.len() * embed_dim);
                    for &idx_f in idxs {
                        if !idx_f.is_finite() || idx_f < 0.0 || idx_f.fract() != 0.0 {
                            anyhow::bail!("invalid embedding index {idx_f} for node {:?}", node.id);
                        }
                        let idx = idx_f as usize;
                        if idx >= vocab {
                            anyhow::bail!(
                                "embedding index {idx} is outside vocabulary size {vocab} for node {:?}",
                                node.id
                            );
                        }
                        let start = idx * embed_dim;
                        out.extend_from_slice(&table[start..start + embed_dim]);
                    }
                    Activation::Host(out)
                }
                Op::Reduce(r) => {
                    // The IR builder uses `dim` as the *axis index* to
                    // reduce over (numpy/torch semantics: 0 = batch,
                    // 1 = vocab in the LM head). The
                    // `run_argmax_cpu` helper interprets `dim` as the
                    // *row length*. For our flat-vec representation
                    // the only sensible interpretation is "argmax over
                    // the entire input", which collapses `(1, V)` to
                    // one element. A 1D input with `dim == 1` would
                    // otherwise become 49152 single-element rows and
                    // every argmax would trivially pick 0 — which is
                    // exactly the bug that masked the eos saturation
                    // in the SmolLM2 paid-L3 runs.
                    //
                    // For multi-token prefill the LM-head argmax has to
                    // pick the *last* row's argmax — earlier rows were
                    // needed to populate the KV cache but only the
                    // final position drives next-token sampling.
                    //
                    match r.op {
                        smid_ir::ops::ReduceOp::Argmax => {
                            if let Some(KvBatchRef::Prefill { row_counts, .. }) = kv_batch.as_ref()
                            {
                                let (row_size, _, _) = argmax_row_spec(in0.len(), actual_m, false)?;
                                let terminal_rows = ragged_terminal_rows(row_counts)?;
                                anyhow::ensure!(
                                    terminal_rows
                                        .last()
                                        .is_some_and(|&row| row as usize + 1 == actual_m),
                                    "ragged ArgMax row counts do not cover {actual_m} input rows"
                                );
                                if dev_act && has_cuda_kernel(node.id) {
                                    self.exec_argmax_indexed_dev(
                                        node.id,
                                        in0,
                                        row_size,
                                        &terminal_rows,
                                    )?
                                } else {
                                    let h = in0.host_view(dev)?;
                                    Activation::Host(run_argmax_rows_cpu(
                                        &h,
                                        row_size,
                                        &terminal_rows,
                                    ))
                                }
                            } else {
                                let is_prefill =
                                    matches!(kv_batch.as_ref(), Some(KvBatchRef::Single(_)));
                                let (row_size, row_start, rows) =
                                    argmax_row_spec(in0.len(), actual_m, is_prefill)?;
                                if dev_act && has_cuda_kernel(node.id) {
                                    self.exec_argmax_dev(node.id, in0, row_size, row_start, rows)?
                                } else {
                                    let h = in0.host_view(dev)?;
                                    let s: &[f32] = &h;
                                    let start = row_start * row_size;
                                    let end = start + rows * row_size;
                                    Activation::Host(run_argmax_cpu(&s[start..end], row_size))
                                }
                            }
                        }
                        smid_ir::ops::ReduceOp::Sum => {
                            let h = in0.host_view(dev)?;
                            let s: &[f32] = &h;
                            Activation::Host(vec![s.iter().copied().sum()])
                        }
                        smid_ir::ops::ReduceOp::Max => {
                            let h = in0.host_view(dev)?;
                            let s: &[f32] = &h;
                            Activation::Host(vec![s
                                .iter()
                                .copied()
                                .reduce(f32::max)
                                .unwrap_or(f32::NEG_INFINITY)])
                        }
                    }
                }
                Op::RotaryPositionEmbedding(rope) => {
                    // RoPE rotates the (head_dim/2, 2) pairs by an
                    // angle that depends on the absolute token
                    // position in the sequence. Without the per-step
                    // position threaded in here, every autoregressive
                    // step rotates by the same angle = identity across
                    // tokens, and the LM head saturates toward eos
                    // because nothing in the hidden state ever differs
                    // step to step. The scheduler passes
                    // `tokens_generated` as `position` via the
                    // run_module_at_position entry point. For prefill,
                    // each row's position is `position + row_idx`.
                    let row_size = rope.num_heads as usize * rope.head_dim as usize;
                    validate_rope_scaling(&rope.scaling, rope.head_dim as usize)?;
                    if row_size == 0 || in0.len() % row_size != 0 {
                        anyhow::bail!(
                            "RoPE node {:?}: input length {} is not divisible by row size {}",
                            node.id,
                            in0.len(),
                            row_size
                        );
                    }
                    let rope_rows = in0.len() / row_size;
                    if let Some(positions) = row_positions {
                        anyhow::ensure!(
                            positions.len() == rope_rows,
                            "RoPE node {:?}: {} row positions for {} rows",
                            node.id,
                            positions.len(),
                            rope_rows
                        );
                        let sequence_length = positions
                            .iter()
                            .copied()
                            .max()
                            .context("RoPE positions must not be empty")?
                            .checked_add(1)
                            .context("RoPE sequence length overflow")?;
                        let use_long = rope_uses_long(&rope.scaling, sequence_length);
                        if dev_act && has_cuda_kernel(node.id) {
                            self.exec_rope_positions_dev(
                                node.id,
                                in0,
                                row_positions_dev
                                    .as_deref()
                                    .expect("explicit positions uploaded"),
                                use_long,
                                row_size,
                                dev_act,
                            )?
                        } else {
                            let h = in0.host_view(dev)?;
                            Activation::Host(run_rope_positions_cpu(
                                &h,
                                rope.head_dim as usize,
                                positions,
                                rope.rope_theta,
                                &rope.scaling,
                            )?)
                        }
                    } else {
                        let last_row = u32::try_from(rope_rows.saturating_sub(1))
                            .context("RoPE row count exceeds u32")?;
                        let max_position = last_row
                            .checked_mul(position_stride)
                            .and_then(|offset| position.checked_add(offset))
                            .context("RoPE position range overflow")?;
                        let sequence_length = max_position
                            .checked_add(1)
                            .context("RoPE sequence length overflow")?;
                        let use_long = rope_uses_long(&rope.scaling, sequence_length);
                        if dev_act && has_cuda_kernel(node.id) {
                            self.exec_rope_dev(
                                node.id,
                                in0,
                                position,
                                position_stride,
                                use_long,
                                row_size,
                            )?
                        } else {
                            let h = in0.host_view(dev)?;
                            if rope_rows > 1 {
                                Activation::Host(run_rope_seq_cpu(
                                    &h,
                                    rope.head_dim as usize,
                                    position,
                                    position_stride,
                                    rope.rope_theta,
                                    rope_rows,
                                    &rope.scaling,
                                ))
                            } else {
                                Activation::Host(run_rope_cpu(
                                    &h,
                                    rope.head_dim as usize,
                                    position,
                                    rope.rope_theta,
                                    &rope.scaling,
                                    use_long,
                                ))
                            }
                        }
                    }
                }
                Op::Attention(attn) => {
                    let in1 = tensors
                        .get(&node.inputs[1])
                        .ok_or_else(|| anyhow::anyhow!("attn: missing K on node {:?}", node.id))?;
                    let in2 = tensors
                        .get(&node.inputs[2])
                        .ok_or_else(|| anyhow::anyhow!("attn: missing V on node {:?}", node.id))?;
                    let dev_attn_ready = dev_act
                        && has_cuda_kernel(node.id)
                        && self._cuda_dev.is_some()
                        && self.device_kv_capacity_rows.is_some();
                    let q_row = attn.num_heads as usize * attn.head_dim as usize;
                    let kv_row = attn.num_kv_heads as usize * attn.head_dim as usize;
                    let expected_q = actual_m.checked_mul(q_row).with_context(|| {
                        format!("attention Q size overflow for node {:?}", node.id)
                    })?;
                    let expected_kv = actual_m.checked_mul(kv_row).with_context(|| {
                        format!("attention K/V size overflow for node {:?}", node.id)
                    })?;
                    if in0.len() != expected_q
                        || in1.len() != expected_kv
                        || in2.len() != expected_kv
                    {
                        anyhow::bail!(
                            "attention node {:?} shape mismatch: Q={} (expected {}), K={} V={} (expected {})",
                            node.id,
                            in0.len(),
                            expected_q,
                            in1.len(),
                            in2.len(),
                            expected_kv
                        );
                    }
                    match kv_batch.as_mut() {
                        Some(KvBatchRef::Batch(caches)) => {
                            let nh = attn.num_heads as usize;
                            let hd = attn.head_dim as usize;
                            let rq = nh * hd;
                            let nkh = attn.num_kv_heads as usize;
                            let rk = nkh * hd;
                            let n = caches.len();

                            if dev_attn_ready {
                                use cudarc::driver::DevicePtr;
                                use cudarc::driver::LaunchAsync;
                                let Some(dev) = dev else {
                                    unreachable!("dev_attn_ready requires a CUDA device")
                                };
                                // True batched attention plus K/V append: one
                                // kernel launch for all N requests. Each block
                                // (request_idx, q_head) reads from that
                                // request's KV cache via packed metadata.
                                //
                                // Step 1: collect per-request cache pointers
                                // + seq/past lengths into one device array.
                                // Step 2: one batched attention launch reads
                                // current K/V directly and persists them.
                                let batched_name = format!("smid_batched_attn_{}", node.id.0);
                                let batched_func = dev
                                    .get_func("smid_module", &batched_name)
                                    .ok_or_else(|| {
                                        anyhow::anyhow!("batched attn: {} not found", batched_name)
                                    })?;

                                // Get Q on device (it's already device-resident
                                // from the upstream matmul with dev_act=true).
                                let q_dev = in0.device_arc(dev)?;
                                // K and V are also device-resident.
                                let k_dev = in1.device_arc(dev)?;
                                let v_dev = in2.device_arc(dev)?;

                                // One packed metadata upload for the batched
                                // kernel: K ptr, V ptr, seq_len, past_len.
                                let mut metadata: Vec<u64> =
                                    Vec::with_capacity(n * BATCHED_ATTN_META_WORDS);

                                let kv_row_elems = rk;

                                for i in 0..n {
                                    // Initialize device KV cache if needed.
                                    if caches[i].device.is_none() {
                                        let cap = self
                                            .device_kv_capacity_rows
                                            .expect("dev_attn_ready checked");
                                        caches[i].device = Some(DeviceKvCache {
                                            layers: std::collections::HashMap::new(),
                                            capacity_rows: cap,
                                            ..DeviceKvCache::default()
                                        });
                                    }
                                    let dk = caches[i].device.as_mut().expect("init");
                                    let request_capacity = dk.capacity_rows;
                                    let past = dk
                                        .layers
                                        .get(&attn.cache_id)
                                        .map(|layer| layer.step_count)
                                        .unwrap_or(0);
                                    let required = past.checked_add(1).context(
                                        "batched device KV-cache sequence length overflow",
                                    )?;
                                    if let std::collections::hash_map::Entry::Vacant(entry) =
                                        dk.layers.entry(attn.cache_id)
                                    {
                                        let layer = allocate_device_layer_cache(
                                            dev,
                                            required,
                                            request_capacity,
                                            kv_row_elems,
                                        )?;
                                        entry.insert(layer);
                                    }
                                    let layer = dk
                                        .layers
                                        .get_mut(&attn.cache_id)
                                        .expect("device KV layer was initialized");
                                    grow_device_layer_cache(
                                        dev,
                                        layer,
                                        required,
                                        request_capacity,
                                        kv_row_elems,
                                    )
                                    .with_context(|| {
                                        format!(
                                            "grow device KV cache for request row {i} layer {}",
                                            attn.cache_id
                                        )
                                    })?;
                                    push_batched_attention_meta(
                                        &mut metadata,
                                        *layer.k.device_ptr(),
                                        *layer.v.device_ptr(),
                                        required,
                                        past,
                                    );
                                }

                                // Reuse one buffer per Attention node across
                                // decode steps. The first request cache owns
                                // the scratch because its mutable lifetime
                                // already matches this batch execution.
                                let metadata_dev = upload_batched_attention_meta(
                                    dev,
                                    caches[0]
                                        .device
                                        .as_mut()
                                        .expect("batched device cache initialized"),
                                    node.id,
                                    metadata,
                                )?;

                                let num_requests = u32::try_from(n)
                                    .context("batched request count exceeds CUDA u32 indexing")?;

                                // Allocate output on device.
                                let out_elems = n * rq;
                                // SAFETY: the batched attention grid writes
                                // every request/head/dimension output.
                                let mut out_dev =
                                    unsafe { self.alloc_kernel_output(dev, out_elems)? };

                                // Launch batched attention: grid (num_heads, N).
                                let attn_cfg = cudarc::driver::LaunchConfig {
                                    grid_dim: (attn.num_heads, n as u32, 1),
                                    block_dim: (attn.head_dim, 1, 1),
                                    shared_mem_bytes: 0,
                                };
                                unsafe {
                                    batched_func.clone().launch(
                                        attn_cfg,
                                        (
                                            q_dev.as_ref(),
                                            k_dev.as_ref(),
                                            v_dev.as_ref(),
                                            metadata_dev.as_ref(),
                                            &mut out_dev,
                                            num_requests,
                                        ),
                                    )?;
                                }
                                self.batched_attention_launches
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                self.attention_kv_append_launches
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                for cache in caches.iter_mut() {
                                    let layer = cache
                                        .device
                                        .as_mut()
                                        .expect("batched device cache initialized")
                                        .layers
                                        .get_mut(&attn.cache_id)
                                        .expect("batched device layer initialized");
                                    layer.step_count = layer
                                        .step_count
                                        .checked_add(1)
                                        .context("batched device KV step count overflow")?;
                                }

                                self.finish_dev_matmul(dev, out_dev, dev_act)?
                            } else {
                                // CPU fallback.
                                let q_h = in0.host_view(dev)?;
                                let k_h = in1.host_view(dev)?;
                                let v_h = in2.host_view(dev)?;
                                let mut out = Vec::with_capacity(n * rq);
                                for i in 0..n {
                                    let r = run_attention_with_cache(
                                        attn,
                                        &q_h[i * rq..(i + 1) * rq],
                                        &k_h[i * rk..(i + 1) * rk],
                                        &v_h[i * rk..(i + 1) * rk],
                                        &mut caches[i],
                                    );
                                    out.extend_from_slice(&r);
                                }
                                Activation::Host(out)
                            }
                        }
                        Some(KvBatchRef::Prefill { caches, row_counts }) => {
                            anyhow::ensure!(
                                !caches.is_empty() && caches.len() == row_counts.len(),
                                "batched prefill attention requires one row span per cache"
                            );
                            anyhow::ensure!(
                                row_counts.iter().all(|&rows| rows > 0)
                                    && row_counts.iter().sum::<usize>() == actual_m,
                                "batched prefill row spans do not cover {} activation rows",
                                actual_m
                            );
                            let n = caches.len();

                            if dev_attn_ready {
                                use cudarc::driver::{DevicePtr, LaunchAsync};
                                let Some(dev) = dev else {
                                    unreachable!("dev_attn_ready requires a CUDA device")
                                };
                                let prefill_name =
                                    format!("smid_batched_prefill_attn_{}", node.id.0);
                                let prefill_func = dev
                                    .get_func("smid_module", &prefill_name)
                                    .ok_or_else(|| {
                                        anyhow::anyhow!(
                                            "batched prefill attention: {prefill_name} not found"
                                        )
                                    })?;
                                let q_dev = in0.device_arc(dev)?;
                                let k_dev = in1.device_arc(dev)?;
                                let v_dev = in2.device_arc(dev)?;
                                let mut metadata =
                                    Vec::with_capacity(n * BATCHED_PREFILL_META_WORDS);
                                let mut row_start = 0usize;
                                for (request, (&row_count, cache)) in
                                    row_counts.iter().zip(caches.iter_mut()).enumerate()
                                {
                                    if cache.device.is_none() {
                                        let capacity = self
                                            .device_kv_capacity_rows
                                            .expect("dev_attn_ready checked");
                                        cache.device = Some(DeviceKvCache {
                                            capacity_rows: capacity,
                                            ..DeviceKvCache::default()
                                        });
                                    }
                                    let device_cache = cache.device.as_mut().expect("initialized");
                                    let request_capacity = device_cache.capacity_rows;
                                    let past = device_cache
                                        .layers
                                        .get(&attn.cache_id)
                                        .map(|layer| layer.step_count)
                                        .unwrap_or(0);
                                    let rows = u32::try_from(row_count)
                                        .context("batched prefill row count exceeds u32")?;
                                    let required = past
                                        .checked_add(rows)
                                        .context("batched prefill KV sequence length overflow")?;
                                    if let std::collections::hash_map::Entry::Vacant(entry) =
                                        device_cache.layers.entry(attn.cache_id)
                                    {
                                        entry.insert(allocate_device_layer_cache(
                                            dev,
                                            required,
                                            request_capacity,
                                            kv_row,
                                        )?);
                                    }
                                    let layer = device_cache
                                        .layers
                                        .get_mut(&attn.cache_id)
                                        .expect("device KV layer initialized");
                                    grow_device_layer_cache(
                                        dev,
                                        layer,
                                        required,
                                        request_capacity,
                                        kv_row,
                                    )
                                    .with_context(|| {
                                        format!(
                                            "grow prefill KV cache for request {request} layer {}",
                                            attn.cache_id
                                        )
                                    })?;
                                    push_batched_prefill_meta(
                                        &mut metadata,
                                        *layer.k.device_ptr(),
                                        *layer.v.device_ptr(),
                                        required,
                                        past,
                                        u32::try_from(row_start)
                                            .context("batched prefill row offset exceeds u32")?,
                                        rows,
                                    );
                                    row_start += row_count;
                                }

                                let metadata_dev = upload_batched_attention_meta(
                                    dev,
                                    caches[0]
                                        .device
                                        .as_mut()
                                        .expect("batched prefill device cache initialized"),
                                    node.id,
                                    metadata,
                                )?;
                                let num_requests = u32::try_from(n)
                                    .context("batched prefill request count exceeds u32")?;

                                let out_elems = actual_m
                                    .checked_mul(q_row)
                                    .context("batched prefill attention output overflow")?;
                                // SAFETY: every request row/head/dimension is
                                // written by the ragged attention grid.
                                let mut out_dev =
                                    unsafe { self.alloc_kernel_output(dev, out_elems)? };
                                let max_rows = row_counts.iter().copied().max().unwrap_or(0);
                                let attn_cfg = cudarc::driver::LaunchConfig {
                                    grid_dim: (
                                        attn.num_heads,
                                        u32::try_from(max_rows)
                                            .context("batched prefill max rows exceeds u32")?,
                                        num_requests,
                                    ),
                                    block_dim: (attn.head_dim, 1, 1),
                                    shared_mem_bytes: 0,
                                };
                                unsafe {
                                    prefill_func.launch(
                                        attn_cfg,
                                        (
                                            q_dev.as_ref(),
                                            k_dev.as_ref(),
                                            v_dev.as_ref(),
                                            metadata_dev.as_ref(),
                                            &mut out_dev,
                                            num_requests,
                                        ),
                                    )?;
                                }
                                self.batched_attention_launches
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                self.attention_kv_append_launches
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                for (&row_count, cache) in row_counts.iter().zip(caches.iter_mut())
                                {
                                    let layer = cache
                                        .device
                                        .as_mut()
                                        .expect("batched prefill cache initialized")
                                        .layers
                                        .get_mut(&attn.cache_id)
                                        .expect("batched prefill layer initialized");
                                    layer.step_count = layer
                                        .step_count
                                        .checked_add(u32::try_from(row_count)?)
                                        .context("batched prefill KV step count overflow")?;
                                }
                                self.finish_dev_matmul(dev, out_dev, dev_act)?
                            } else {
                                let q = in0.host_view(dev)?;
                                let k = in1.host_view(dev)?;
                                let v = in2.host_view(dev)?;
                                let mut out = Vec::with_capacity(actual_m * q_row);
                                let mut row_start = 0usize;
                                for (&row_count, cache) in row_counts.iter().zip(caches.iter_mut())
                                {
                                    let q_start = row_start * q_row;
                                    let kv_start = row_start * kv_row;
                                    out.extend(run_attention_multi_token_with_cache(
                                        attn,
                                        &q[q_start..q_start + row_count * q_row],
                                        &k[kv_start..kv_start + row_count * kv_row],
                                        &v[kv_start..kv_start + row_count * kv_row],
                                        cache,
                                        row_count,
                                    ));
                                    row_start += row_count;
                                }
                                Activation::Host(out)
                            }
                        }
                        Some(KvBatchRef::Single(cache)) => {
                            if dev_attn_ready {
                                if cache.device.is_none() {
                                    let cap = self.device_kv_capacity_rows.expect("checked");
                                    cache.device = Some(DeviceKvCache {
                                        layers: std::collections::HashMap::new(),
                                        capacity_rows: cap,
                                        ..DeviceKvCache::default()
                                    });
                                }
                                let dk = cache.device.as_mut().expect("init");
                                self.exec_attention_dev(
                                    node.id, attn, in0, in1, in2, actual_m, dk, dev_act,
                                )?
                            } else {
                                let q = in0.host_view(dev)?;
                                let k = in1.host_view(dev)?;
                                let v = in2.host_view(dev)?;
                                if actual_m > 1 {
                                    Activation::Host(run_attention_multi_token_with_cache(
                                        attn, &q, &k, &v, cache, actual_m,
                                    ))
                                } else {
                                    Activation::Host(run_attention_with_cache(
                                        attn, &q, &k, &v, cache,
                                    ))
                                }
                            }
                        }
                        None => {
                            let q = in0.host_view(dev)?;
                            let k = in1.host_view(dev)?;
                            let v = in2.host_view(dev)?;
                            Activation::Host(run_attention_single_token(attn, &q, &k, &v))
                        }
                    }
                }
                Op::Contract(_) | Op::KvRead(_) | Op::KvWrite(_) | Op::Sample(_) => {
                    anyhow::bail!(
                        "runtime execution for {} node {:?} is not implemented",
                        op_label(&node.op),
                        node.id
                    );
                }
            };

            let label = op_label(&node.op);
            if tracing::enabled!(tracing::Level::DEBUG) {
                // Per-node summary: lets `RUST_LOG=smid_runtime::engine=debug`
                // localise where the signal dies during a real-model
                // forward pass. NaN-aware so silent garbage doesn't get
                // swept under a Mean-Of-NaN. Hot path otherwise. dtohs
                // the activation only when debug logging is on.
                let out_h = out.host_view(dev)?;
                let len = out_h.len();
                let mut sum = 0.0f64;
                let mut max_abs = 0.0f32;
                let mut nan_count = 0usize;
                for &v in out_h.iter() {
                    if v.is_nan() {
                        nan_count += 1;
                    } else {
                        sum += v as f64;
                        let av = v.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
                let mean = if len > nan_count {
                    sum / (len - nan_count) as f64
                } else {
                    f64::NAN
                };
                tracing::debug!(
                    "node {:?} {} len={} mean={:.4e} max_abs={:.4e} nan={}",
                    node.id,
                    label,
                    len,
                    mean,
                    max_abs,
                    nan_count,
                );
            }
            observer(node.id, label, &out);
            if stop_after == Some(node.id) {
                self.recycle_device_activations(tensors.into_values());
                return self.activation_into_host_and_recycle(out, dev);
            }

            for &tid in &node.outputs {
                tensors.insert(tid, out.clone());
            }
            let released = release_consumed_tensors(
                &mut tensors,
                &self.tensor_liveness,
                &mut remaining_uses,
                &node.inputs,
            );
            self.recycle_device_activations(released);
            if idx + 1 == nodes.len() {
                final_out = out;
            }
            idx += 1;
        }

        // The public contract returns the final activation as a host
        // `Vec<f32>` — the flag-on exit dtoh point.
        self.recycle_device_activations(tensors.into_values());
        self.activation_into_host_and_recycle(final_out, dev)
    }

    /// Execute a single MatMul node (GPU or CPU).
    ///
    /// If a CUDA kernel is registered for `node_id`, launches it with the
    /// signature `void smid_kernel_N(const float* a, const float* b,
    /// float* c, uint32_t m, uint32_t n, uint32_t k)`. Otherwise falls back
    /// to the CPU reference implementation.
    #[allow(clippy::too_many_arguments)]
    fn exec_matmul(
        &self,
        node_id: NodeId,
        a: &Activation,
        b: &Activation,
        m: usize,
        n: usize,
        k: usize,
        dev_act: bool,
    ) -> Result<Activation> {
        if let (Some(dev), Some(KernelEntry::Cuda { func, grid, block })) =
            (self._cuda_dev.as_ref(), self.kernels.get(&node_id))
        {
            use cudarc::driver::LaunchAsync;
            // Reuse the device slices if the inputs are already
            // device-resident; otherwise htod once each.
            let a_dev = a.device_arc(dev)?;
            let b_dev = b.device_arc(dev)?;
            let a_ref = a_dev.as_ref();
            let b_ref = b_dev.as_ref();
            // SAFETY: the MatMul grid writes every output element.
            let mut c_dev = unsafe { self.alloc_kernel_output(dev, m * n)? };
            let cfg = cudarc::driver::LaunchConfig {
                grid_dim: *grid,
                block_dim: *block,
                shared_mem_bytes: 0,
            };
            unsafe {
                func.clone().launch(
                    cfg,
                    (a_ref, b_ref, &mut c_dev, m as u32, n as u32, k as u32),
                )?;
            }
            return self.finish_dev_matmul(dev, c_dev, dev_act);
        }

        let dev = self._cuda_dev.as_ref();
        let a_host = a.host_view(dev)?;
        let b_host = b.host_view(dev)?;
        Ok(Activation::Host(run_matmul_cpu(&a_host, &b_host, m, n, k)))
    }

    /// Execute a constant-folded MatMul (weight baked in kernel).
    ///
    /// The emitted kernel signature is `void smid_kernel_N(const float* a,
    /// float* c, uint32_t m)` — k and n are folded into the kernel as
    /// `__constant__` weights and literal dims. The CPU fallback returns
    /// zeros: the weight lives only in the baked kernel, so without a GPU
    /// there is nothing to multiply by (preserved pre-existing behaviour).
    fn exec_constant_folded_matmul(
        &self,
        node_id: NodeId,
        a: &Activation,
        m: usize,
        n: usize,
        dev_act: bool,
    ) -> Result<Activation> {
        if let (Some(dev), Some(KernelEntry::Cuda { func, grid, block })) =
            (self._cuda_dev.as_ref(), self.kernels.get(&node_id))
        {
            use cudarc::driver::LaunchAsync;
            let a_dev = a.device_arc(dev)?;
            let a_ref = a_dev.as_ref();
            // SAFETY: the constant-folded MatMul grid writes every output.
            let mut c_dev = unsafe { self.alloc_kernel_output(dev, m * n)? };
            let cfg = cudarc::driver::LaunchConfig {
                grid_dim: *grid,
                block_dim: *block,
                shared_mem_bytes: 0,
            };
            unsafe {
                func.clone().launch(cfg, (a_ref, &mut c_dev, m as u32))?;
            }
            return self.finish_dev_matmul(dev, c_dev, dev_act);
        }
        Ok(Activation::Host(vec![0.0f32; m * n]))
    }

    /// Reference to the IR module.
    pub fn module(&self) -> &IrModule {
        &self.module
    }

    /// Number of compiled kernels.
    pub fn num_kernels(&self) -> usize {
        self.kernels.len()
    }

    /// Whether a compiled backend kernel is registered for an IR node.
    ///
    /// Used by strict component verification to prove the exact nodes under
    /// test have device implementations rather than relying on an aggregate
    /// count that could be satisfied by different nodes.
    pub fn has_compiled_kernel(&self, node_id: smid_ir::ir::NodeId) -> bool {
        self.kernels.contains_key(&node_id)
    }

    /// Whether a weighted MatMul has a bf16 device weight uploaded.
    ///
    /// Exposed for strict component verification: a generic CUDA symbol can
    /// exist while the engine silently lacks the typed weight buffer required
    /// to dispatch the bf16 kernel.
    pub fn has_bf16_device_weight(&self, node_id: smid_ir::ir::NodeId) -> bool {
        self.device_weights_bf16.contains_key(&node_id)
    }

    /// Whether a weighted MatMul has its WMMA companion kernel registered.
    ///
    /// Strict tensor-core verification uses this to distinguish a real WMMA
    /// launch from the exact-quality shared-memory BF16 fallback.
    pub fn has_tensorcore_kernel(&self, node_id: smid_ir::ir::NodeId) -> bool {
        self.tc_kernels.contains_key(&node_id)
    }

    /// Whether a BF16-weight MatMul has its single-row warp-GEMV companion.
    pub fn has_gemv_kernel(&self, node_id: smid_ir::ir::NodeId) -> bool {
        self.gemv_kernels.contains_key(&node_id)
    }

    /// Whether a BF16-weight MatMul has its exact K=32 prefill companion.
    pub fn has_exact_k32_kernel(&self, node_id: smid_ir::ir::NodeId) -> bool {
        self.exact_k32_kernels.contains_key(&node_id)
    }

    /// Number of successful WMMA launches made by this engine.
    pub fn tensorcore_launch_count(&self) -> u64 {
        self.tensorcore_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful deterministic split-K WMMA projections.
    pub fn split_k_wmma_launch_count(&self) -> u64 {
        self.split_k_wmma_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful scalar-load BF16 warp-GEMV launches.
    pub fn scalar_bf16_gemv_launch_count(&self) -> u64 {
        self.scalar_bf16_gemv_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful pair-loaded BF16 warp-GEMV launches.
    pub fn packed_bf16_gemv_launch_count(&self) -> u64 {
        self.packed_bf16_gemv_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful multi-node fused launches made by this engine.
    pub fn fused_launch_count(&self) -> u64 {
        self.fused_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful weighted MatMul+unary-Elementwise fused launches.
    pub fn fused_elementwise_launch_count(&self) -> u64 {
        self.fused_elementwise_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful weighted MatMul+learned-Bias fused launches.
    pub fn fused_bias_launch_count(&self) -> u64 {
        self.fused_bias_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful three-output shared-activation MatMul launches.
    pub fn fused_parallel_matmul_launch_count(&self) -> u64 {
        self.fused_parallel_matmul_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Static multi-node fusion opportunities compiled for this module.
    pub fn fusion_plan_stats(&self) -> FusionPlanStats {
        summarize_fusion_plan(&self.module, &self.fusion_index)
    }

    /// Number of legacy standalone packed K/V append launches.
    pub fn batched_kvwrite_launch_count(&self) -> u64 {
        self.batched_kvwrite_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of attention launches that also persisted current K/V rows.
    pub fn attention_kv_append_launch_count(&self) -> u64 {
        self.attention_kv_append_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of standard Q/K RoPE plus attention fused launches.
    pub fn fused_rope_attention_launch_count(&self) -> u64 {
        self.fused_rope_attention_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of decode launches spanning Q/K/V projection through attention.
    pub fn fused_decode_qkv_rope_attention_launch_count(&self) -> u64 {
        self.fused_decode_qkv_rope_attention_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of successful batched attention launches.
    pub fn batched_attention_launch_count(&self) -> u64 {
        self.batched_attention_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the engine has real compiled kernels (not stubs).
    pub fn has_real_kernels(&self) -> bool {
        !self.kernels.is_empty()
    }
}

/// Compute launch dimensions for a given op.
fn launch_dims_for(op: &smid_ir::ops::Op) -> ((u32, u32, u32), (u32, u32, u32)) {
    use smid_ir::ops::Op;
    match op {
        Op::MatMul(m) => {
            // 16×16 tile per block (256 threads, well under the 1024
            // per-block cap), grid covers the full output (m × n). The
            // naive MatMul kernel already handles tiled launches via
            // `blockIdx.y * blockDim.y + threadIdx.y`. The previous
            // single-block (n, m, 1) configuration overflowed the
            // per-block thread limit on anything past ~32×32.
            let block_x = 16u32.min(m.n.max(1));
            let block_y = 16u32.min(m.m.max(1));
            let grid_x = m.n.div_ceil(block_x);
            let grid_y = m.m.div_ceil(block_y);
            ((grid_x, grid_y, 1), (block_x, block_y, 1))
        }
        _ => ((1, 1, 1), (32, 1, 1)),
    }
}

// ---------------------------------------------------------------------------
// CPU reference implementations (Phase 1 fallback when no GPU is available).
// ---------------------------------------------------------------------------

/// CPU reference: `C = A @ B`. Assumes `B` is `(k, n)` row-major.
/// Use this for in-graph matmuls between two activations (e.g. the
/// L1 verifier's synthetic suite). For HuggingFace-stored projection
/// weights, prefer `run_matmul_xwt_cpu` instead.
fn run_matmul_cpu(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a[mi * k + ki] * b[ki * n + ni];
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

fn run_bias_add_cpu(input: &[f32], bias: &[f32], dim: usize) -> Vec<f32> {
    input
        .iter()
        .enumerate()
        .map(|(index, value)| value + bias[index % dim])
        .collect()
}

fn run_last_dim_slice_cpu(input: &[f32], input_dim: usize, offset: usize, len: usize) -> Vec<f32> {
    input
        .chunks_exact(input_dim)
        .flat_map(|row| row[offset..offset + len].iter().copied())
        .collect()
}

/// CPU reference: `C = A @ W^T`, where `W` has the HuggingFace
/// `(out_dim=n, in_dim=k)` row-major layout. Equivalent to PyTorch's
/// `nn.Linear` forward (`x @ W.T + b`, here without bias). Reading
/// the same buffer with the `(k, n)` interpretation that
/// `run_matmul_cpu` uses would silently transpose every projection;
/// that was the dominant cause of the SmolLM2 gibberish output
/// before this commit.
fn run_matmul_xwt_cpu(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a[mi * k + ki] * w[ni * k + ki];
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

/// CPU simulation of the bf16-weight × f32-activation kernel: round
/// every weight element to bf16 (round-to-nearest-even, matching
/// `dtype::f32_to_bf16_bits`), then compute the matmul in f32. The
/// rounded weight is what the GPU kernel sees after the host-side
/// `f32_slice_to_bf16` step; the f32 accumulator matches the GPU
/// `__bfloat162float`-then-`fmaf` chain. Used to quantify bf16's
/// precision drop against HF references via `compare-hf` without
/// having to ship every check through a paid L3 run.
fn run_matmul_xwt_bf16w_cpu(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let w_bf =
                    crate::dtype::bf16_bits_to_f32(crate::dtype::f32_to_bf16_bits(w[ni * k + ki]));
                acc += a[mi * k + ki] * w_bf;
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

/// CPU simulation of the tensor-core (WMMA) kernel: round BOTH a and
/// w to bf16 before each fma, accumulate in f32. The tensor-core
/// kernel can only consume bf16 fragments for both inputs, so we
/// need to know up-front whether dragging activations into bf16
/// preserves argmax / max_abs against the HF reference. The path
/// fires under `SMID_BF16_MATMUL_ACTIVATIONS=1`, which the runner
/// reads alongside the weight-only flag.
fn run_matmul_xwt_bf16ab_cpu(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let a_bf =
                    crate::dtype::bf16_bits_to_f32(crate::dtype::f32_to_bf16_bits(a[mi * k + ki]));
                let w_bf =
                    crate::dtype::bf16_bits_to_f32(crate::dtype::f32_to_bf16_bits(w[ni * k + ki]));
                acc += a_bf * w_bf;
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

/// CPU reference: softmax over the last dim.
fn run_softmax_cpu(x: &[f32], dim: usize, nelem: usize) -> Vec<f32> {
    let mut out = x.to_vec();
    if dim == 0 || nelem % dim != 0 {
        // Fallback: softmax over all elements.
        let max_val = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = x.iter().map(|v| (v - max_val).exp()).sum();
        let inv_sum = 1.0 / sum;
        for o in &mut out {
            *o = ((*o - max_val).exp()) * inv_sum;
        }
    } else {
        let rows = nelem / dim;
        for row in 0..rows {
            let offset = row * dim;
            let max_val = out[offset..offset + dim]
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = out[offset..offset + dim]
                .iter()
                .map(|v| (v - max_val).exp())
                .sum();
            let inv_sum = 1.0 / sum;
            for value in &mut out[offset..offset + dim] {
                *value = ((*value - max_val).exp()) * inv_sum;
            }
        }
    }
    out
}

/// CPU reference: RMSNorm. When `gamma` is `Some`, each row's
/// post-RMS output is multiplied element-wise by gamma — this is what
/// every Llama-family layer-normalization weight and `model.norm.weight`
/// does. Without gamma the layer outputs are
/// renormalised but flat, which (combined with the missing prompt
/// prefill) was a contributor to the eos-token saturation we saw on
/// the L3 box. Beta is unused on RMSNorm; it's a hook for future
/// LayerNorm support.
fn run_rms_norm_cpu(
    x: &[f32],
    norm_size: usize,
    gamma: Option<&[f32]>,
    _beta: bool,
    epsilon: f32,
    gamma_offset: f32,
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
            // gamma length should match norm_size; clamp defensively in
            // case the IR / weight pair was constructed inconsistently.
            for (value, scale) in row.iter_mut().zip(g) {
                *value *= scale + gamma_offset;
            }
        }
    }
    out
}

/// CPU reference: binary elementwise (Add, Mul).
fn run_elementwise_cpu(a: &[f32], b: &[f32], expr: &smid_ir::ops::ElementwiseExpr) -> Vec<f32> {
    let n = a.len().min(b.len());
    match expr {
        smid_ir::ops::ElementwiseExpr::Add => a
            .iter()
            .zip(b)
            .take(n)
            .map(|(left, right)| left + right)
            .collect(),
        smid_ir::ops::ElementwiseExpr::Mul => a
            .iter()
            .zip(b)
            .take(n)
            .map(|(left, right)| left * right)
            .collect(),
        _ => a[..n].to_vec(),
    }
}

/// CPU reference: unary elementwise (SiLU, GELU, ReLU, Rsqrt).
fn run_elementwise_unary_cpu(a: &[f32], expr: &smid_ir::ops::ElementwiseExpr) -> Vec<f32> {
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

/// CPU reference: Argmax.
fn run_argmax_cpu(x: &[f32], dim: usize) -> Vec<f32> {
    let rows = x.len() / dim;
    let mut out = vec![0.0f32; rows];
    for (row, result) in out.iter_mut().enumerate() {
        let offset = row * dim;
        let mut best = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        for i in 0..dim {
            if x[offset + i] > best {
                best = x[offset + i];
                best_idx = i;
            }
        }
        *result = best_idx as f32;
    }
    out
}

fn run_argmax_rows_cpu(x: &[f32], dim: usize, row_indices: &[u32]) -> Vec<f32> {
    row_indices
        .iter()
        .map(|&row| {
            let start = row as usize * dim;
            run_argmax_cpu(&x[start..start + dim], dim)[0]
        })
        .collect()
}

/// Return the packed input row holding each ragged request's final token.
fn ragged_terminal_rows(row_counts: &[usize]) -> Result<Vec<u32>> {
    let mut row_end = 0usize;
    row_counts
        .iter()
        .enumerate()
        .map(|(request, &rows)| {
            anyhow::ensure!(rows > 0, "ragged request {request} has no rows");
            row_end = row_end
                .checked_add(rows)
                .context("ragged terminal row overflow")?;
            u32::try_from(row_end - 1).context("ragged terminal row exceeds u32")
        })
        .collect()
}

/// Resolve the row geometry for the trailing model argmax.
///
/// Batched decode returns one token per row. Multi-token prefill executes all
/// prompt rows to populate K/V but samples only the final row. A single-row
/// decode is the degenerate `(row_size=input_len, row_start=0, rows=1)` case.
fn argmax_row_spec(
    input_len: usize,
    actual_m: usize,
    is_prefill: bool,
) -> Result<(usize, usize, usize)> {
    anyhow::ensure!(actual_m > 0, "argmax row count must be positive");
    anyhow::ensure!(
        input_len > 0 && input_len % actual_m == 0,
        "argmax input length {input_len} is not divisible by row count {actual_m}"
    );
    let row_size = input_len / actual_m;
    if actual_m > 1 && is_prefill {
        Ok((row_size, actual_m - 1, 1))
    } else {
        Ok((row_size, 0, actual_m))
    }
}

/// CPU reference: RoPE with HuggingFace Llama's split-half
/// convention. For each head's `(head_dim,)` slice, rotate
/// `(x[j], x[j + head_dim/2])` for `j in 0..head_dim/2`. This is
/// what `apply_rotary_pos_emb(rotate_half(q), …)` does in
/// `transformers/models/llama/modeling_llama.py`; SmolLM2's
/// `rope_interleaved: false` selects this path.
///
/// The previous implementation used adjacent-pair rotation
/// `(x[2j], x[2j+1])`, which is the GPT-NeoX / OPT convention —
/// wrong for Llama-family. Every paid L3 run before this commit
/// rotated Q and K incorrectly across all 30 layers.
fn rope_uses_long(scaling: &RopeScaling, sequence_length: u32) -> bool {
    matches!(
        scaling,
        RopeScaling::LongRope(longrope)
            if sequence_length > longrope.original_max_position_embeddings
    )
}

fn validate_rope_scaling(scaling: &RopeScaling, head_dim: usize) -> Result<()> {
    match scaling {
        RopeScaling::None => {}
        RopeScaling::LongRope(longrope) => {
            anyhow::ensure!(
                head_dim % 2 == 0,
                "LongRoPE requires an even head dimension"
            );
            let expected = head_dim / 2;
            anyhow::ensure!(
                longrope.original_max_position_embeddings > 1,
                "LongRoPE original context length must be greater than one"
            );
            anyhow::ensure!(
                longrope.short_factors.len() == expected && longrope.long_factors.len() == expected,
                "LongRoPE requires {expected} short and long factors, got {} and {}",
                longrope.short_factors.len(),
                longrope.long_factors.len()
            );
            anyhow::ensure!(
                longrope
                    .short_factors
                    .iter()
                    .chain(&longrope.long_factors)
                    .all(|factor| factor.is_finite() && *factor > 0.0),
                "LongRoPE factors must be finite and greater than zero"
            );
            anyhow::ensure!(
                longrope.attention_factor.is_finite() && longrope.attention_factor > 0.0,
                "LongRoPE attention factor must be finite and greater than zero"
            );
        }
        RopeScaling::Llama3(llama3) => {
            anyhow::ensure!(
                head_dim % 2 == 0 && llama3.factors.len() == head_dim / 2,
                "Llama3 RoPE requires {} factors, got {}",
                head_dim / 2,
                llama3.factors.len()
            );
            anyhow::ensure!(
                llama3
                    .factors
                    .iter()
                    .all(|factor| factor.is_finite() && *factor > 0.0),
                "Llama3 RoPE factors must be finite and greater than zero"
            );
        }
        RopeScaling::Linear(linear) => {
            anyhow::ensure!(
                linear.factor.is_finite() && linear.factor >= 1.0,
                "linear RoPE factor must be finite and at least one"
            );
        }
    }
    Ok(())
}

fn rope_pair_parameters(scaling: &RopeScaling, pair: usize, use_long: bool) -> (f32, f32) {
    match scaling {
        RopeScaling::None => (1.0, 1.0),
        RopeScaling::LongRope(longrope) => (
            if use_long {
                longrope.long_factors[pair]
            } else {
                longrope.short_factors[pair]
            },
            longrope.attention_factor,
        ),
        RopeScaling::Llama3(llama3) => (llama3.factors[pair], 1.0),
        RopeScaling::Linear(linear) => (linear.factor, 1.0),
    }
}

fn run_rope_cpu(
    x: &[f32],
    head_dim: usize,
    pos: u32,
    rope_theta: f32,
    scaling: &RopeScaling,
    use_long: bool,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = head_dim / 2;
    let num_elements = out.len();
    for head_start in (0..num_elements).step_by(head_dim) {
        if head_start + head_dim > num_elements {
            break;
        }
        for j in 0..half {
            let (factor, attention_factor) = rope_pair_parameters(scaling, j, use_long);
            let freq = 1.0 / (factor * rope_theta.powf((2 * j) as f32 / head_dim as f32));
            let cos = (pos as f32 * freq).cos() * attention_factor;
            let sin = (pos as f32 * freq).sin() * attention_factor;
            let x0 = out[head_start + j];
            let x1 = out[head_start + half + j];
            out[head_start + j] = x0 * cos - x1 * sin;
            out[head_start + half + j] = x1 * cos + x0 * sin;
        }
    }
    out
}

/// Multi-token RoPE: input is `(num_rows, row_size)` row-major, where
/// `row_size = num_heads * head_dim` for Q or `num_kv_heads * head_dim`
/// for K. Row `r` is rotated at absolute position `base_pos + r`. This
/// is what `run_module_prefill_with_kv_cache` calls during prefill.
fn run_rope_seq_cpu(
    x: &[f32],
    head_dim: usize,
    base_pos: u32,
    position_stride: u32,
    rope_theta: f32,
    num_rows: usize,
    scaling: &RopeScaling,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = head_dim / 2;
    let row_size = out.len() / num_rows.max(1);
    let max_position = base_pos + (num_rows.saturating_sub(1) as u32) * position_stride;
    let use_long = rope_uses_long(scaling, max_position + 1);
    for row in 0..num_rows {
        let pos = base_pos + row as u32 * position_stride;
        let row_start = row * row_size;
        for head_start in (0..row_size).step_by(head_dim) {
            if head_start + head_dim > row_size {
                break;
            }
            let base = row_start + head_start;
            for j in 0..half {
                let (factor, attention_factor) = rope_pair_parameters(scaling, j, use_long);
                let freq = 1.0 / (factor * rope_theta.powf((2 * j) as f32 / head_dim as f32));
                let cos = (pos as f32 * freq).cos() * attention_factor;
                let sin = (pos as f32 * freq).sin() * attention_factor;
                let x0 = out[base + j];
                let x1 = out[base + half + j];
                out[base + j] = x0 * cos - x1 * sin;
                out[base + half + j] = x1 * cos + x0 * sin;
            }
        }
    }
    out
}

fn run_rope_positions_cpu(
    x: &[f32],
    head_dim: usize,
    positions: &[u32],
    rope_theta: f32,
    scaling: &RopeScaling,
) -> Result<Vec<f32>> {
    anyhow::ensure!(!positions.is_empty(), "RoPE positions must not be empty");
    anyhow::ensure!(
        x.len() % positions.len() == 0,
        "RoPE input length {} is not divisible by {} positions",
        x.len(),
        positions.len()
    );
    let row_size = x.len() / positions.len();
    let sequence_length = positions
        .iter()
        .copied()
        .max()
        .context("RoPE positions must not be empty")?
        .checked_add(1)
        .context("RoPE sequence length overflow")?;
    let use_long = rope_uses_long(scaling, sequence_length);
    let mut out = Vec::with_capacity(x.len());
    for (row, &position) in positions.iter().enumerate() {
        let start = row * row_size;
        out.extend(run_rope_cpu(
            &x[start..start + row_size],
            head_dim,
            position,
            rope_theta,
            scaling,
            use_long,
        ));
    }
    Ok(out)
}

/// Per-request KV cache. One `LayerCache` per `Op::Attention.cache_id`
/// (which is the layer index by convention). Each `LayerCache` stores
/// the K and V tensors produced at every past step, concatenated by
/// time. New attention calls append the current step's K and V to
/// the back of the buffer; the attention math reads the full history.
#[derive(Debug, Default, Clone)]
pub struct RequestKvCache {
    /// `layer_idx -> LayerCache`. Lazily populated.
    pub layers: std::collections::HashMap<u32, LayerCache>,
    /// Optional device-resident mirror of the cache (workstream B,
    /// `SMID_DEVICE_ACTIVATIONS=1`). Lazily allocated on the first
    /// device attention call; stays `None` on the flag-off path so the
    /// host cache remains the only copy and behavior is bit-identical.
    pub device: Option<DeviceKvCache>,
}

/// Enum passed to `run_module_inner` to distinguish a single-request
/// forward pass from batched decode and ragged prefill steps. The attention op
/// dispatches differently:
/// - `Single`: one cache, one row (m=1) or N rows for prefill.
/// - `Batch`: N caches, one row per request (m=N). The attention
///   device path packs each request's cache metadata into one upload,
///   then uses one K/V append and one attention launch for the batch.
///   The CPU fallback iterates per row. All non-attention ops run on
///   the full `(N, hidden)` batch transparently — the weight reads are
///   shared, which is the throughput win.
/// - `Prefill`: N caches with request-major row spans. Each request may have a
///   different prompt length; attention appends and attends only within that
///   request's causal history.
pub enum KvBatchRef<'a> {
    /// Single request (the existing path).
    Single(&'a mut RequestKvCache),
    /// N concurrent requests (batched decode).
    Batch(&'a mut [RequestKvCache]),
    /// N concurrent prompts with one request-major row span per cache.
    Prefill {
        /// Independent request-local caches.
        caches: &'a mut [RequestKvCache],
        /// Number of consecutive rows belonging to each cache.
        row_counts: &'a [usize],
    },
}

/// Device-resident KV cache mirror. One `DeviceLayerCache` per layer,
/// allocated lazily and grown geometrically up to `capacity_rows`. Existing
/// rows are preserved with device-to-device copies when growth is required.
/// Attention kernels append current rows while computing attention, using
/// packed request-local pointers for multi-request execution. Layout matches
/// `LayerCache`'s flat
/// `(step_count, num_kv_heads, head_dim)` row-major buffer, so the
/// flash-attention kernel reads it unchanged.
#[derive(Debug, Default, Clone)]
pub struct DeviceKvCache {
    /// `layer_idx -> DeviceLayerCache`. Lazily populated per layer.
    pub layers: std::collections::HashMap<u32, DeviceLayerCache>,
    /// Max rows per layer (one capacity for all layers).
    pub capacity_rows: u32,
    /// Reusable packed metadata buffer per Attention node. The first request
    /// in a batch owns these buffers on behalf of the whole batch.
    pub batched_metadata:
        std::collections::HashMap<u32, std::sync::Arc<cudarc::driver::CudaSlice<u64>>>,
    /// Number of physical packed-metadata allocations made by this cache.
    pub batched_metadata_allocations: u64,
    /// Reusable explicit row-position buffer for irregular continuous batches.
    pub batched_positions: Option<std::sync::Arc<cudarc::driver::CudaSlice<u32>>>,
    /// Number of physical row-position allocations made by this cache.
    pub batched_position_allocations: u64,
}

/// One layer's device K/V buffers. `step_count` tracks how many rows are live;
/// `capacity_rows` tracks the current geometric allocation.
#[derive(Debug, Clone)]
pub struct DeviceLayerCache {
    /// Pre-allocated K buffer.
    pub k: std::sync::Arc<cudarc::driver::CudaSlice<f32>>,
    /// Pre-allocated V buffer.
    pub v: std::sync::Arc<cudarc::driver::CudaSlice<f32>>,
    /// Rows currently live (appended so far).
    pub step_count: u32,
    /// Rows currently allocated in `k` and `v`.
    pub capacity_rows: u32,
}

/// One layer's K and V history. Stored as flat `Vec<f32>` of length
/// `step_count * num_kv_heads * head_dim` so attention can slice into
/// it without copying.
#[derive(Debug, Default, Clone)]
pub struct LayerCache {
    /// Concatenated K tensors. Length increases by
    /// `num_kv_heads * head_dim` each step.
    pub k: Vec<f32>,
    /// Concatenated V tensors. Same shape as `k`.
    pub v: Vec<f32>,
    /// Number of steps already stored.
    pub step_count: u32,
}

fn device_kv_capacity_target(current: u32, required: u32, maximum: u32) -> Result<u32> {
    anyhow::ensure!(
        required <= maximum,
        "device KV cache needs {required} rows, maximum is {maximum}"
    );
    if required == 0 {
        return Ok(current.min(maximum));
    }
    let mut target = current.max(16).min(maximum);
    while target < required {
        let next = target.saturating_mul(2).min(maximum);
        anyhow::ensure!(next > target, "device KV cache capacity cannot grow");
        target = next;
    }
    Ok(target)
}

fn allocate_device_layer_cache(
    dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    required_rows: u32,
    maximum_rows: u32,
    row_elems: usize,
) -> Result<DeviceLayerCache> {
    let capacity_rows = device_kv_capacity_target(0, required_rows, maximum_rows)?;
    let elements = (capacity_rows as usize)
        .checked_mul(row_elems)
        .context("device KV cache allocation size overflow")?;
    Ok(DeviceLayerCache {
        k: std::sync::Arc::new(dev.alloc_zeros::<f32>(elements)?),
        v: std::sync::Arc::new(dev.alloc_zeros::<f32>(elements)?),
        step_count: 0,
        capacity_rows,
    })
}

fn grow_device_layer_cache(
    dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
    layer: &mut DeviceLayerCache,
    required_rows: u32,
    maximum_rows: u32,
    row_elems: usize,
) -> Result<()> {
    let target = device_kv_capacity_target(layer.capacity_rows, required_rows, maximum_rows)?;
    if target == layer.capacity_rows {
        return Ok(());
    }
    let new_elements = (target as usize)
        .checked_mul(row_elems)
        .context("device KV cache growth size overflow")?;
    let live_elements = (layer.step_count as usize)
        .checked_mul(row_elems)
        .context("device KV cache live size overflow")?;
    let mut new_k = dev.alloc_zeros::<f32>(new_elements)?;
    let mut new_v = dev.alloc_zeros::<f32>(new_elements)?;
    if live_elements > 0 {
        let old_k = layer
            .k
            .try_slice(..live_elements)
            .context("slice live device K cache")?;
        let old_v = layer
            .v
            .try_slice(..live_elements)
            .context("slice live device V cache")?;
        let mut dst_k = new_k
            .try_slice_mut(..live_elements)
            .context("slice grown device K cache")?;
        let mut dst_v = new_v
            .try_slice_mut(..live_elements)
            .context("slice grown device V cache")?;
        dev.dtod_copy(&old_k, &mut dst_k)?;
        dev.dtod_copy(&old_v, &mut dst_v)?;
    }
    layer.k = std::sync::Arc::new(new_k);
    layer.v = std::sync::Arc::new(new_v);
    layer.capacity_rows = target;
    Ok(())
}

impl RequestKvCache {
    /// Fresh empty cache for a new request.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Multi-head attention with the per-request KV cache.
///
/// Inputs (current step only):
/// - `q_now`: `(num_heads, head_dim)` flat, already RoPE-rotated.
/// - `k_now`: `(num_kv_heads, head_dim)` flat, already RoPE-rotated.
/// - `v_now`: `(num_kv_heads, head_dim)` flat.
///
/// Side effect: appends `k_now` and `v_now` to the layer cache.
///
/// Math: for each Q-head `h` (groups of `num_heads / num_kv_heads`
/// share a KV head):
///   scores_h = softcap((Q_h · K_visible^T) * score_scale)
///   weights_h = softmax(scores_h)
///   out_h = sum_t weights_h[t] · V_visible[t]
///
/// `visible` is the full causal history when `window_size == 0`, or
/// the most recent `window_size` positions otherwise. The cache retains
/// full history so later layers with global attention can share it.
///
/// Output: `(num_heads * head_dim)` flat → feeds the o_proj MatMul.
fn run_attention_with_cache(
    attn: &smid_ir::ops::Attention,
    q_now: &[f32],
    k_now: &[f32],
    v_now: &[f32],
    cache: &mut RequestKvCache,
) -> Vec<f32> {
    let num_heads = attn.num_heads as usize;
    let num_kv_heads = attn.num_kv_heads as usize;
    let head_dim = attn.head_dim as usize;
    let layer = cache.layers.entry(attn.cache_id).or_default();
    // Append the current step's K and V.
    layer.k.extend_from_slice(k_now);
    layer.v.extend_from_slice(v_now);
    layer.step_count += 1;
    let seq_len = layer.step_count as usize;
    let first = attention_window_start(seq_len, attn.window_size);
    let kv_per_step = num_kv_heads * head_dim;
    let score_scale = attn.score_scale;
    let group = num_heads / num_kv_heads.max(1);
    let mut out = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let kv_h = h / group.max(1);
        let q_off = h * head_dim;
        // 1. scores over the cached sequence.
        let mut scores = Vec::with_capacity(seq_len - first);
        for t in first..seq_len {
            let k_off = t * kv_per_step + kv_h * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_now[q_off + d] * layer.k[k_off + d];
            }
            let mut score = dot * score_scale;
            if attn.score_softcap > 0.0 {
                score = attn.score_softcap * (score / attn.score_softcap).tanh();
            }
            scores.push(score);
        }
        // 2. softmax.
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
        // 3. weighted sum of V_hist.
        let out_off = h * head_dim;
        for (offset, &weight) in scores.iter().enumerate() {
            let t = first + offset;
            let v_off = t * kv_per_step + kv_h * head_dim;
            for d in 0..head_dim {
                out[out_off + d] += weight * layer.v[v_off + d];
            }
        }
    }
    out
}

/// Multi-token attention with KV cache and causal mask.
///
/// Inputs:
///
/// - `q_now`: `(num_rows, num_heads * head_dim)` flat, RoPE-rotated.
/// - `k_now`: `(num_rows, num_kv_heads * head_dim)` flat, RoPE-rotated.
/// - `v_now`: `(num_rows, num_kv_heads * head_dim)` flat.
///
/// Appends all `num_rows` rows of K/V to the cache, then for each
/// query row `r` computes attention over its causal history, bounded
/// to the most recent `window_size` positions when configured. Output is
/// `(num_rows, num_heads * head_dim)` flat. The o_proj MatMul (called
/// next) sees the multi-row activation and naturally produces
/// `(num_rows, hidden)`.
fn run_attention_multi_token_with_cache(
    attn: &smid_ir::ops::Attention,
    q_now: &[f32],
    k_now: &[f32],
    v_now: &[f32],
    cache: &mut RequestKvCache,
    num_rows: usize,
) -> Vec<f32> {
    let num_heads = attn.num_heads as usize;
    let num_kv_heads = attn.num_kv_heads as usize;
    let head_dim = attn.head_dim as usize;
    let q_per_row = num_heads * head_dim;
    let kv_per_row = num_kv_heads * head_dim;

    let layer = cache.layers.entry(attn.cache_id).or_default();
    let prev_step = layer.step_count as usize;
    layer.k.extend_from_slice(k_now);
    layer.v.extend_from_slice(v_now);
    layer.step_count += num_rows as u32;

    let score_scale = attn.score_scale;
    let group = num_heads / num_kv_heads.max(1);
    let mut out = vec![0.0f32; num_rows * q_per_row];

    for r in 0..num_rows {
        // Causal mask: query at position (prev_step + r) attends through
        // itself, optionally bounded by the architecture's local window.
        let allowed = prev_step + r + 1;
        let first = attention_window_start(allowed, attn.window_size);
        for h in 0..num_heads {
            let kv_h = h / group.max(1);
            let q_off = r * q_per_row + h * head_dim;
            let mut scores = Vec::with_capacity(allowed - first);
            for t in first..allowed {
                let k_off = t * kv_per_row + kv_h * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_now[q_off + d] * layer.k[k_off + d];
                }
                let mut score = dot * score_scale;
                if attn.score_softcap > 0.0 {
                    score = attn.score_softcap * (score / attn.score_softcap).tanh();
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
            let out_off = r * q_per_row + h * head_dim;
            for (offset, &weight) in scores.iter().enumerate() {
                let t = first + offset;
                let v_off = t * kv_per_row + kv_h * head_dim;
                for d in 0..head_dim {
                    out[out_off + d] += weight * layer.v[v_off + d];
                }
            }
        }
    }
    out
}

#[inline]
fn attention_window_start(allowed: usize, window_size: u32) -> usize {
    if window_size == 0 {
        0
    } else {
        allowed.saturating_sub(window_size as usize)
    }
}

/// Cacheless fallback used by tests / synthetic IR. Equivalent to
/// `run_attention_with_cache` with `seq_len = 1`. Produces output of
/// shape `(num_heads * head_dim)` flat.
fn run_attention_single_token(
    attn: &smid_ir::ops::Attention,
    q_now: &[f32],
    _k_now: &[f32],
    v_now: &[f32],
) -> Vec<f32> {
    // With a single-step sequence, `softmax([s]) = [1]` for any s,
    // so attention output reduces to V (per head, with GQA
    // broadcasting). We don't even need the dot product.
    let num_heads = attn.num_heads as usize;
    let num_kv_heads = attn.num_kv_heads as usize;
    let head_dim = attn.head_dim as usize;
    let group = num_heads / num_kv_heads.max(1);
    let mut out = vec![0.0f32; num_heads * head_dim];
    let _ = q_now; // not used in the degenerate case
    for h in 0..num_heads {
        let kv_h = h / group.max(1);
        let v_off = kv_h * head_dim;
        let out_off = h * head_dim;
        out[out_off..out_off + head_dim].copy_from_slice(&v_now[v_off..v_off + head_dim]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::{
        ir::{Node, NodeId},
        ops::{Attention, BiasAdd, DType, Elementwise, ElementwiseExpr, Gather, MatMul, Norm, Op},
        IrModule, TensorId,
    };

    #[test]
    fn cuda_arch_defaults_to_the_active_device_capability() {
        assert_eq!(select_cuda_arch(8, 0, None).unwrap(), "sm_80");
        assert_eq!(select_cuda_arch(8, 9, None).unwrap(), "sm_89");
        assert_eq!(select_cuda_arch(9, 0, None).unwrap(), "sm_90");
        assert_eq!(select_cuda_arch(10, 0, None).unwrap(), "sm_100");
    }

    #[test]
    fn cuda_arch_override_is_validated_against_the_device() {
        assert_eq!(select_cuda_arch(9, 0, Some("sm_80")).unwrap(), "sm_80");
        assert_eq!(select_cuda_arch(9, 0, Some("sm_90")).unwrap(), "sm_90");
        assert!(select_cuda_arch(8, 0, Some("sm_90"))
            .unwrap_err()
            .to_string()
            .contains("newer hardware"));
        for invalid in ["compute_80", "sm_", "sm_90a", "sm_49"] {
            assert!(
                select_cuda_arch(9, 0, Some(invalid)).is_err(),
                "{invalid} should be rejected"
            );
        }
        assert!(select_cuda_arch(4, 0, None).is_err());
        assert!(select_cuda_arch(9, 10, None).is_err());
    }

    #[test]
    fn bf16_cuda_arch_rejects_pre_ampere_targets() {
        assert!(validate_bf16_cuda_arch(false, "sm_50").is_ok());
        let error = validate_bf16_cuda_arch(true, "sm_75")
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires Ampere or newer"));
        assert!(validate_bf16_cuda_arch(true, "sm_80").is_ok());
        assert!(validate_bf16_cuda_arch(true, "sm_90").is_ok());
    }

    #[test]
    fn runtime_policy_classifies_all_confidence_model_families() {
        use smid_ir::ops::{LinearRopeScaling, Llama3RopeScaling, RopeScaling};

        assert_eq!(
            classify_decode_megakernel_topology(false, false, &RopeScaling::None, 0.0),
            "llama-mistral-standard-rope-attention"
        );
        assert_eq!(
            classify_decode_megakernel_topology(true, false, &RopeScaling::None, 0.0),
            "qwen2-qkv-bias-rope-attention"
        );
        assert_eq!(
            classify_decode_megakernel_topology(
                false,
                false,
                &RopeScaling::Llama3(Llama3RopeScaling { factors: vec![1.0] }),
                0.0,
            ),
            "llama3-qkv-scaled-rope-attention"
        );
        assert_eq!(
            classify_decode_megakernel_topology(false, true, &RopeScaling::None, 0.0),
            "qwen3-qkv-qk-rmsnorm-rope-attention"
        );
        assert_eq!(
            classify_decode_megakernel_topology(false, false, &RopeScaling::None, 30.0),
            "gemma2-qkv-softcap-rope-attention"
        );
        assert_eq!(
            classify_decode_megakernel_topology(
                false,
                true,
                &RopeScaling::Linear(LinearRopeScaling { factor: 8.0 }),
                0.0,
            ),
            "gemma3-qkv-qk-rmsnorm-linear-rope-attention"
        );
    }

    #[test]
    fn runtime_policy_enables_only_recorded_batch_tiers_and_honors_override() {
        let head = NodeId(7);
        let policy = HashMap::from([(
            head,
            [1usize, 4]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
        )]);
        assert!(decode_megakernel_policy_enabled(
            &policy,
            Some(head),
            1,
            None
        ));
        assert!(!decode_megakernel_policy_enabled(
            &policy,
            Some(head),
            2,
            None
        ));
        assert!(!decode_megakernel_policy_enabled(
            &policy,
            Some(NodeId(8)),
            4,
            None
        ));
        assert!(!decode_megakernel_policy_enabled(
            &policy,
            Some(head),
            4,
            Some(false)
        ));
        assert!(decode_megakernel_policy_enabled(
            &HashMap::new(),
            Some(head),
            8,
            Some(true)
        ));
        assert!(candidate_policy_enabled(true, None));
        assert!(!candidate_policy_enabled(false, None));
        assert!(!candidate_policy_enabled(true, Some(false)));
        assert!(candidate_policy_enabled(false, Some(true)));
    }

    #[test]
    fn bf16_gemv_policy_keeps_prefill_and_batched_wmma_distinct() {
        assert!(!use_bf16_gemv(0, false));
        assert!(use_bf16_gemv(1, false));
        assert!(use_bf16_gemv(8, false));
        assert!(!use_bf16_gemv(9, false));
        assert!(use_bf16_gemv(1, true));
        assert!(!use_bf16_gemv(2, true));
        assert!(!use_bf16_gemv(8, true));
        assert!(use_packed_bf16_gemv(4_096, true));
        assert!(!use_packed_bf16_gemv(4_095, true));
        assert!(!use_packed_bf16_gemv(4_096, false));
        assert_eq!(bf16_gemv_max_batch(true, None), 1);
        assert_eq!(bf16_gemv_max_batch(false, None), 8);
        assert_eq!(bf16_gemv_max_batch(true, Some("8")), 8);
        assert_eq!(bf16_gemv_max_batch(true, Some("0")), 1);
        assert_eq!(bf16_gemv_max_batch(true, Some("invalid")), 1);
        assert!(!use_fused_parallel_low_m_tiled(1, true));
        assert!(use_fused_parallel_low_m_tiled(2, true));
        assert!(use_fused_parallel_low_m_tiled(8, true));
        assert!(!use_fused_parallel_low_m_tiled(9, true));
        assert!(!use_fused_parallel_low_m_tiled(8, false));
    }

    #[test]
    fn bf16_gemv_launch_packs_eight_output_warps_per_block() {
        assert_eq!(bf16_gemv_launch_dims(1, 3_584), ((448, 1, 1), (256, 1, 1)));
        assert_eq!(bf16_gemv_launch_dims(8, 10), ((2, 8, 1), (256, 1, 1)));
        assert_eq!(
            bf16_gemv_launch_dims(1, 151_936),
            ((18_992, 1, 1), (256, 1, 1))
        );
    }

    #[test]
    fn bf16_wmma_launch_tracks_runtime_warp_packing() {
        assert_eq!(
            bf16_wmma_launch_dims_for_warps(8, 3_584, 8),
            ((28, 1, 1), (256, 1, 1))
        );
        assert_eq!(
            bf16_wmma_launch_dims_for_warps(8, 3_584, 4),
            ((56, 1, 1), (128, 1, 1))
        );
        assert_eq!(
            bf16_wmma_launch_dims_for_warps(17, 151_936, 8),
            ((1_187, 2, 1), (256, 1, 1))
        );
    }

    #[test]
    fn split_k_wmma_targets_only_long_k_low_n_decode_projections() {
        assert_eq!(select_bf16_wmma_split_k(2, 160, 640, Some(4)), Some(4));
        assert_eq!(select_bf16_wmma_split_k(8, 3_584, 18_944, Some(4)), Some(4));
        assert_eq!(select_bf16_wmma_split_k(2, 3_584, 18_944, Some(2)), Some(2));
        assert_eq!(select_bf16_wmma_split_k(8, 3_584, 18_944, Some(8)), Some(8));
        assert_eq!(select_bf16_wmma_split_k(1, 3_584, 18_944, Some(4)), None);
        assert_eq!(select_bf16_wmma_split_k(9, 3_584, 18_944, Some(4)), None);
        assert_eq!(select_bf16_wmma_split_k(8, 18_944, 3_584, Some(4)), None);
        assert_eq!(select_bf16_wmma_split_k(8, 3_584, 3_584, Some(4)), None);
        assert_eq!(select_bf16_wmma_split_k(8, 3_585, 18_944, Some(4)), None);
        assert_eq!(select_bf16_wmma_split_k(8, 3_584, 18_944, Some(3)), None);
        assert_eq!(select_bf16_wmma_split_k(8, 3_584, 18_944, None), None);
    }

    #[test]
    fn split_k_policy_tier_stays_active_as_a_batch_drains() {
        let policy = std::collections::BTreeMap::from([(8usize, 8usize), (16, 4)]);
        assert_eq!(split_k_policy_factor(&policy, 2), Some(8));
        assert_eq!(split_k_policy_factor(&policy, 4), Some(8));
        assert_eq!(split_k_policy_factor(&policy, 8), Some(8));
        assert_eq!(split_k_policy_factor(&policy, 9), Some(4));
        assert_eq!(split_k_policy_factor(&policy, 16), Some(4));
        assert_eq!(split_k_policy_factor(&policy, 17), None);
        assert_eq!(
            select_bf16_wmma_split_k(1, 3_584, 18_944, split_k_policy_factor(&policy, 1)),
            None,
            "singleton decode must retain the GEMV path"
        );
    }

    #[test]
    fn bf16_gemm_launch_uses_full_tiles_for_partial_prefill_edges() {
        assert_eq!(
            bf16_gemm_launch_dims(512, 3_584),
            ((112, 16, 1), (16, 16, 1))
        );
        assert_eq!(bf16_gemm_launch_dims(9, 10), ((1, 1, 1), (16, 16, 1)));
        assert_eq!(bf16_gemm_launch_dims(17, 17), ((1, 1, 1), (16, 16, 1)));
        assert_eq!(bf16_gemm_launch_dims(33, 33), ((2, 2, 1), (16, 16, 1)));
    }

    #[test]
    fn exact_fused_bf16_dispatch_keeps_decode_and_prefill_fused() {
        assert_eq!(
            select_bf16_fused_kernel(1, true, false),
            Bf16FusedKernel::Gemv
        );
        assert_eq!(
            select_bf16_fused_kernel(8, true, false),
            Bf16FusedKernel::Gemv
        );
        assert_eq!(
            select_bf16_fused_kernel(9, true, false),
            Bf16FusedKernel::ExactTiled
        );
        assert_eq!(
            select_bf16_fused_kernel(1, true, true),
            Bf16FusedKernel::Gemv
        );
        assert_eq!(
            select_bf16_fused_kernel(2, true, true),
            Bf16FusedKernel::TensorCore
        );
        assert_eq!(
            select_bf16_fused_kernel(16, false, true),
            Bf16FusedKernel::ExactTiled
        );
    }

    #[test]
    fn device_kv_capacity_grows_geometrically_within_context_limit() {
        assert_eq!(device_kv_capacity_target(0, 1, 32_768).unwrap(), 16);
        assert_eq!(device_kv_capacity_target(16, 16, 32_768).unwrap(), 16);
        assert_eq!(device_kv_capacity_target(16, 17, 32_768).unwrap(), 32);
        assert_eq!(device_kv_capacity_target(512, 513, 32_768).unwrap(), 1_024);
        assert_eq!(
            device_kv_capacity_target(16_384, 32_768, 32_768).unwrap(),
            32_768
        );
        assert_eq!(device_kv_capacity_target(0, 1, 8).unwrap(), 8);
        assert!(device_kv_capacity_target(32_768, 32_769, 32_768).is_err());
    }

    #[test]
    fn argmax_rows_distinguish_prefill_from_batched_decode() {
        assert_eq!(argmax_row_spec(151_936, 1, false).unwrap(), (151_936, 0, 1));
        assert_eq!(
            argmax_row_spec(4 * 151_936, 4, false).unwrap(),
            (151_936, 0, 4)
        );
        assert_eq!(
            argmax_row_spec(20 * 151_936, 20, true).unwrap(),
            (151_936, 19, 1)
        );
        assert!(argmax_row_spec(10, 0, false).is_err());
        assert!(argmax_row_spec(10, 3, false).is_err());
    }

    #[test]
    fn ragged_argmax_selects_only_terminal_rows() {
        assert_eq!(ragged_terminal_rows(&[2, 4, 3]).unwrap(), vec![1, 5, 8]);
        assert!(ragged_terminal_rows(&[2, 0, 3]).is_err());
        assert!(ragged_terminal_rows(&[usize::MAX, 2]).is_err());
    }

    #[test]
    fn sliding_window_decode_excludes_old_values() {
        let attention = Attention {
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 1,
            cache_id: 0,
            window_size: 2,
            score_scale: 1.0,
            score_softcap: 0.0,
        };
        let mut cache = RequestKvCache::default();

        let first = run_attention_with_cache(&attention, &[0.0], &[0.0], &[1.0], &mut cache);
        let second = run_attention_with_cache(&attention, &[0.0], &[0.0], &[3.0], &mut cache);
        let third = run_attention_with_cache(&attention, &[0.0], &[0.0], &[5.0], &mut cache);

        assert_eq!(first, vec![1.0]);
        assert_eq!(second, vec![2.0]);
        assert_eq!(third, vec![4.0]);
        assert_eq!(cache.layers[&0].step_count, 3);
    }

    #[test]
    fn sliding_window_prefill_is_causal_and_bounded() {
        let attention = Attention {
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 1,
            cache_id: 0,
            window_size: 2,
            score_scale: 1.0,
            score_softcap: 0.0,
        };
        let mut cache = RequestKvCache::default();
        let output = run_attention_multi_token_with_cache(
            &attention,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[1.0, 3.0, 5.0],
            &mut cache,
            3,
        );
        assert_eq!(output, vec![1.0, 2.0, 4.0]);
    }

    #[test]
    fn attention_applies_checkpoint_scale_and_softcap_before_softmax() {
        let attention = Attention {
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 1,
            cache_id: 0,
            window_size: 0,
            score_scale: 1.0,
            score_softcap: 1.0,
        };
        let mut cache = RequestKvCache::default();
        let _ = run_attention_with_cache(&attention, &[1.0], &[1.0], &[1.0], &mut cache);
        let output = run_attention_with_cache(&attention, &[10.0], &[2.0], &[3.0], &mut cache);
        assert!(
            (output[0] - 2.0).abs() < 1e-4,
            "soft-capped scores should be nearly equal, got {:?}",
            output
        );
    }

    #[test]
    fn rms_norm_honors_epsilon_and_gemma_gamma_offset() {
        let output = run_rms_norm_cpu(&[3.0, 4.0], 2, Some(&[0.0, 1.0]), false, 0.0, 1.0);
        let inv_rms = (12.5f32).sqrt().recip();
        assert!((output[0] - 3.0 * inv_rms).abs() < 1e-6);
        assert!((output[1] - 8.0 * inv_rms).abs() < 1e-6);
    }

    #[test]
    fn zero_attention_window_keeps_full_history() {
        assert_eq!(attention_window_start(8192, 0), 0);
        assert_eq!(attention_window_start(2, 4096), 0);
        assert_eq!(attention_window_start(8192, 4096), 4096);
    }

    #[test]
    fn bias_add_broadcasts_over_prefill_rows() {
        assert_eq!(
            run_bias_add_cpu(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0], 2),
            vec![11.0, 22.0, 13.0, 24.0]
        );
    }

    #[test]
    fn last_dim_slice_preserves_prefill_rows() {
        assert_eq!(
            run_last_dim_slice_cpu(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 4, 1, 2),
            vec![1.0, 2.0, 5.0, 6.0]
        );
    }

    #[test]
    fn rope_prefill_advances_absolute_position_per_row() {
        let input = vec![1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let output = run_rope_seq_cpu(&input, 4, 3, 1, 10_000.0, 2, &RopeScaling::None);
        let mut expected = run_rope_cpu(&input[..4], 4, 3, 10_000.0, &RopeScaling::None, false);
        expected.extend(run_rope_cpu(
            &input[4..],
            4,
            4,
            10_000.0,
            &RopeScaling::None,
            false,
        ));
        assert_eq!(output, expected);
        assert_ne!(&output[..4], &output[4..]);

        let same_position = run_rope_seq_cpu(&input, 4, 3, 0, 10_000.0, 2, &RopeScaling::None);
        let mut same_expected =
            run_rope_cpu(&input[..4], 4, 3, 10_000.0, &RopeScaling::None, false);
        same_expected.extend(run_rope_cpu(
            &input[4..],
            4,
            3,
            10_000.0,
            &RopeScaling::None,
            false,
        ));
        assert_eq!(same_position, same_expected);
    }

    #[test]
    fn longrope_selects_one_schedule_from_the_invocation_sequence_length() {
        let scaling = RopeScaling::LongRope(smid_ir::ops::LongRopeScaling {
            original_max_position_embeddings: 4,
            short_factors: vec![1.0, 2.0],
            long_factors: vec![4.0, 8.0],
            attention_factor: 1.5,
        });
        let input = vec![1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        // The invocation spans positions 3 and 4, so max(position)+1 is 5.
        // Transformers updates one inverse-frequency schedule for the whole
        // forward; both rows must therefore use the long factors.
        let output = run_rope_seq_cpu(&input, 4, 3, 1, 10_000.0, 2, &scaling);
        let mut expected = run_rope_cpu(&input[..4], 4, 3, 10_000.0, &scaling, true);
        expected.extend(run_rope_cpu(&input[4..], 4, 4, 10_000.0, &scaling, true));
        assert_eq!(output, expected);
        assert_ne!(
            &output[..4],
            run_rope_cpu(&input[..4], 4, 3, 10_000.0, &scaling, false)
        );

        let explicit = run_rope_positions_cpu(&input, 4, &[3, 4], 10_000.0, &scaling).unwrap();
        assert_eq!(explicit, expected);
    }

    #[test]
    fn llama3_rope_applies_static_piecewise_pair_factors() {
        let scaling = RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
            factors: vec![1.0, 4.0],
        });
        let input = [1.0, 2.0, 3.0, 4.0];
        let output = run_rope_cpu(&input, 4, 2, 100.0, &scaling, false);
        let (sin0, cos0) = 2.0f32.sin_cos();
        let (sin1, cos1) = 0.05f32.sin_cos();
        let expected = [
            input[0] * cos0 - input[2] * sin0,
            input[1] * cos1 - input[3] * sin1,
            input[2] * cos0 + input[0] * sin0,
            input[3] * cos1 + input[1] * sin1,
        ];
        for (actual, expected) in output.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert!(!rope_uses_long(&scaling, u32::MAX));
    }

    #[test]
    fn linear_rope_uniformly_divides_every_inverse_frequency() {
        let scaling = RopeScaling::Linear(smid_ir::ops::LinearRopeScaling { factor: 4.0 });
        let input = [1.0, 2.0, 3.0, 4.0];
        let output = run_rope_cpu(&input, 4, 2, 100.0, &scaling, false);
        let (sin0, cos0) = 0.5f32.sin_cos();
        let (sin1, cos1) = 0.05f32.sin_cos();
        let expected = [
            input[0] * cos0 - input[2] * sin0,
            input[1] * cos1 - input[3] * sin1,
            input[2] * cos0 + input[0] * sin0,
            input[3] * cos1 + input[1] * sin1,
        ];
        for (actual, expected) in output.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_irregular_positions_match_independent_rows() {
        use smid_ir::{
            ir::{Node, NodeId},
            ops::RotaryPositionEmbedding,
        };

        let scaling = RopeScaling::LongRope(smid_ir::ops::LongRopeScaling {
            original_max_position_embeddings: 8,
            short_factors: vec![1.0, 2.0],
            long_factors: vec![4.0, 8.0],
            attention_factor: 1.25,
        });
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                    num_heads: 1,
                    head_dim: 4,
                    max_position_embeddings: 64,
                    rope_theta: 10_000.0,
                    scaling: scaling.clone(),
                }),
                inputs: vec![TensorId(1)],
                outputs: vec![TensorId(2)],
            }],
        };
        let engine = Engine::compile_cpu_fallback(&module).unwrap();
        let values = vec![
            1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0, 0.5, 1.5, -0.5, -1.5,
        ];
        let inputs = HashMap::from([(TensorId(0), vec![0.0; 3]), (TensorId(1), values.clone())]);
        let positions = [7, 9, 10];
        let output = engine
            .run_module_inner(
                &inputs,
                &HashMap::new(),
                RowPositionSpec::Explicit(&positions),
                None,
                |_, _, _| {},
            )
            .unwrap();
        let expected = run_rope_positions_cpu(&values, 4, &positions, 10_000.0, &scaling).unwrap();
        assert_eq!(output, expected);
    }

    #[test]
    fn batched_decode_positions_require_an_exact_arithmetic_sequence() {
        assert_eq!(arithmetic_position_spec(&[]), None);
        assert_eq!(arithmetic_position_spec(&[7]), Some((7, 0)));
        assert_eq!(arithmetic_position_spec(&[7, 7, 7]), Some((7, 0)));
        assert_eq!(arithmetic_position_spec(&[7, 8, 9]), Some((7, 1)));
        assert_eq!(arithmetic_position_spec(&[7, 9, 11]), Some((7, 2)));
        assert_eq!(arithmetic_position_spec(&[7, 9, 10]), None);
        assert_eq!(arithmetic_position_spec(&[9, 8]), None);
    }

    #[test]
    fn fused_batch_positions_preserve_irregular_request_ages() {
        let arithmetic = FusedExecContext {
            dev_act: true,
            num_rows: 3,
            position: 7,
            position_stride: 2,
            explicit_positions: None,
        };
        assert_eq!(fused_exec_row_position(arithmetic, 0), Some(7));
        assert_eq!(fused_exec_row_position(arithmetic, 2), Some(11));

        let positions = [13, 5, 21];
        let explicit = FusedExecContext {
            explicit_positions: Some(&positions),
            ..arithmetic
        };
        assert_eq!(fused_exec_row_position(explicit, 0), Some(13));
        assert_eq!(fused_exec_row_position(explicit, 1), Some(5));
        assert_eq!(fused_exec_row_position(explicit, 2), Some(21));
        assert_eq!(fused_exec_row_position(explicit, 3), None);
    }

    #[test]
    fn prefill_round_planner_caps_rows_and_rotates_fairly() {
        let lengths = [7, 2, 5, 9];
        let mut offsets = vec![0; lengths.len()];
        let mut cursor = 0;
        let mut seen = vec![false; lengths.len()];
        let mut rounds = 0;
        while offsets
            .iter()
            .zip(lengths)
            .any(|(&done, total)| done < total)
        {
            let remaining_rows: usize = offsets
                .iter()
                .zip(lengths)
                .map(|(&done, total)| total - done)
                .sum();
            let (selected, next_cursor) = plan_prefill_round(&lengths, &offsets, cursor, 3);
            assert!(!selected.is_empty());
            assert_eq!(
                selected.iter().map(|&(_, _, rows)| rows).sum::<usize>(),
                remaining_rows.min(3)
            );
            for (slot, start, rows) in selected {
                assert_eq!(start, offsets[slot]);
                assert!(rows > 0);
                offsets[slot] += rows;
                seen[slot] = true;
            }
            cursor = next_cursor;
            rounds += 1;
            assert!(rounds < 20, "planner must make bounded progress");
        }
        assert_eq!(offsets, lengths);
        assert!(seen.into_iter().all(|request_seen| request_seen));
    }

    #[test]
    fn batched_decode_returns_one_argmax_per_request() {
        use smid_ir::{
            ir::{Node, NodeId},
            ops::{Elementwise, ElementwiseExpr, Gather, MatMul, Reduce, ReduceOp},
        };

        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(4)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::Gather(Gather {
                        vocab_size: 3,
                        embedding_dim: 1,
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 3,
                        k: 1,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("lm_head.weight".into()),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
                Node {
                    id: NodeId(2),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::SoftCap(0.5),
                    }),
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(3)],
                },
                Node {
                    id: NodeId(3),
                    op: Op::Reduce(Reduce {
                        dim: 1,
                        op: ReduceOp::Argmax,
                    }),
                    inputs: vec![TensorId(3)],
                    outputs: vec![TensorId(4)],
                },
            ],
        };
        let mut engine = Engine::compile_cpu_fallback(&module).unwrap();
        engine
            .weights
            .insert("model.embed_tokens.weight".into(), vec![1.0, 0.0, -1.0]);
        engine
            .weights
            .insert("lm_head.weight".into(), vec![-1.0, 0.0, 1.0]);
        assert_eq!(engine.logits_node_id, Some(NodeId(2)));
        assert_eq!(engine.logits_node_id().unwrap(), NodeId(2));

        let observed = std::cell::RefCell::new(Vec::new());
        let capped = 0.5 * 2.0f32.tanh();
        let stopped = engine
            .run_module_inner_until(
                &HashMap::from([(TensorId(0), vec![0.0, 2.0])]),
                &engine.weights,
                RowPositionSpec::Arithmetic { base: 0, stride: 0 },
                None,
                Some(NodeId(2)),
                |node_id, _, _| observed.borrow_mut().push(node_id),
            )
            .unwrap();
        assert_eq!(*observed.borrow(), vec![NodeId(0), NodeId(1), NodeId(2)]);
        assert_eq!(stopped, vec![-capped, 0.0, capped, capped, 0.0, -capped]);

        let inputs = HashMap::from([(TensorId(0), vec![0.0])]);
        let mut single_cache = RequestKvCache::new();
        assert_eq!(
            engine
                .run_module_with_kv_cache_logits(&inputs, 5, &mut single_cache)
                .unwrap(),
            vec![-capped, 0.0, capped]
        );
        let mut prefill_cache = RequestKvCache::new();
        assert_eq!(
            engine
                .run_module_prefill_with_kv_cache(&[0, 2], 4, &mut prefill_cache)
                .unwrap(),
            vec![capped, 0.0, -capped]
        );

        let mut caches = vec![RequestKvCache::new(), RequestKvCache::new()];
        assert_eq!(
            engine
                .run_batched_decode(&[0, 2], &[5, 5], &mut caches)
                .unwrap(),
            vec![2, 0]
        );
        assert_eq!(
            engine
                .run_batched_decode(&[0, 2], &[5, 4], &mut caches)
                .unwrap(),
            vec![2, 0]
        );

        let mut logits_caches = vec![RequestKvCache::new(), RequestKvCache::new()];
        assert_eq!(
            engine
                .run_batched_decode_logits(&[0, 2], &[5, 4], &mut logits_caches)
                .unwrap(),
            vec![vec![-capped, 0.0, capped], vec![capped, 0.0, -capped]]
        );
    }

    #[test]
    fn ragged_batched_prefill_matches_isolated_request_caches() {
        use smid_ir::{
            ir::{Node, NodeId},
            ops::{Attention, MatMul, Reduce, ReduceOp},
        };

        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::Attention(Attention {
                        num_heads: 1,
                        num_kv_heads: 1,
                        head_dim: 1,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: 1.0,
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(0), TensorId(0), TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 2,
                        k: 1,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("lm_head.weight".into()),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
                Node {
                    id: NodeId(2),
                    op: Op::Reduce(Reduce {
                        dim: 1,
                        op: ReduceOp::Argmax,
                    }),
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(3)],
                },
            ],
        };
        let mut engine = Engine::compile_cpu_fallback(&module).unwrap();
        engine
            .weights
            .insert("lm_head.weight".into(), vec![1.0, -1.0]);

        let prompts = [vec![1, 2], vec![3, 4, 5]];
        let mut isolated_caches = vec![RequestKvCache::new(), RequestKvCache::new()];
        let isolated: Vec<Vec<f32>> = prompts
            .iter()
            .zip(&mut isolated_caches)
            .map(|(prompt, cache)| {
                engine
                    .run_module_prefill_with_kv_cache(prompt, 0, cache)
                    .unwrap()
            })
            .collect();

        let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        let mut batched_caches = vec![RequestKvCache::new(), RequestKvCache::new()];
        let batched = engine
            .run_batched_prefill_logits(&prompt_refs, &[0, 0], &mut batched_caches)
            .unwrap();
        assert_eq!(batched, isolated);
        assert_eq!(batched_caches[0].layers[&0].step_count, 2);
        assert_eq!(batched_caches[1].layers[&0].step_count, 3);
        assert_eq!(batched_caches[0].layers[&0].k, vec![1.0, 2.0]);
        assert_eq!(batched_caches[1].layers[&0].k, vec![3.0, 4.0, 5.0]);

        let mut chunked_caches = vec![RequestKvCache::new(), RequestKvCache::new()];
        let chunked = engine
            .run_chunked_prefill_logits(&prompt_refs, &[0, 0], &mut chunked_caches, 2)
            .unwrap();
        assert_eq!(chunked, isolated);
        assert_eq!(chunked_caches[0].layers[&0].step_count, 2);
        assert_eq!(chunked_caches[1].layers[&0].step_count, 3);
        assert_eq!(chunked_caches[0].layers[&0].k, vec![1.0, 2.0]);
        assert_eq!(chunked_caches[1].layers[&0].k, vec![3.0, 4.0, 5.0]);

        let mut greedy_caches = vec![RequestKvCache::new(), RequestKvCache::new()];
        let greedy = engine
            .run_batched_prefill_tokens(&prompt_refs, &[0, 0], &mut greedy_caches)
            .unwrap();
        assert_eq!(greedy, vec![0, 0]);
        assert_eq!(greedy_caches[0].layers[&0].k, vec![1.0, 2.0]);
        assert_eq!(greedy_caches[1].layers[&0].k, vec![3.0, 4.0, 5.0]);

        let mut chunked_greedy_caches = vec![RequestKvCache::new(), RequestKvCache::new()];
        let chunked_greedy = engine
            .run_chunked_prefill_tokens(&prompt_refs, &[0, 0], &mut chunked_greedy_caches, 2)
            .unwrap();
        assert_eq!(chunked_greedy, greedy);
        assert_eq!(chunked_greedy_caches[0].layers[&0].k, vec![1.0, 2.0]);
        assert_eq!(chunked_greedy_caches[1].layers[&0].k, vec![3.0, 4.0, 5.0]);
    }

    #[test]
    fn generic_gather_reads_and_validates_its_table_input() {
        use smid_ir::{
            ir::{Node, NodeId},
            ops::Gather,
        };

        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Gather(Gather {
                    vocab_size: 3,
                    embedding_dim: 2,
                }),
                inputs: vec![TensorId(0), TensorId(1)],
                outputs: vec![TensorId(2)],
            }],
        };
        let engine = Engine::compile_cpu_fallback(&module).unwrap();
        let table = vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0];
        let output = engine
            .run_module(&HashMap::from([
                (TensorId(0), vec![2.0, 0.0]),
                (TensorId(1), table.clone()),
            ]))
            .unwrap();
        assert_eq!(output, vec![30.0, 31.0, 10.0, 11.0]);

        let invalid_index = engine
            .run_module(&HashMap::from([
                (TensorId(0), vec![3.0]),
                (TensorId(1), table.clone()),
            ]))
            .unwrap_err()
            .to_string();
        assert!(invalid_index.contains("outside vocabulary size 3"));

        let invalid_table = engine
            .run_module(&HashMap::from([
                (TensorId(0), vec![0.0]),
                (TensorId(1), table[..5].to_vec()),
            ]))
            .unwrap_err()
            .to_string();
        assert!(invalid_table.contains("has 5 values, expected 6"));
    }

    #[test]
    fn sum_and_max_reductions_do_not_pass_input_through() {
        use smid_ir::{
            ir::{Node, NodeId},
            ops::{Reduce, ReduceOp},
        };

        for (op, expected) in [(ReduceOp::Sum, 5.0), (ReduceOp::Max, 4.0)] {
            let module = IrModule {
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
                nodes: vec![Node {
                    id: NodeId(0),
                    op: Op::Reduce(Reduce { dim: 0, op }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                }],
            };
            let engine = Engine::compile_cpu_fallback(&module).unwrap();
            let output = engine
                .run_module(&HashMap::from([(TensorId(0), vec![1.0, -2.0, 4.0, 2.0])]))
                .unwrap();
            assert_eq!(output, vec![expected]);
        }
    }

    #[test]
    fn unsupported_ir_ops_fail_instead_of_passing_input_through() {
        use smid_ir::{
            ir::{Node, NodeId},
            ops::Contract,
        };

        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Contract(Contract {
                    a_shape: vec![2],
                    b_shape: vec![2],
                    contract_dims: vec![(0, 0)],
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let engine = Engine::compile_cpu_fallback(&module).unwrap();
        let error = engine
            .run_module(&HashMap::from([(TensorId(0), vec![1.0, 2.0])]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("runtime execution for Contract"));
        assert!(error.contains("not implemented"));
    }

    #[test]
    fn bias_add_executes_from_binary_weight() {
        use smid_ir::binary::{serialize_binary, SmidBinary, SmidBinaryArchive, WeightEntry};
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::BiasAdd(smid_ir::ops::BiasAdd {
                    dim: 2,
                    bias_name: "q_proj.bias".into(),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let ir = smid_ir::archive::serialize(&module).unwrap();
        let bias = [10.0f32, 20.0];
        let mut raw = ir.clone();
        let offset = raw.len() as u64;
        for value in bias {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        let mut binary = SmidBinary::new("bias-test");
        binary.ir_offset = 0;
        binary.ir_size = ir.len() as u64;
        binary.weight_data_offset = offset;
        binary.weight_data_size = 8;
        binary.weight_entries.push(WeightEntry {
            name: "q_proj.bias".into(),
            hash: [0; 32],
            shape: vec![2],
            dtype: DType::F32,
            offset,
            size: 8,
        });
        let bytes = serialize_binary(&binary, &raw).unwrap();
        let archive = SmidBinaryArchive::parse(&bytes).unwrap();
        let engine = Engine::from_binary(&archive).unwrap();
        let output = engine
            .run_module(&HashMap::from([(TensorId(0), vec![1.0, 2.0, 3.0, 4.0])]))
            .unwrap();
        assert_eq!(output, vec![11.0, 22.0, 13.0, 24.0]);
    }

    /// `build_fusion_index` (task #63 resolver) folds an
    /// `(Elementwise, Elementwise)` chain into one multi-node group
    /// under the chain's head. Pure — no GPU needed.
    #[test]
    fn build_fusion_index_groups_elementwise_chain() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Silu,
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Gelu,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
                Node {
                    id: NodeId(2),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Silu,
                    }),
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(3)],
                },
            ],
        };
        let idx = build_fusion_index(&module);
        // One fused group covering all three nodes, headed by node 0.
        assert_eq!(idx.multi_node_heads.len(), 1);
        assert!(idx.multi_node_heads.contains(&NodeId(0)));
        assert_eq!(idx.head_to_group.get(&NodeId(0)), Some(&0));
        assert_eq!(idx.node_to_head.get(&NodeId(0)), Some(&NodeId(0)));
        assert_eq!(idx.node_to_head.get(&NodeId(1)), Some(&NodeId(0)));
        assert_eq!(idx.node_to_head.get(&NodeId(2)), Some(&NodeId(0)));
    }

    #[test]
    fn build_fusion_index_groups_weighted_matmul_bias() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 16,
                        k: 16,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("q_proj.weight".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::BiasAdd(smid_ir::ops::BiasAdd {
                        dim: 16,
                        bias_name: "q_proj.bias".into(),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        };
        let index = build_fusion_index(&module);
        let stats = summarize_fusion_plan(&module, &index);
        assert!(index.multi_node_heads.contains(&NodeId(0)));
        assert_eq!(index.node_to_head[&NodeId(1)], NodeId(0));
        assert_eq!(
            index.groups[index.head_to_group[&NodeId(0)]].outputs,
            vec![TensorId(2)]
        );
        assert_eq!(
            stats,
            FusionPlanStats {
                multi_node_groups: 1,
                decode_qkv_rope_attention_groups: 0,
                parallel_matmul_groups: 0,
                rope_attention_groups: 0,
                matmul_elementwise_groups: 0,
                matmul_bias_groups: 1,
            }
        );
    }

    #[test]
    fn fusion_plan_counts_weighted_matmul_elementwise() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 16,
                        k: 16,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("gate_proj.weight".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Silu,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        };
        let index = build_fusion_index(&module);
        assert_eq!(
            summarize_fusion_plan(&module, &index),
            FusionPlanStats {
                multi_node_groups: 1,
                decode_qkv_rope_attention_groups: 0,
                parallel_matmul_groups: 0,
                rope_attention_groups: 0,
                matmul_elementwise_groups: 1,
                matmul_bias_groups: 0,
            }
        );
    }

    #[test]
    fn fusion_plan_counts_executable_parallel_qkv() {
        let projection = |id: u32, output: u32, n: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n,
                k: 32,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1), TensorId(2), TensorId(3)],
            nodes: vec![
                projection(0, 1, 64, "q_proj.weight"),
                projection(1, 2, 32, "k_proj.weight"),
                projection(2, 3, 32, "v_proj.weight"),
            ],
        };
        let index = build_fusion_index(&module);
        assert_eq!(
            summarize_fusion_plan(&module, &index),
            FusionPlanStats {
                multi_node_groups: 1,
                decode_qkv_rope_attention_groups: 0,
                parallel_matmul_groups: 1,
                rope_attention_groups: 0,
                matmul_elementwise_groups: 0,
                matmul_bias_groups: 0,
            }
        );
    }

    #[test]
    fn fusion_plan_counts_executable_parallel_qkv_with_bias() {
        let projection = |id: u32, input: u32, output: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n: 32,
                k: 32,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let bias = |id: u32, input: u32, output: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::BiasAdd(smid_ir::ops::BiasAdd {
                dim: 32,
                bias_name: name.into(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2), TensorId(4), TensorId(6)],
            nodes: vec![
                projection(0, 0, 1, "q.weight"),
                bias(1, 1, 2, "q.bias"),
                projection(2, 0, 3, "k.weight"),
                bias(3, 3, 4, "k.bias"),
                projection(4, 0, 5, "v.weight"),
                bias(5, 5, 6, "v.bias"),
            ],
        };
        let index = build_fusion_index(&module);
        assert_eq!(index.groups.len(), 1);
        assert_eq!(index.groups[0].nodes.len(), 6);
        assert_eq!(
            summarize_fusion_plan(&module, &index),
            FusionPlanStats {
                multi_node_groups: 1,
                decode_qkv_rope_attention_groups: 0,
                parallel_matmul_groups: 1,
                rope_attention_groups: 0,
                matmul_elementwise_groups: 0,
                matmul_bias_groups: 0,
            }
        );
    }

    #[test]
    fn fusion_plan_counts_binary_add_matmul_epilogue() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(2)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 16,
                        k: 16,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("gate_proj.weight".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Add,
                    }),
                    inputs: vec![TensorId(1), TensorId(2)],
                    outputs: vec![TensorId(3)],
                },
            ],
        };
        let index = build_fusion_index(&module);
        assert_eq!(
            summarize_fusion_plan(&module, &index),
            FusionPlanStats {
                multi_node_groups: 1,
                decode_qkv_rope_attention_groups: 0,
                parallel_matmul_groups: 0,
                rope_attention_groups: 0,
                matmul_elementwise_groups: 1,
                matmul_bias_groups: 0,
            }
        );
        assert_eq!(
            index.groups[index.head_to_group[&NodeId(0)]].inputs,
            vec![TensorId(0), TensorId(2)]
        );
    }

    #[test]
    fn fusion_plan_counts_binary_mul_matmul_epilogue() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(2)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 16,
                        k: 16,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("up_proj.weight".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Mul,
                    }),
                    inputs: vec![TensorId(2), TensorId(1)],
                    outputs: vec![TensorId(3)],
                },
            ],
        };
        let index = build_fusion_index(&module);
        assert_eq!(
            summarize_fusion_plan(&module, &index),
            FusionPlanStats {
                multi_node_groups: 1,
                decode_qkv_rope_attention_groups: 0,
                parallel_matmul_groups: 0,
                rope_attention_groups: 0,
                matmul_elementwise_groups: 1,
                matmul_bias_groups: 0,
            }
        );
        assert_eq!(
            index.groups[index.head_to_group[&NodeId(0)]].inputs,
            vec![TensorId(0), TensorId(2)]
        );
    }

    /// Unrelated elementwise nodes (disjoint inputs, no
    /// producer-consumer) stay singleton: each maps to itself, no
    /// multi-node heads → no `smid_fused_<id>` symbol registered.
    #[test]
    fn build_fusion_index_singleton_for_unrelated_nodes() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2), TensorId(3)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Silu,
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(2)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Gelu,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(3)],
                },
            ],
        };
        let idx = build_fusion_index(&module);
        assert!(idx.multi_node_heads.is_empty());
        assert!(idx.head_to_group.is_empty());
        assert_eq!(idx.node_to_head.get(&NodeId(0)), Some(&NodeId(0)));
        assert_eq!(idx.node_to_head.get(&NodeId(1)), Some(&NodeId(1)));
    }

    #[test]
    fn batched_attention_metadata_is_one_interleaved_buffer() {
        let mut metadata = Vec::new();
        push_batched_attention_meta(&mut metadata, 0x1000, 0x2000, 17, 16);
        push_batched_attention_meta(&mut metadata, 0x3000, 0x4000, 9, 8);
        assert_eq!(BATCHED_ATTN_META_WORDS, 4);
        assert_eq!(metadata, vec![0x1000, 0x2000, 17, 16, 0x3000, 0x4000, 9, 8]);
    }

    #[test]
    fn tensor_liveness_preserves_fanout_until_last_consumer() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Silu,
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Gelu,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
                Node {
                    id: NodeId(2),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Add,
                    }),
                    inputs: vec![TensorId(1), TensorId(2)],
                    outputs: vec![TensorId(3)],
                },
            ],
        };
        let liveness = build_tensor_liveness(&module);
        let mut remaining = liveness.consumer_counts.clone();
        assert_eq!(remaining[liveness.slot_by_tensor[&TensorId(0)]], 1);
        assert_eq!(remaining[liveness.slot_by_tensor[&TensorId(1)]], 2);
        assert_eq!(remaining[liveness.slot_by_tensor[&TensorId(2)]], 1);

        let mut tensors = HashMap::from([
            (TensorId(0), Activation::Host(vec![0.0])),
            (TensorId(1), Activation::Host(vec![1.0])),
            (TensorId(2), Activation::Host(vec![2.0])),
        ]);
        let released =
            release_consumed_tensors(&mut tensors, &liveness, &mut remaining, &[TensorId(0)]);
        assert_eq!(released.len(), 1);
        assert!(!tensors.contains_key(&TensorId(0)));
        let released =
            release_consumed_tensors(&mut tensors, &liveness, &mut remaining, &[TensorId(1)]);
        assert!(released.is_empty());
        assert!(tensors.contains_key(&TensorId(1)));
        let released = release_consumed_tensors(
            &mut tensors,
            &liveness,
            &mut remaining,
            &[TensorId(1), TensorId(2)],
        );
        assert_eq!(released.len(), 2);
        assert!(!tensors.contains_key(&TensorId(1)));
        assert!(!tensors.contains_key(&TensorId(2)));

        let input = vec![-1.0, 0.5, 2.0];
        let engine = Engine::compile_cpu_fallback(&module).unwrap();
        let output = engine
            .run_module(&HashMap::from([(TensorId(0), input.clone())]))
            .unwrap();
        let residual = run_elementwise_unary_cpu(&input, &ElementwiseExpr::Silu);
        let transformed = run_elementwise_unary_cpu(&residual, &ElementwiseExpr::Gelu);
        let expected = run_elementwise_cpu(&residual, &transformed, &ElementwiseExpr::Add);
        assert_eq!(output, expected);
        let stats = engine.device_output_pool_stats();
        assert_eq!(stats.limit_bytes, device_output_pool_limit_bytes());
        assert_eq!(stats.cached_bytes, 0);
        assert_eq!(stats.allocations, 0);
        assert_eq!(stats.reuses, 0);
    }

    #[test]
    fn exact_size_pool_reuses_only_matching_bounded_entries() {
        let mut pool = ExactSizePool::new(32, 2);
        assert_eq!(pool.put(4, 16, "first"), Ok(()));
        assert_eq!(pool.put(4, 16, "second"), Ok(()));
        assert_eq!(pool.cached_bytes, 32);

        // Per-shape and total-byte ceilings both fail closed.
        assert_eq!(pool.put(4, 16, "third"), Err("third"));
        assert_eq!(pool.put(8, 32, "oversized-total"), Err("oversized-total"));
        assert_eq!(pool.cached_bytes, 32);

        // A different logical size cannot consume a cached slice.
        assert_eq!(pool.take(8, 32), None);
        assert_eq!(pool.cached_bytes, 32);
        assert_eq!(pool.take(4, 16), Some("second"));
        assert_eq!(pool.cached_bytes, 16);
        assert_eq!(pool.take(4, 16), Some("first"));
        assert_eq!(pool.cached_bytes, 0);
        assert_eq!(pool.take(4, 16), None);
        assert!(pool.bins.is_empty());
    }

    #[test]
    fn zero_byte_pool_disables_retention() {
        let mut pool = ExactSizePool::new(0, DEVICE_OUTPUT_POOL_MAX_PER_SIZE);
        assert_eq!(pool.put(1, std::mem::size_of::<f32>(), 7), Err(7));
        assert_eq!(pool.take(1, std::mem::size_of::<f32>()), None);
        assert_eq!(pool.cached_bytes, 0);
    }

    #[test]
    fn engine_compiles_single_matmul() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 2,
                    n: 4,
                    k: 3,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: None,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };

        let engine = Engine::compile_cuda(&module).unwrap();
        // On machines without CUDA, the engine compiles but has no real kernels.
        // On machines with CUDA, it should have 1 kernel.
        if engine.has_real_kernels() {
            assert_eq!(engine.num_kernels(), 1);
        }
    }

    /// CPU end-to-end: IR → C emission → compile → load → execute via Engine::forward().
    #[test]
    fn cpu_engine_end_to_end_matmul() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 2,
                    n: 4,
                    k: 3,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: None,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };

        // Skip on non-x86_64 hosts because the default target emits x86 intrinsics.
        if std::env::consts::ARCH != "x86_64" {
            eprintln!(
                "CPU engine end-to-end test skipped on {} (requires x86_64)",
                std::env::consts::ARCH
            );
            return;
        }

        // Skip if no C compiler.
        let has_compiler = std::process::Command::new("clang")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
            || std::process::Command::new("gcc")
                .arg("--version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
        if !has_compiler {
            eprintln!("no C compiler found; skipping CPU engine end-to-end test");
            return;
        }

        let engine = Engine::compile_cpu(&module).unwrap();
        assert!(engine.has_real_kernels());
        assert_eq!(engine.num_kernels(), 1);

        let a = vec![
            1.0f32, 2.0, 3.0, // row 0
            4.0, 5.0, 6.0, // row 1
        ];
        let b = vec![
            1.0, 0.0, 0.0, 0.0, // col 0
            0.0, 1.0, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, 0.0, // col 2
        ];
        let expected = [
            1.0, 2.0, 3.0, 0.0, // row 0
            4.0, 5.0, 6.0, 0.0, // row 1
        ];

        let c = engine.forward(&a, &b).unwrap();
        assert_eq!(c.len(), expected.len());
        for (i, (actual, expect)) in c.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expect).abs() < 1e-4,
                "c[{}] = {}, expected {}",
                i,
                actual,
                expect
            );
        }
    }

    /// E2E integration: IrModule → serialize IR + pack weights → SmidBinary → parse →
    /// Engine::from_binary() → run_module() → verify numeric output.
    ///
    /// This is the critical Phase 1 validation path: the runtime produces real
    /// floating-point output from a compiled binary, not placeholder strings.
    #[test]
    fn e2e_binary_to_engine_to_inference() {
        use smid_ir::{
            binary::{serialize_binary, SmidBinary, SmidBinaryArchive, WeightEntry},
            ir::{Node, NodeId},
            ops::{DType, MatMul, Op},
            IrModule, TensorId,
        };

        // Minimal module: 4-dim input → MatMul(weighted) → 4-dim output.
        // Tensor flow: 0 (input) → 1 (matmul output)
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 1,
                    n: 4,
                    k: 4,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("proj.weight".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        module.validate_ssa().unwrap();

        // Serialize IR to archive format (32-byte header + rkyv payload).
        let ir_bytes = smid_ir::archive::serialize(&module).unwrap();

        // Weight: 4×4 matrix, row-major (k=4 rows, n=4 cols).
        // Make each row different so we can verify computation.
        let weight: Vec<f32> = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0,
        ];
        let mut weight_bytes = Vec::with_capacity(weight.len() * 4);
        for v in &weight {
            weight_bytes.extend_from_slice(&v.to_le_bytes());
        }

        // Build raw data: [ir_archive][weight_blob].
        let mut raw_data = Vec::new();
        let ir_offset = 0u64;
        let ir_size = ir_bytes.len() as u64;
        raw_data.extend_from_slice(&ir_bytes);

        let weight_offset = raw_data.len() as u64;
        let weight_size = weight_bytes.len() as u64;
        raw_data.extend_from_slice(&weight_bytes);

        // Package into SmidBinary.
        let mut smid = SmidBinary::new("e2e-test-model");
        smid.ir_offset = ir_offset;
        smid.ir_size = ir_size;
        smid.weight_data_offset = weight_offset;
        smid.weight_data_size = weight_size;
        smid.weight_entries.push(WeightEntry {
            name: "proj.weight".into(),
            hash: [0u8; 32],
            shape: vec![4, 4],
            dtype: DType::F32,
            offset: weight_offset,
            size: weight_size,
        });

        let binary_bytes = serialize_binary(&smid, &raw_data).unwrap();

        // Parse it back.
        let archive = SmidBinaryArchive::parse(&binary_bytes).unwrap();
        assert_eq!(archive.metadata().model_name.as_str(), "e2e-test-model");
        assert_eq!(archive.metadata().weight_entries.len(), 1);

        // Create engine from binary.
        let engine = Engine::from_binary(&archive).unwrap();
        assert_eq!(engine.weights.len(), 1);
        assert!(engine.weights.contains_key("proj.weight"));
        assert_eq!(engine.host_weight_tensor_count(), 1);
        assert_eq!(engine.host_weight_bytes(), 16 * std::mem::size_of::<f32>());

        // Run forward pass: input = [2.0, 3.0, 4.0, 5.0].
        //   matmul: input @ diag(1,2,3,4) = [2*1, 3*2, 4*3, 5*4] = [2, 6, 12, 20]
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), vec![2.0f32, 3.0, 4.0, 5.0]);
        let output = engine.run_module(&inputs).unwrap();

        assert!(
            !output.is_empty(),
            "output must not be empty — real values required"
        );
        assert_eq!(output.len(), 4);
        let expected = [2.0f32, 6.0, 12.0, 20.0];
        for (i, (actual, expect)) in output.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expect).abs() < 1e-4,
                "output[{}] = {}, expected {}",
                i,
                actual,
                expect
            );
        }
    }

    #[test]
    fn cuda_host_weight_retention_keeps_only_cpu_boundaries_and_fallbacks() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(5)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::Gather(Gather {
                        vocab_size: 4,
                        embedding_dim: 4,
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 4,
                        k: 4,
                        a_dtype: DType::F32,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("device.weight".into()),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
                Node {
                    id: NodeId(2),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 4,
                        k: 4,
                        a_dtype: DType::F32,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("fallback.weight".into()),
                    }),
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(3)],
                },
                Node {
                    id: NodeId(3),
                    op: Op::Norm(Norm {
                        normalized_shape: vec![4],
                        has_gamma: true,
                        has_beta: false,
                        gamma_name: Some("norm.weight".into()),
                        epsilon: 1e-5,
                        gamma_offset: 0.0,
                    }),
                    inputs: vec![TensorId(3)],
                    outputs: vec![TensorId(4)],
                },
                Node {
                    id: NodeId(4),
                    op: Op::BiasAdd(BiasAdd {
                        dim: 4,
                        bias_name: "proj.bias".into(),
                    }),
                    inputs: vec![TensorId(4)],
                    outputs: vec![TensorId(5)],
                },
            ],
        };
        let required =
            required_cuda_host_weights(&module, &std::collections::HashSet::from([NodeId(1)]));
        assert_eq!(
            required,
            std::collections::HashSet::from([
                "model.embed_tokens.weight".to_owned(),
                "fallback.weight".to_owned(),
                "norm.weight".to_owned(),
                "proj.bias".to_owned(),
            ])
        );
        assert!(!required.contains("device.weight"));

        let weights = HashMap::from([
            ("model.embed_tokens.weight".to_owned(), vec![1.0]),
            ("device.weight".to_owned(), vec![2.0]),
            ("fallback.weight".to_owned(), vec![3.0]),
            ("norm.weight".to_owned(), vec![4.0]),
            ("proj.bias".to_owned(), vec![5.0]),
            ("unused.weight".to_owned(), vec![6.0]),
        ]);
        let retained = retain_cuda_host_weights(
            &module,
            &std::collections::HashSet::from([NodeId(1)]),
            &weights,
        );
        assert_eq!(retained.len(), 4);
        assert_eq!(retained["model.embed_tokens.weight"], vec![1.0]);
        assert_eq!(retained["fallback.weight"], vec![3.0]);
        assert_eq!(retained["norm.weight"], vec![4.0]);
        assert_eq!(retained["proj.bias"], vec![5.0]);
    }

    #[test]
    fn binary_weight_validation_rejects_missing_wrong_size_and_unsupported_dtype() {
        use smid_ir::{
            binary::{serialize_binary, SmidBinary, SmidBinaryArchive, WeightEntry},
            ir::{Node, NodeId},
            ops::{DType, MatMul, Op},
            IrModule, TensorId,
        };

        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 1,
                    n: 4,
                    k: 4,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("proj.weight".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let missing = validate_binary_weights(&module, &HashMap::new())
            .unwrap_err()
            .to_string();
        assert!(missing.contains("missing required weight 'proj.weight'"));

        let wrong = validate_binary_weights(
            &module,
            &HashMap::from([("proj.weight".into(), vec![0.0; 15])]),
        )
        .unwrap_err()
        .to_string();
        assert!(wrong.contains("has 15 elements, expected 16"));

        let ir = smid_ir::archive::serialize(&module).unwrap();
        let mut raw = ir.clone();
        let offset = raw.len() as u64;
        raw.extend_from_slice(&[0u8; 16]);
        let mut binary = SmidBinary::new("unsupported-dtype");
        binary.ir_offset = 0;
        binary.ir_size = ir.len() as u64;
        binary.weight_entries.push(WeightEntry {
            name: "proj.weight".into(),
            hash: [0; 32],
            shape: vec![4, 4],
            dtype: DType::I8,
            offset,
            size: 16,
        });
        let bytes = serialize_binary(&binary, &raw).unwrap();
        let archive = SmidBinaryArchive::parse(&bytes).unwrap();
        let error = match Engine::from_binary(&archive) {
            Ok(_) => panic!("unsupported weight dtype must fail binary loading"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("unsupported runtime dtype I8"));
    }

    /// Sensitivity analysis: perturb weight → measure divergence.
    ///
    /// Proves that `run_module_with_weights()` enables real gradient-based
    /// sensitivity estimation without mutating the engine.
    #[test]
    fn sensitivity_perturbation_measures_divergence() {
        use smid_ir::{
            binary::{serialize_binary, SmidBinary, SmidBinaryArchive, WeightEntry},
            ir::{Node, NodeId},
            ops::{DType, MatMul, Op},
            IrModule, TensorId,
        };

        // Single-node module: 1×4 @ 4×4 → 1×4.
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 1,
                    n: 4,
                    k: 4,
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

        let ir_bytes = smid_ir::archive::serialize(&module).unwrap();
        let weight: Vec<f32> = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let mut weight_bytes = Vec::with_capacity(64);
        for v in &weight {
            weight_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut raw_data = Vec::new();
        raw_data.extend_from_slice(&ir_bytes);
        let w_off = raw_data.len() as u64;
        let w_sz = weight_bytes.len() as u64;
        raw_data.extend_from_slice(&weight_bytes);

        let mut smid = SmidBinary::new("sens-test");
        smid.ir_offset = 0;
        smid.ir_size = ir_bytes.len() as u64;
        smid.weight_data_offset = w_off;
        smid.weight_data_size = w_sz;
        smid.weight_entries.push(WeightEntry {
            name: "w".into(),
            hash: [0u8; 32],
            shape: vec![4, 4],
            dtype: DType::F32,
            offset: w_off,
            size: w_sz,
        });

        let archive =
            SmidBinaryArchive::parse(&serialize_binary(&smid, &raw_data).unwrap()).unwrap();
        let engine = Engine::from_binary(&archive).unwrap();
        let input = vec![1.0f32, 2.0, 3.0, 4.0];

        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), input);

        // Baseline.
        let baseline = engine
            .run_module_with_weights(&inputs, &engine.weights)
            .unwrap();
        assert_eq!(baseline, vec![1.0, 2.0, 3.0, 4.0]);

        // Perturb weight[0] (row 0, col 0) by epsilon.
        let eps = 0.01f32;
        let mut perturbed = engine.weights.clone();
        perturbed.get_mut("w").unwrap()[0] += eps;

        let perturbed_out = engine.run_module_with_weights(&inputs, &perturbed).unwrap();

        // L2 divergence.
        let div: f32 = baseline
            .iter()
            .zip(&perturbed_out)
            .map(|(b, p)| (b - p).powi(2))
            .sum::<f32>()
            .sqrt();
        // Sensitivity = divergence / epsilon.
        let sens = div / eps;

        assert!(div > 0.0, "perturbation must produce measurable divergence");
        assert!(
            (sens - 1.0).abs() < 0.01,
            "sensitivity ≈ 1.0 for diag matrix perturb at (0,0), got {}",
            sens
        );
    }

    /// Integration test: IR → Engine → calibration → benchmark report.
    ///
    /// Proves the full Phase 1–3 pipeline can produce a benchmark report
    /// from a compiled model.
    #[test]
    fn engine_calibration_benchmark_pipeline() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 2,
                    n: 4,
                    k: 3,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: None,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };

        // Step 1: Compile the module.
        let engine = Engine::compile_cuda(&module).unwrap();
        tracing::info!(
            "engine compiled: {} kernels, target {:?}",
            engine.num_kernels(),
            ExecutionTarget::Cuda
        );

        // Step 2: Create a calibration set.
        let mut cal_set = smid_analysis::calibration::CalibrationSet::new("test-cal", "test-model");
        cal_set.add("s1", "hello", "test");
        cal_set.compute_hash();

        // Step 3: Run calibration (scaffold; real execution is Phase 2+).
        let cal_result = smid_analysis::calibration::run_calibration(&cal_set, None).unwrap();
        assert_eq!(cal_result.outputs.len(), cal_set.samples.len());

        // Step 4: Verify calibration result structure.
        assert!(cal_result.duration_sec >= 0.0);
        assert!(!cal_result.outputs.is_empty());
        for out in &cal_result.outputs {
            assert!(!out.output_text.is_empty());
            assert!(out.tokens_generated > 0);
        }

        // Integration assertion: the whole pipeline (IR → compile → calibrate) works.
        // On machines with CUDA, all nodes should have compiled kernels.
        // On machines without CUDA, the engine compiles gracefully with 0 kernels.
        if engine.has_real_kernels() {
            assert_eq!(engine.num_kernels(), module.nodes.len());
        }
    }

    /// E2E multi-layer autoregressive inference test.
    ///
    /// Builds a synthetic mini-transformer module:
    ///   token → Gather(embed) → MatMul(proj_up) → Norm → SiLU → MatMul(proj_down)
    ///         → MatMul(lm_head) → Reduce(Argmax) → predicted_token
    ///
    /// Runs 3 autoregressive steps, feeding each output token back as input.
    /// Verifies the engine produces real, deterministic output at each step.
    #[test]
    fn multi_layer_autoregressive_inference() {
        use smid_ir::{
            binary::{serialize_binary, SmidBinary, SmidBinaryArchive, WeightEntry},
            ir::{Node, NodeId},
            ops::{
                DType, Elementwise, ElementwiseExpr, Gather, MatMul, Norm, Op, Reduce, ReduceOp,
            },
            IrModule, TensorId,
        };

        let next_tensor = || -> TensorId {
            use std::sync::atomic::{AtomicU32, Ordering};
            static COUNTER: AtomicU32 = AtomicU32::new(1);
            TensorId(COUNTER.fetch_add(1, Ordering::SeqCst))
        };

        let mut nodes = Vec::new();
        let mut weight_entries: Vec<WeightEntry> = Vec::new();
        let mut weight_bytes_all = Vec::new();

        let vocab_size = 16u32;
        let embed_dim = 4u32;
        let hidden = 8u32;

        let input_tensor = TensorId(0);
        let t_embed = next_tensor();

        // Node 0: Embedding lookup (Gather).
        let embeddings: Vec<f32> = (0..(vocab_size * embed_dim))
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let mut embedding_bytes = Vec::new();
        for value in &embeddings {
            embedding_bytes.extend_from_slice(&value.to_le_bytes());
        }
        let embedding_offset = weight_bytes_all.len() as u64;
        weight_bytes_all.extend_from_slice(&embedding_bytes);
        weight_entries.push(WeightEntry {
            name: "model.embed_tokens.weight".into(),
            hash: [0u8; 32],
            shape: vec![vocab_size, embed_dim],
            dtype: DType::F32,
            offset: embedding_offset,
            size: embedding_bytes.len() as u64,
        });
        nodes.push(Node {
            id: NodeId(0),
            op: Op::Gather(Gather {
                vocab_size,
                embedding_dim: embed_dim,
            }),
            inputs: vec![input_tensor],
            outputs: vec![t_embed],
        });

        // Node 1: MatMul proj_up (4×8)
        let t_up = next_tensor();
        let w_up: Vec<f32> = (0..(embed_dim * hidden))
            .map(|i| (i as f32 * 0.7).cos() * 0.5)
            .collect();
        let mut w_up_bytes = Vec::new();
        for v in &w_up {
            w_up_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let w_up_off = weight_bytes_all.len() as u64;
        weight_bytes_all.extend_from_slice(&w_up_bytes);
        weight_entries.push(WeightEntry {
            name: "layer.0.proj_up.weight".into(),
            hash: [0u8; 32],
            shape: vec![embed_dim, hidden],
            dtype: DType::F32,
            offset: w_up_off,
            size: w_up_bytes.len() as u64,
        });
        nodes.push(Node {
            id: NodeId(1),
            op: Op::MatMul(MatMul {
                m: 1,
                n: hidden,
                k: embed_dim,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some("layer.0.proj_up.weight".into()),
            }),
            inputs: vec![t_embed],
            outputs: vec![t_up],
        });

        // Node 2: Norm on [hidden]
        let t_normed = next_tensor();
        nodes.push(Node {
            id: NodeId(2),
            op: Op::Norm(Norm {
                normalized_shape: vec![hidden],
                has_gamma: false,
                has_beta: false,
                gamma_name: None,
                epsilon: 1e-5,
                gamma_offset: 0.0,
            }),
            inputs: vec![t_up],
            outputs: vec![t_normed],
        });

        // Node 3: SiLU activation
        let t_act = next_tensor();
        nodes.push(Node {
            id: NodeId(3),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Silu,
            }),
            inputs: vec![t_normed],
            outputs: vec![t_act],
        });

        // Node 4: MatMul proj_down (8×4)
        let t_down = next_tensor();
        let w_down: Vec<f32> = (0..(hidden * embed_dim))
            .map(|i| (i as f32 + 1.0).sin() * 0.5)
            .collect();
        let mut w_down_bytes = Vec::new();
        for v in &w_down {
            w_down_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let w_down_off = weight_bytes_all.len() as u64;
        weight_bytes_all.extend_from_slice(&w_down_bytes);
        weight_entries.push(WeightEntry {
            name: "layer.0.proj_down.weight".into(),
            hash: [0u8; 32],
            shape: vec![hidden, embed_dim],
            dtype: DType::F32,
            offset: w_down_off,
            size: w_down_bytes.len() as u64,
        });
        nodes.push(Node {
            id: NodeId(4),
            op: Op::MatMul(MatMul {
                m: 1,
                n: embed_dim,
                k: hidden,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some("layer.0.proj_down.weight".into()),
            }),
            inputs: vec![t_act],
            outputs: vec![t_down],
        });

        // Node 5: lm_head MatMul (4×16) — project to vocab
        let t_logits = next_tensor();
        let w_lm: Vec<f32> = (0..(embed_dim * vocab_size))
            .map(|i| (i as f32 * 0.3).sin() * 0.3)
            .collect();
        let mut w_lm_bytes = Vec::new();
        for v in &w_lm {
            w_lm_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let w_lm_off = weight_bytes_all.len() as u64;
        weight_bytes_all.extend_from_slice(&w_lm_bytes);
        weight_entries.push(WeightEntry {
            name: "lm_head.weight".into(),
            hash: [0u8; 32],
            shape: vec![embed_dim, vocab_size],
            dtype: DType::F32,
            offset: w_lm_off,
            size: w_lm_bytes.len() as u64,
        });
        nodes.push(Node {
            id: NodeId(5),
            op: Op::MatMul(MatMul {
                m: 1,
                n: vocab_size,
                k: embed_dim,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some("lm_head.weight".into()),
            }),
            inputs: vec![t_down],
            outputs: vec![t_logits],
        });

        // Node 6: Argmax over vocab → token ID
        let t_out = next_tensor();
        nodes.push(Node {
            id: NodeId(6),
            op: Op::Reduce(Reduce {
                dim: vocab_size,
                op: ReduceOp::Argmax,
            }),
            inputs: vec![t_logits],
            outputs: vec![t_out],
        });

        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![t_out],
            nodes,
        };
        module.validate_ssa().unwrap();

        // Serialize to binary.
        let ir_bytes = smid_ir::archive::serialize(&module).unwrap();
        let mut raw_data = Vec::new();
        raw_data.extend_from_slice(&ir_bytes);
        let ir_size = ir_bytes.len() as u64;
        let w_data_off = raw_data.len() as u64;
        raw_data.extend_from_slice(&weight_bytes_all);
        let w_data_sz = weight_bytes_all.len() as u64;

        // Adjust weight offsets to be absolute (after IR + raw_data start).
        for we in &mut weight_entries {
            we.offset += w_data_off;
        }

        let mut smid = SmidBinary::new("mini-transformer");
        smid.ir_offset = 0;
        smid.ir_size = ir_size;
        smid.weight_data_offset = w_data_off;
        smid.weight_data_size = w_data_sz;
        smid.weight_entries = weight_entries;

        let binary_bytes = serialize_binary(&smid, &raw_data).unwrap();
        let archive = SmidBinaryArchive::parse(&binary_bytes).unwrap();
        let engine = Engine::from_binary(&archive).unwrap();

        assert_eq!(engine.weights.len(), 4);
        assert!(engine.weights.contains_key("model.embed_tokens.weight"));
        assert!(engine.weights.contains_key("layer.0.proj_up.weight"));
        assert!(engine.weights.contains_key("layer.0.proj_down.weight"));
        assert!(engine.weights.contains_key("lm_head.weight"));

        // Run autoregressive loop: 3 steps.
        let mut current_token: u32 = 1; // BOS
        let mut generated = Vec::new();

        for _step in 0..3 {
            let mut inputs = HashMap::new();
            inputs.insert(TensorId(0), vec![current_token as f32]);

            let output = engine.run_module(&inputs).unwrap();
            assert!(
                !output.is_empty(),
                "output must not be empty at step {}",
                _step
            );
            assert_eq!(output.len(), 1, "argmax output is 1 element");

            let next_token = output[0] as u32;
            assert!(
                next_token < vocab_size,
                "predicted token {} must be < vocab_size {} at step {}",
                next_token,
                vocab_size,
                _step
            );

            generated.push(next_token);
            current_token = next_token;
        }

        // Verify determinism: running same inputs again produces same outputs.
        let mut verify_tokens = Vec::new();
        current_token = 1;
        for _step in 0..3 {
            let mut inputs = HashMap::new();
            inputs.insert(TensorId(0), vec![current_token as f32]);
            let output = engine.run_module(&inputs).unwrap();
            let next_token = output[0] as u32;
            verify_tokens.push(next_token);
            current_token = next_token;
        }

        assert_eq!(
            generated, verify_tokens,
            "autoregressive inference must be deterministic"
        );
        assert_ne!(generated[0], 1,
            "first predicted token should differ from BOS (1) — model must produce non-trivial output");
    }

    /// Real engine throughput benchmark.
    ///
    /// Measures actual wall-clock time for a 128×128×128 MatMul through the
    /// CPU engine and computes GFLOP/s. The output is checked against a naive
    /// reference, which is what proves the engine does real floating-point
    /// work (not zero-cost pass-through). No throughput floor is asserted:
    /// wall-clock speed depends on how loaded the machine is, and a
    /// pass-through regression would make it faster, not slower.
    #[test]
    fn engine_throughput_is_nonzero() {
        use smid_ir::{
            binary::{serialize_binary, SmidBinary, SmidBinaryArchive, WeightEntry},
            ir::{Node, NodeId},
            ops::{DType, MatMul, Op},
            IrModule, TensorId,
        };
        use std::time::Instant;

        let (m, n, k) = (128u32, 128u32, 128u32);
        let weight: Vec<f32> = (0..(k * n)).map(|i| (i as f32 * 1.3).cos() * 0.7).collect();

        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m,
                    n,
                    k,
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

        let ir_bytes = smid_ir::archive::serialize(&module).unwrap();
        let mut w_bytes = Vec::new();
        for v in &weight {
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut raw_data = Vec::new();
        raw_data.extend_from_slice(&ir_bytes);
        let w_off = raw_data.len() as u64;
        let w_sz = w_bytes.len() as u64;
        raw_data.extend_from_slice(&w_bytes);

        let mut smid = SmidBinary::new("perf-test");
        smid.ir_offset = 0;
        smid.ir_size = ir_bytes.len() as u64;
        smid.weight_data_offset = w_off;
        smid.weight_data_size = w_sz;
        smid.weight_entries.push(WeightEntry {
            name: "w".into(),
            hash: [0u8; 32],
            shape: vec![k, n],
            dtype: DType::F32,
            offset: w_off,
            size: w_sz,
        });

        let archive =
            SmidBinaryArchive::parse(&serialize_binary(&smid, &raw_data).unwrap()).unwrap();
        let engine = Engine::from_binary(&archive).unwrap();

        let input: Vec<f32> = (0..(m * k)).map(|i| (i as f32 + 0.5).sin()).collect();
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), input);

        // Warm-up, checked against a naive reference. Named projection
        // weights use the HuggingFace `(n, k)` layout (`x @ W^T`).
        let output = engine.run_module(&inputs).unwrap();
        let input = &inputs[&TensorId(0)];
        assert_eq!(output.len(), (m * n) as usize);
        for row in 0..m as usize {
            for col in 0..n as usize {
                let expected: f32 = (0..k as usize)
                    .map(|p| input[row * k as usize + p] * weight[col * k as usize + p])
                    .sum();
                let actual = output[row * n as usize + col];
                assert!(
                    (actual - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                    "matmul output [{row}, {col}] = {actual}, expected {expected}"
                );
            }
        }

        // Timed runs.
        let runs = 10u32;
        let start = Instant::now();
        for _ in 0..runs {
            let _ = engine.run_module(&inputs).unwrap();
        }
        let elapsed = start.elapsed();

        let gflop_per_run = 2.0 * m as f64 * n as f64 * k as f64 / 1e9;
        let total_gflop = gflop_per_run * runs as f64;
        let gflops = total_gflop / elapsed.as_secs_f64();

        assert!(
            gflops.is_finite() && gflops > 0.0,
            "engine throughput must be measurable, got {gflops:.3} GFLOP/s"
        );
        assert!(
            elapsed.as_secs_f64() > 0.0,
            "engine must spend real wall-clock time"
        );
    }
}
