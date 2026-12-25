//! axum server and routing.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Condvar, Mutex as StdMutex,
};

use anyhow::{Context, Result};
use axum::{
    extract::State,
    http::{header::RETRY_AFTER, HeaderValue, StatusCode},
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use serde_json::json;
use tokio::sync::Mutex;
use tokio::time::Duration;
use tracing::{info, warn};

use crate::api::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, Choice, ChunkChoice,
    DeltaMessage, Message, ModelInfo, ModelsResponse, Usage, ValidateFingerprintRequest,
    ValidateFingerprintResponse,
};
use crate::chat_template::ChatFormat;
use crate::engine::Engine;
use crate::scheduler::{
    FinishedOutput, RequestId, Scheduler, SchedulerConfig, SchedulerHandle, SchedulerStats,
    StreamEvent,
};

/// Shared application state.
pub struct AppState {
    /// Loaded model identifier.
    pub model_id: String,
    /// Parsed `.smid` binary archive.
    pub binary: Option<smid_ir::binary::SmidBinaryArchive>,
    /// Compiled execution engine.
    pub engine: Option<Arc<Engine>>,
    /// Continuous batching scheduler.
    pub scheduler: SchedulerHandle,
    /// Scheduler completion default used for pre-admission context checks.
    pub default_max_tokens: u32,
    /// Wakes the blocking scheduler when HTTP handlers enqueue work.
    scheduler_wake: Arc<SchedulerWake>,
    /// Tokenizer loaded from the binary's embedded `tokenizer.json`.
    /// `None` means the binary was built without one — in that case the
    /// server falls back to stringifying raw token IDs, useful only for
    /// plumbing tests.
    pub tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    /// Chat template extracted from the binary's
    /// `tokenizer_config.json`. Falls back to a flat join when no
    /// template was bundled.
    pub chat_format: Arc<ChatFormat>,
    /// Fail closed on prompt-formatting/tokenization errors. Enabled by
    /// release campaigns through `SMID_REQUIRE_MODEL_ASSETS=1`.
    pub require_model_assets: bool,
}

/// Serving-time scheduler policy overrides.
#[derive(Debug, Clone, Default)]
pub struct ServeConfig {
    /// Maximum number of concurrent scheduler requests.
    pub max_batch_size: Option<usize>,
    /// Total logical KV-cache capacity in tokens.
    pub kv_cache_tokens: Option<usize>,
    /// Default completion limit when the request omits `max_tokens`.
    pub default_max_tokens: Option<u32>,
    /// Maximum aggregate prompt rows in one prefill model pass.
    pub max_prefill_tokens_per_pass: Option<usize>,
    /// Maximum requests allowed to wait behind the active batch.
    pub max_queued_requests: Option<usize>,
}

impl ServeConfig {
    fn scheduler_config(&self, model_context: Option<u32>) -> Result<SchedulerConfig> {
        let mut config = SchedulerConfig::for_model_context(model_context);
        if let Some(max_batch_size) = self.max_batch_size {
            anyhow::ensure!(
                max_batch_size > 0,
                "max batch size must be greater than zero"
            );
            config.max_batch_size = max_batch_size;
        }
        if let Some(default_max_tokens) = self.default_max_tokens {
            anyhow::ensure!(
                default_max_tokens > 0,
                "default max tokens must be greater than zero"
            );
            config.default_max_tokens = default_max_tokens;
        }
        if let Some(kv_cache_tokens) = self.kv_cache_tokens {
            anyhow::ensure!(
                kv_cache_tokens > 0,
                "KV cache token capacity must be greater than zero"
            );
            config.num_cache_pages = kv_cache_tokens.div_ceil(config.page_size);
        }
        if let Some(max_prefill_tokens_per_pass) = self.max_prefill_tokens_per_pass {
            anyhow::ensure!(
                max_prefill_tokens_per_pass > 0,
                "max prefill tokens per pass must be greater than zero"
            );
        }
        if let Some(max_queued_requests) = self.max_queued_requests {
            anyhow::ensure!(
                max_queued_requests > 0,
                "max queued requests must be greater than zero"
            );
        }
        Ok(config)
    }
}

fn model_assets_required() -> bool {
    std::env::var("SMID_REQUIRE_MODEL_ASSETS")
        .map(|value| value == "1")
        .unwrap_or(false)
}

fn validate_required_model_assets(
    required: bool,
    binary_supplied: bool,
    tokenizer_available: bool,
    chat_format: &ChatFormat,
) -> Result<()> {
    if !required || !binary_supplied {
        return Ok(());
    }
    anyhow::ensure!(
        tokenizer_available,
        "SMID_REQUIRE_MODEL_ASSETS=1 but binary has no parseable tokenizer"
    );
    chat_format
        .validate()
        .context("SMID_REQUIRE_MODEL_ASSETS=1 but binary has no valid chat template")
}

fn validate_context_window(
    prompt_tokens: usize,
    completion_tokens: u32,
    context_limit: Option<u32>,
) -> std::result::Result<(), String> {
    let Some(limit) = context_limit else {
        return Ok(());
    };
    let total = prompt_tokens as u64 + completion_tokens as u64;
    if total > limit as u64 {
        return Err(format!(
            "prompt ({prompt_tokens}) plus max_tokens ({completion_tokens}) exceeds model context limit ({limit})"
        ));
    }
    Ok(())
}

fn validate_model_selection(requested: &str, loaded: &str) -> std::result::Result<(), String> {
    if requested != loaded {
        return Err(format!(
            "requested model '{requested}' is not available; loaded model is '{loaded}'"
        ));
    }
    Ok(())
}

fn encode_rendered_prompt(
    tokenizer: Option<&tokenizers::Tokenizer>,
    prompt: &str,
) -> std::result::Result<Vec<u32>, tokenizers::Error> {
    let Some(tokenizer) = tokenizer else {
        return Ok(Vec::new());
    };
    // Chat templates already place BOS/EOS and role-control tokens.
    // Running a tokenizer post-processor afterward can duplicate BOS
    // on Llama/Mistral-family tokenizers.
    tokenizer
        .encode(prompt, false)
        .map(|encoding| encoding.get_ids().to_vec())
}

/// Owns the dedicated blocking scheduler loop and signals it to stop when the
/// enclosing server future exits or is cancelled.
struct SchedulerLoopGuard {
    running: Arc<AtomicBool>,
    pacing: Arc<dyn SchedulerPacing>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for SchedulerLoopGuard {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        self.pacing.notify();
        // A started blocking task cannot be force-aborted, but the flag makes
        // it exit after its current inference step. `abort` still prevents a
        // task that has not started from entering the loop.
        self.task.abort();
    }
}

/// Longest an idle scheduler loop parks before re-checking its queue.
/// Enqueue and shutdown wake it immediately through [`SchedulerWake::notify`];
/// the heartbeat only bounds the damage of a missed notification.
const SCHEDULER_IDLE_HEARTBEAT: Duration = Duration::from_secs(1);

struct SchedulerWake {
    epoch: StdMutex<u64>,
    changed: Condvar,
    heartbeat: Duration,
    /// Number of times the scheduler loop has blocked waiting for work.
    /// Incremented under `epoch` immediately before blocking, so an observer
    /// that sees the count advance and then calls `notify` is guaranteed the
    /// loop is already waiting on `changed`.
    parks: AtomicU64,
}

impl Default for SchedulerWake {
    fn default() -> Self {
        Self::with_heartbeat(SCHEDULER_IDLE_HEARTBEAT)
    }
}

impl SchedulerWake {
    fn with_heartbeat(heartbeat: Duration) -> Self {
        Self {
            epoch: StdMutex::new(0),
            changed: Condvar::new(),
            heartbeat,
            parks: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> u64 {
        *self
            .epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn notify(&self) {
        let mut epoch = self
            .epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *epoch = epoch.wrapping_add(1);
        self.changed.notify_one();
    }

    /// Times the scheduler loop has parked waiting for work.
    #[cfg(test)]
    fn parks(&self) -> u64 {
        self.parks.load(Ordering::Acquire)
    }

    fn wait_for_change(&self, observed: u64, running: &AtomicBool) {
        let epoch = self
            .epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *epoch != observed || !running.load(Ordering::Acquire) {
            return;
        }
        self.parks.fetch_add(1, Ordering::AcqRel);
        // The timeout is a defensive heartbeat; normal work and shutdown
        // wake immediately through `notify`.
        let _ = self
            .changed
            .wait_timeout(epoch, self.heartbeat)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

/// How the scheduler loop paces itself between iterations.
///
/// Apart from taking the scheduler lock, the loop body never sleeps or
/// waits on its own: every pause goes through this trait. Production uses
/// [`SchedulerWake`]; tests wrap it in a recorder so loop cadence is asserted
/// by counting calls instead of racing wall-clock deadlines on a shared
/// machine.
trait SchedulerPacing: Send + Sync + 'static {
    /// Wake generation, read before the queue is inspected so an enqueue
    /// that races with an empty step is not lost.
    fn wake_epoch(&self) -> u64;
    /// Called after a step that ran a batch. Must not delay: active batches
    /// decode back-to-back.
    fn after_batch(&self);
    /// Called after a step that found no work. Blocks until the wake epoch
    /// moves past `observed`, `running` is cleared, or a heartbeat elapses.
    fn park(&self, observed: u64, running: &AtomicBool);
    /// Wake a parked loop after an enqueue or on shutdown.
    fn notify(&self);
}

impl SchedulerPacing for SchedulerWake {
    fn wake_epoch(&self) -> u64 {
        self.snapshot()
    }

    fn after_batch(&self) {
        // Do not impose a fixed inter-token delay. The mutex is fair, so
        // queued HTTP handlers get the next lock acquisition; an OS yield
        // avoids monopolising a core when inference itself is extremely
        // cheap (for example, stub-mode tests).
        std::thread::yield_now();
    }

    fn park(&self, observed: u64, running: &AtomicBool) {
        self.wait_for_change(observed, running);
    }

    fn notify(&self) {
        SchedulerWake::notify(self);
    }
}

fn start_scheduler_loop(
    scheduler: SchedulerHandle,
    engine: Option<Arc<Engine>>,
    pacing: Arc<dyn SchedulerPacing>,
) -> SchedulerLoopGuard {
    let running = Arc::new(AtomicBool::new(true));
    let running_in_task = running.clone();
    let pacing_in_task = pacing.clone();
    let task = tokio::task::spawn_blocking(move || {
        while running_in_task.load(Ordering::Acquire) {
            // Snapshot before inspecting the queue. If enqueue happens after
            // the inspection but before the wait, its increment prevents a
            // lost wakeup.
            let observed_wake = pacing_in_task.wake_epoch();
            let did_work = {
                let mut sched = scheduler.blocking_lock();
                if !running_in_task.load(Ordering::Acquire) {
                    break;
                }
                let batch = sched.step();
                if !batch.requests.is_empty() {
                    sched.generate_tokens(&batch, &engine);
                    true
                } else {
                    false
                }
            };
            if did_work {
                pacing_in_task.after_batch();
            } else {
                pacing_in_task.park(observed_wake, &running_in_task);
            }
        }
    });
    SchedulerLoopGuard {
        running,
        pacing,
        task,
    }
}

/// Start the Smid runtime server.
///
/// Phase 1: loads the `.smid` binary, compiles an Engine, starts the
/// scheduler loop with real forward passes, and serves the OpenAI-compatible API.
pub async fn serve(addr: &str, binary: Option<smid_ir::binary::SmidBinaryArchive>) -> Result<()> {
    serve_with_config(addr, binary, ServeConfig::default()).await
}

/// Start the runtime with explicit serving policy overrides.
pub async fn serve_with_config(
    addr: &str,
    binary: Option<smid_ir::binary::SmidBinaryArchive>,
    serve_config: ServeConfig,
) -> Result<()> {
    let (model_id, kernel_count, weight_count) = match binary {
        Some(ref b) => {
            let meta = b.metadata();
            let id = meta.model_name.to_string();
            let k = meta.kernel_entries.len();
            let w = meta.weight_entries.len();
            (id, k, w)
        }
        None => {
            warn!("no .smid binary provided; serving in stub mode");
            ("smid-stub".to_string(), 0, 0)
        }
    };

    info!(
        "loaded .smid binary: model={}, kernels={}, weights={}",
        model_id, kernel_count, weight_count
    );

    // Load tokenizer from the binary's embedded blob, if any.
    let tokenizer: Option<Arc<tokenizers::Tokenizer>> = binary
        .as_ref()
        .map(|b| b.metadata().tokenizer.as_slice())
        .filter(|bytes| !bytes.is_empty())
        .and_then(|bytes| match tokenizers::Tokenizer::from_bytes(bytes) {
            Ok(t) => {
                info!("loaded tokenizer from binary ({} bytes)", bytes.len());
                Some(Arc::new(t))
            }
            Err(e) => {
                warn!("binary has tokenizer bytes but failed to parse: {}", e);
                None
            }
        });
    if tokenizer.is_none() {
        warn!("no tokenizer available; falling back to raw token-id stringification");
    }

    let chat_format = Arc::new(
        binary
            .as_ref()
            .map(|b| b.metadata().tokenizer_config.as_slice())
            .and_then(ChatFormat::parse)
            .unwrap_or_default(),
    );
    if chat_format.has_template() {
        info!(
            "chat template loaded ({} chars)",
            chat_format.template.len()
        );
    } else {
        warn!("no chat_template; messages will be joined with newlines");
    }

    let require_model_assets = model_assets_required();
    validate_required_model_assets(
        require_model_assets,
        binary.is_some(),
        tokenizer.is_some(),
        &chat_format,
    )?;

    // A supplied binary must produce a real engine or the server must fail to
    // start. Stub mode is reserved for an explicit `binary: None`; silently
    // serving placeholders after artifact/CUDA initialization failure makes
    // health checks and benchmark telemetry dishonest.
    let engine: Option<Arc<Engine>> = match binary.as_ref() {
        Some(model) => {
            let engine = Engine::from_binary(model).context("initialize engine from binary")?;
            info!(
                "engine compiled: target={:?}, {} kernels available",
                engine.target(),
                engine.num_kernels()
            );
            Some(Arc::new(engine))
        }
        None => None,
    };

    let model_context = engine.as_deref().and_then(Engine::max_context_tokens);
    let scheduler_config = serve_config.scheduler_config(model_context)?;
    let max_prefill_tokens_per_pass = serve_config
        .max_prefill_tokens_per_pass
        .unwrap_or(crate::scheduler::DEFAULT_MAX_PREFILL_TOKENS_PER_PASS);
    let max_queued_requests = serve_config
        .max_queued_requests
        .unwrap_or(crate::scheduler::DEFAULT_MAX_QUEUED_REQUESTS);
    info!(
        "scheduler configured: max_batch_size={}, max_queued_requests={}, max_prefill_tokens_per_pass={}, default_max_tokens={}, cache_pages={}x{} ({} tokens)",
        scheduler_config.max_batch_size,
        max_queued_requests,
        max_prefill_tokens_per_pass,
        scheduler_config.default_max_tokens,
        scheduler_config.num_cache_pages,
        scheduler_config.page_size,
        scheduler_config
            .num_cache_pages
            .saturating_mul(scheduler_config.page_size),
    );
    let default_max_tokens = scheduler_config.default_max_tokens;
    let scheduler = Arc::new(Mutex::new(Scheduler::new_with_limits(
        scheduler_config,
        max_prefill_tokens_per_pass,
        max_queued_requests,
    )));
    let scheduler_wake = Arc::new(SchedulerWake::default());
    // Inference contains synchronous CPU work and synchronous CUDA launches.
    // Keep it off Tokio's async worker threads, and retain the guard for the
    // full server lifetime so aborting an embedded server also stops its loop.
    let _scheduler_loop =
        start_scheduler_loop(scheduler.clone(), engine.clone(), scheduler_wake.clone());

    let state = Arc::new(Mutex::new(AppState {
        model_id,
        binary,
        engine,
        scheduler,
        default_max_tokens,
        scheduler_wake,
        tokenizer,
        chat_format,
        require_model_assets,
    }));

    let app = router(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("Smid runtime listening on {}", addr);
    axum::serve(listener, app).await?;
    Ok(())
}

/// Build the runtime HTTP router for serving or in-process testing.
pub(crate) fn router(state: Arc<Mutex<AppState>>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/smid/validate-fingerprint", post(validate_fingerprint))
        .fallback(not_found)
        .with_state(state)
}

async fn not_found() -> Response {
    api_error(StatusCode::NOT_FOUND, "route not found".into(), "not_found")
}

fn health_payload(state: &AppState, scheduler: Option<SchedulerStats>) -> serde_json::Value {
    let execution_target = match state.engine.as_deref().map(Engine::target) {
        Some(crate::engine::ExecutionTarget::Cuda) => "cuda",
        Some(crate::engine::ExecutionTarget::Cpu) => "cpu",
        None => "stub",
    };
    let device_output_pool = state.engine.as_deref().map(|engine| {
        let stats = engine.device_output_pool_stats();
        json!({
            "limit_bytes": stats.limit_bytes,
            "cached_bytes": stats.cached_bytes,
            "allocations": stats.allocations,
            "reuses": stats.reuses,
        })
    });
    let fusion_plan = state.engine.as_deref().map(|engine| {
        let stats = engine.fusion_plan_stats();
        json!({
            "multi_node_groups": stats.multi_node_groups,
            "decode_qkv_rope_attention_groups": stats.decode_qkv_rope_attention_groups,
            "parallel_matmul_groups": stats.parallel_matmul_groups,
            "rope_attention_groups": stats.rope_attention_groups,
            "matmul_elementwise_groups": stats.matmul_elementwise_groups,
            "matmul_bias_groups": stats.matmul_bias_groups,
        })
    });
    let cuda_launches = state.engine.as_deref().map(|engine| {
        json!({
            "tensorcore": engine.tensorcore_launch_count(),
            "split_k_wmma": engine.split_k_wmma_launch_count(),
            "scalar_bf16_gemv": engine.scalar_bf16_gemv_launch_count(),
            "packed_bf16_gemv": engine.packed_bf16_gemv_launch_count(),
            "fused": engine.fused_launch_count(),
            "fused_matmul_elementwise": engine.fused_elementwise_launch_count(),
            "fused_matmul_bias": engine.fused_bias_launch_count(),
            "fused_parallel_matmul": engine.fused_parallel_matmul_launch_count(),
            "fused_rope_attention": engine.fused_rope_attention_launch_count(),
            "fused_decode_qkv_rope_attention": engine.fused_decode_qkv_rope_attention_launch_count(),
            "attention_kv_append": engine.attention_kv_append_launch_count(),
            "batched_kvwrite": engine.batched_kvwrite_launch_count(),
            "batched_attention": engine.batched_attention_launch_count(),
        })
    });
    let mut payload = json!({
        "status": "ok",
        "model": state.model_id,
        "engine_ready": state.engine.is_some(),
        "execution_target": execution_target,
        "cuda_arch": state.engine.as_deref().and_then(Engine::cuda_arch),
        "device_output_pool": device_output_pool,
        "fusion_plan": fusion_plan,
        "cuda_launches": cuda_launches,
        "kernel_count": state.engine.as_deref().map(Engine::num_kernels).unwrap_or(0),
        "host_weight_bytes": state.engine.as_deref().map(Engine::host_weight_bytes).unwrap_or(0),
        "host_weight_tensors": state.engine.as_deref().map(Engine::host_weight_tensor_count).unwrap_or(0),
        "tokenizer_ready": state.tokenizer.is_some(),
        "chat_template_ready": state.chat_format.has_template(),
        "model_assets_required": state.require_model_assets,
    });
    if let Some(stats) = scheduler {
        payload["scheduler"] = scheduler_health_payload(stats);
    }
    payload
}

fn scheduler_health_payload(stats: SchedulerStats) -> serde_json::Value {
    json!({
        "busy": false,
        "queued_requests": stats.queued_requests,
        "queued_prompt_tokens": stats.queued_prompt_tokens,
        "running_requests": stats.running_requests,
        "finished_requests": stats.finished_requests,
        "cache_pages_used": stats.cache_pages_used,
        "cache_pages_total": stats.cache_pages_total,
        "cache_page_size": stats.cache_page_size,
        "max_batch_size": stats.max_batch_size,
        "default_max_tokens": stats.default_max_tokens,
        "max_prefill_tokens_per_pass": stats.max_prefill_tokens_per_pass,
        "max_queued_requests": stats.max_queued_requests,
        "rejected_requests_total": stats.rejected_requests_total,
        "resident_kv_tokens": stats.resident_kv_tokens,
        "device_kv_allocated_tokens": stats.device_kv_allocated_tokens,
        "admission_bypasses_total": stats.admission_bypasses_total,
        "cache_tokens_capacity": stats
            .cache_pages_total
            .saturating_mul(stats.cache_page_size),
    })
}

async fn health(State(state): State<Arc<Mutex<AppState>>>) -> impl IntoResponse {
    let (mut payload, scheduler) = {
        let state = state.lock().await;
        (health_payload(&state, None), state.scheduler.clone())
    };
    payload["scheduler"] = match scheduler.try_lock() {
        Ok(scheduler) => scheduler_health_payload(scheduler.stats()),
        Err(_) => json!({ "busy": true }),
    };
    Json(payload)
}

async fn list_models(State(state): State<Arc<Mutex<AppState>>>) -> impl IntoResponse {
    let state = state.lock().await;
    Json(ModelsResponse {
        object: "list".into(),
        data: vec![ModelInfo {
            id: state.model_id.clone(),
            object: "model".into(),
        }],
    })
}

async fn chat_completions(
    State(state): State<Arc<Mutex<AppState>>>,
    payload: Result<Json<ChatCompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(json) => json,
        Err(rejection) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                rejection.body_text(),
                "invalid_request_error",
            );
        }
    };
    if let Err(message) = req.validate() {
        return api_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
    }

    let (
        sched_handle,
        scheduler_wake,
        tokenizer,
        chat_format,
        require_model_assets,
        model_id,
        context_limit,
        default_max_tokens,
    ) = {
        let state = state.lock().await;
        (
            state.scheduler.clone(),
            state.scheduler_wake.clone(),
            state.tokenizer.clone(),
            state.chat_format.clone(),
            state.require_model_assets,
            state.model_id.clone(),
            state.engine.as_deref().and_then(Engine::max_context_tokens),
            state.default_max_tokens,
        )
    };
    if let Err(message) = validate_model_selection(&req.model, &model_id) {
        return api_error(StatusCode::NOT_FOUND, message, "model_not_found");
    }

    // Render the model's bundled chat template over the request
    // messages. When the binary was built without a tokenizer_config the
    // ChatFormat default just joins on newlines.
    let prompt: String = if require_model_assets {
        match chat_format.try_render(&req.messages) {
            Ok(prompt) => prompt,
            Err(e) => {
                return model_input_error(format!("chat template rendering failed: {e}"));
            }
        }
    } else {
        chat_format.render(&req.messages)
    };

    let prompt_tokens: Vec<u32> = match encode_rendered_prompt(tokenizer.as_deref(), &prompt) {
        Ok(tokens) => tokens,
        Err(e) => {
            if require_model_assets {
                return model_input_error(format!("tokenizer encoding failed: {e}"));
            }
            warn!("tokenizer.encode failed: {}. seeding from BOS.", e);
            Vec::new()
        }
    };
    if require_model_assets && prompt_tokens.is_empty() {
        return model_input_error("tokenizer produced an empty prompt".into());
    }
    let completion_tokens = req.max_tokens.unwrap_or(default_max_tokens);
    if let Err(message) =
        validate_context_window(prompt_tokens.len(), completion_tokens, context_limit)
    {
        return api_error(StatusCode::BAD_REQUEST, message, "context_length_exceeded");
    }
    tracing::info!(
        "chat_completions: prompt {} chars → {} tokens",
        prompt.len(),
        prompt_tokens.len()
    );

    let eos_token_id = tokenizer
        .as_ref()
        .zip(chat_format.eos_token.as_deref())
        .and_then(|(tk, token)| tk.token_to_id(token));
    if chat_format.eos_token.is_some() && eos_token_id.is_none() {
        warn!(
            "configured eos_token is absent from tokenizer vocabulary; generation will use max_tokens"
        );
    }
    let mut stop_sequences: Vec<Vec<u32>> = eos_token_id.into_iter().map(|id| vec![id]).collect();
    if let Some(stops) = &req.stop {
        let Some(tokenizer) = tokenizer.as_deref() else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "stop requires a model tokenizer".into(),
                "invalid_request_error",
            );
        };
        for stop in stops.values() {
            let tokens = match encode_rendered_prompt(Some(tokenizer), stop) {
                Ok(tokens) if !tokens.is_empty() => tokens,
                Ok(_) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "stop string tokenized to an empty sequence".into(),
                        "invalid_request_error",
                    );
                }
                Err(error) => {
                    return model_input_error(format!("stop tokenization failed: {error}"));
                }
            };
            if !stop_sequences.contains(&tokens) {
                stop_sequences.push(tokens);
            }
        }
    }

    let admission = {
        let mut sched = sched_handle.lock().await;
        sched.try_enqueue_with_prompt_and_stops(req, prompt_tokens, stop_sequences)
    };
    let (id, rx) = match admission {
        Ok(admitted) => admitted,
        Err(error) => {
            return overloaded_error(format!(
                "{error}; retry after an in-flight request completes"
            ));
        }
    };
    scheduler_wake.notify();

    if let Some(rx) = rx {
        stream_response(id.0, sched_handle, rx, tokenizer, model_id).await
    } else {
        blocking_response(id.0, sched_handle, tokenizer, model_id).await
    }
}

fn model_input_error(message: String) -> Response {
    api_error(StatusCode::BAD_REQUEST, message, "model_input_error")
}

fn overloaded_error(message: String) -> Response {
    let mut response = api_error(StatusCode::TOO_MANY_REQUESTS, message, "server_overloaded");
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

fn api_error(status: StatusCode, message: String, error_type: &'static str) -> Response {
    api_error_with_details(status, message, error_type, None, None)
}

fn api_error_with_details(
    status: StatusCode,
    message: String,
    error_type: &'static str,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code
            }
        })),
    )
        .into_response()
}

async fn blocking_response(
    id: u64,
    sched_handle: SchedulerHandle,
    tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    model_id: String,
) -> Response {
    let cleanup = StreamDrainGuard::new(RequestId(id), sched_handle.clone());
    loop {
        let done = {
            let sched = sched_handle.lock().await;
            sched.is_finished(RequestId(id))
        };
        if done {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let output = {
        let mut sched = sched_handle.lock().await;
        sched
            .take_finished(RequestId(id))
            .unwrap_or_else(|| FinishedOutput {
                tokens: Vec::new(),
                finish_reason: None,
                error: Some("completed request output was unavailable".into()),
                prompt_tokens: 0,
                completion_tokens: 0,
            })
    };
    cleanup.disarm();
    if let Some(error) = output.error {
        return model_input_error(format!("inference failed: {error}"));
    }
    let tokens = output.tokens;
    let finish_reason = output.finish_reason;

    // Stitch the generated tokens into a response body. With a real
    // tokenizer, batch-decode the IDs — that handles BPE merges across
    // token boundaries correctly. Without one, fall back to the raw
    // token-id strings so plumbing tests still produce *something*.
    let content: String = match tokenizer.as_ref() {
        Some(tk) => {
            let ids: Vec<u32> = tokens.iter().map(|(id, _)| *id).collect();
            match tk.decode(&ids, true) {
                Ok(s) => s,
                Err(e) => {
                    warn!(
                        "tokenizer.decode failed: {}. falling back to per-token strs.",
                        e
                    );
                    tokens.iter().map(|(_, s)| s.as_str()).collect()
                }
            }
        }
        None => tokens.iter().map(|(_, s)| s.as_str()).collect(),
    };
    let token_count = tokens.len();
    let finish = finish_reason.unwrap_or_else(|| "stop".into());

    tracing::info!(
        "blocking_response id={} tokens={} finish={}",
        id,
        token_count,
        finish
    );

    let response = ChatCompletionResponse {
        id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
        object: "chat.completion".into(),
        model: model_id,
        choices: vec![Choice {
            index: 0,
            message: Message {
                role: "assistant".into(),
                content,
            },
            logprobs: None,
            finish_reason: Some(finish),
        }],
        usage: Usage {
            prompt_tokens: output.prompt_tokens,
            completion_tokens: output.completion_tokens,
            total_tokens: output
                .prompt_tokens
                .saturating_add(output.completion_tokens),
        },
    };

    Json(response).into_response()
}

/// Running buffer + last-decoded-length pair used to emit stable
/// suffix-only deltas from a token-id stream. Centralised here so the
/// SSE generator below stays small and so the decode rule can be unit
/// tested without spinning up the HTTP machinery.
pub struct IncrementalDecoder {
    /// Generated token ids in arrival order.
    buffer: Vec<u32>,
    /// Char-length of the last full decode. Used to slice the suffix.
    last_decoded_len: usize,
}

impl IncrementalDecoder {
    /// Empty buffer, no prior decode.
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            last_decoded_len: 0,
        }
    }

    /// Feed a token id + the scheduler's fallback rendering. Returns
    /// the text delta the client should observe this tick. Returns an
    /// empty string when this tick's decode shrank the running text
    /// (rare, but legal under BPE collapse) — the next tick catches up.
    pub fn push(
        &mut self,
        id: u32,
        fallback_str: String,
        tokenizer: Option<&tokenizers::Tokenizer>,
    ) -> String {
        match tokenizer {
            Some(tk) => {
                self.buffer.push(id);
                match tk.decode(&self.buffer, true) {
                    Ok(full) => {
                        if full.len() > self.last_decoded_len {
                            let delta = full[self.last_decoded_len..].to_string();
                            self.last_decoded_len = full.len();
                            delta
                        } else {
                            self.last_decoded_len = full.len();
                            String::new()
                        }
                    }
                    Err(_) => fallback_str,
                }
            }
            None => fallback_str,
        }
    }
}

impl Default for IncrementalDecoder {
    fn default() -> Self {
        Self::new()
    }
}

async fn stream_response(
    id: u64,
    sched_handle: SchedulerHandle,
    mut rx: tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    model_id: String,
) -> Response {
    let completion_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    // Normal completion drains parked output. Early client disconnect
    // cancels the still-running request so its KV pages and device cache
    // are reclaimed instead of decoding invisibly to max_tokens.
    let drain = StreamDrainGuard::new(RequestId(id), sched_handle.clone());
    let stream = async_stream::stream! {
        // See IncrementalDecoder: maintains a running buffer + the
        // last decode's char length so each tick emits the suffix
        // that changed. Standard HF text-generation-inference pattern.
        let mut decoder = IncrementalDecoder::new();
        let mut i = 0u32;
        loop {
            match rx.recv().await {
                Some(StreamEvent::Done {
                    finish_reason,
                    completion_tokens,
                    prompt_tokens,
                }) => {
                    let chunk = ChatCompletionChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk".into(),
                        model: model_id.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: DeltaMessage { role: None, content: None },
                            finish_reason: Some(finish_reason),
                        }],
                        usage: Some(Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens.saturating_add(completion_tokens),
                        }),
                    };
                    if let Ok(json) = serde_json::to_string(&chunk) {
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json));
                    }
                    yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
                    break;
                }
                Some(StreamEvent::Error { message }) => {
                    let error = json!({
                        "error": {
                            "message": format!("inference failed: {message}"),
                            "type": "server_error"
                        }
                    });
                    yield Ok::<_, std::convert::Infallible>(
                        Event::default().data(error.to_string())
                    );
                    yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
                    break;
                }
                Some(StreamEvent::Token { id: token_id, fallback_str }) => {
                    let delta_text = decoder.push(
                        token_id,
                        fallback_str,
                        tokenizer.as_deref(),
                    );
                    if delta_text.is_empty() {
                        continue;
                    }
                    let chunk = ChatCompletionChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk".into(),
                        model: model_id.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: DeltaMessage {
                                role: if i == 0 { Some("assistant".into()) } else { None },
                                content: Some(delta_text),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if let Ok(json) = serde_json::to_string(&chunk) {
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json));
                    }
                    i += 1;
                }
                None => {
                    // Sender side dropped without sending a Done — typically
                    // means the scheduler crashed mid-generation. Exit
                    // cleanly; the RAII drain on the way out will still
                    // reclaim the request's kv_cache.
                    break;
                }
            }
        }
        // Normal exit (Done seen OR sender closed): explicitly drain
        // before the RAII guard's drop runs, so the await is awaited
        // (the guard's drop is sync; awaiting in drop is not possible).
        drain.finish_or_cancel().await;
    };

    Sse::new(stream).into_response()
}

/// RAII guard that drains normally completed streams and cancels requests
/// whose clients disconnect early.
struct StreamDrainGuard {
    id: RequestId,
    sched: SchedulerHandle,
    drained: std::sync::atomic::AtomicBool,
}

impl StreamDrainGuard {
    fn new(id: RequestId, sched: SchedulerHandle) -> Self {
        Self {
            id,
            sched,
            drained: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn disarm(&self) {
        self.drained
            .store(true, std::sync::atomic::Ordering::Release);
    }

    async fn finish_or_cancel(&self) {
        if self.drained.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let mut sched = self.sched.lock().await;
        if self.drained.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        if sched.take_finished(self.id).is_none() {
            let _ = sched.cancel(self.id);
        }
    }
}

impl Drop for StreamDrainGuard {
    fn drop(&mut self) {
        // The normal-exit path already awaited `finish_or_cancel`; this Drop is
        // a best-effort fallback for the early-disconnect case (client
        // hangs up before the stream's Done event). The async work
        // can't be awaited here, but we at least *try*: spawn a one-
        // shot tokio task that grabs the lock and drains. If the runtime
        // is shutting down, the task is a no-op.
        //
        // We can't `.await` inside Drop, so this is a fire-and-forget
        // `tokio::spawn`. The `drained` flag prevents double-drain if
        // both branches race.
        if self.drained.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        let id = self.id;
        let sched = self.sched.clone();
        tokio::spawn(async move {
            let mut s = sched.lock().await;
            let _ = s.cancel(id);
        });
    }
}

async fn validate_fingerprint(
    payload: Result<Json<ValidateFingerprintRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(json) => json,
        Err(rejection) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                rejection.body_text(),
                "invalid_request_error",
            );
        }
    };
    let mut max_divergence = 0.0f64;
    let mut missing = 0usize;
    let mut mismatch = 0usize;

    for output in &req.outputs {
        let expected = match req.expected_hashes.get(&output.sample_id) {
            Some(h) => h,
            None => {
                missing += 1;
                continue;
            }
        };

        let actual_hash = blake3::hash(output.output_text.as_bytes())
            .to_hex()
            .to_string();
        if &actual_hash != expected {
            mismatch += 1;
        }

        let divergence = if actual_hash == *expected { 0.0 } else { 1.0 };
        max_divergence = max_divergence.max(divergence);
    }

    let passed = max_divergence <= req.divergence_threshold && missing == 0 && mismatch == 0;

    Json(ValidateFingerprintResponse {
        passed,
        max_divergence,
        missing_samples: missing,
        mismatched_samples: mismatch,
    })
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_reports_execution_and_asset_readiness() {
        let state = AppState {
            model_id: "test-model".into(),
            binary: None,
            engine: None,
            scheduler: Arc::new(Mutex::new(Scheduler::new(SchedulerConfig::default()))),
            default_max_tokens: SchedulerConfig::default().default_max_tokens,
            scheduler_wake: Arc::new(SchedulerWake::default()),
            tokenizer: None,
            chat_format: Arc::new(ChatFormat::default()),
            require_model_assets: false,
        };
        let health = health_payload(
            &state,
            Some(SchedulerStats {
                queued_requests: 2,
                queued_prompt_tokens: 17,
                running_requests: 1,
                finished_requests: 0,
                cache_pages_used: 3,
                cache_pages_total: 256,
                cache_page_size: 16,
                max_batch_size: 16,
                default_max_tokens: 256,
                max_prefill_tokens_per_pass: crate::scheduler::DEFAULT_MAX_PREFILL_TOKENS_PER_PASS,
                max_queued_requests: crate::scheduler::DEFAULT_MAX_QUEUED_REQUESTS,
                rejected_requests_total: 3,
                resident_kv_tokens: 11,
                device_kv_allocated_tokens: 16,
                admission_bypasses_total: 5,
            }),
        );
        assert_eq!(health["status"], "ok");
        assert_eq!(health["model"], "test-model");
        assert_eq!(health["engine_ready"], false);
        assert_eq!(health["execution_target"], "stub");
        assert_eq!(health["cuda_arch"], serde_json::Value::Null);
        assert_eq!(health["device_output_pool"], serde_json::Value::Null);
        assert_eq!(health["fusion_plan"], serde_json::Value::Null);
        assert_eq!(health["cuda_launches"], serde_json::Value::Null);
        assert_eq!(health["host_weight_bytes"], 0);
        assert_eq!(health["host_weight_tensors"], 0);
        assert_eq!(health["tokenizer_ready"], false);
        assert_eq!(health["chat_template_ready"], false);
        assert_eq!(health["scheduler"]["queued_requests"], 2);
        assert_eq!(health["scheduler"]["queued_prompt_tokens"], 17);
        assert_eq!(health["scheduler"]["busy"], false);
        assert_eq!(health["scheduler"]["running_requests"], 1);
        assert_eq!(health["scheduler"]["cache_pages_used"], 3);
        assert_eq!(health["scheduler"]["cache_pages_total"], 256);
        assert_eq!(health["scheduler"]["cache_tokens_capacity"], 4096);
        assert_eq!(health["scheduler"]["max_batch_size"], 16);
        assert_eq!(health["scheduler"]["default_max_tokens"], 256);
        assert_eq!(health["scheduler"]["max_prefill_tokens_per_pass"], 2048);
        assert_eq!(health["scheduler"]["max_queued_requests"], 256);
        assert_eq!(health["scheduler"]["rejected_requests_total"], 3);
        assert_eq!(health["scheduler"]["resident_kv_tokens"], 11);
        assert_eq!(health["scheduler"]["device_kv_allocated_tokens"], 16);
        assert_eq!(health["scheduler"]["admission_bypasses_total"], 5);
    }

    #[tokio::test]
    async fn supplied_invalid_binary_fails_instead_of_serving_stub() {
        let archive = smid_ir::binary::SmidBinaryArchive::empty();
        let error = serve("127.0.0.1:0", Some(archive))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("initialize engine from binary"));
    }

    #[test]
    fn required_model_assets_fail_closed() {
        let missing_tokenizer =
            validate_required_model_assets(true, true, false, &ChatFormat::default())
                .unwrap_err()
                .to_string();
        assert!(missing_tokenizer.contains("no parseable tokenizer"));

        let malformed = ChatFormat {
            template: "{{".into(),
            ..ChatFormat::default()
        };
        let invalid_template = validate_required_model_assets(true, true, true, &malformed)
            .unwrap_err()
            .to_string();
        assert!(invalid_template.contains("no valid chat template"));

        assert!(validate_required_model_assets(false, true, false, &ChatFormat::default()).is_ok());
        assert!(validate_required_model_assets(true, false, false, &ChatFormat::default()).is_ok());
    }

    #[test]
    fn context_window_accounts_for_prompt_and_completion() {
        assert!(validate_context_window(80, 20, Some(100)).is_ok());
        assert!(validate_context_window(80, 21, Some(100))
            .unwrap_err()
            .contains("exceeds model context limit"));
        assert!(validate_context_window(usize::MAX, u32::MAX, None).is_ok());
    }

    #[test]
    fn model_selection_requires_the_loaded_model_id() {
        assert!(validate_model_selection("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B").is_ok());
        let error = validate_model_selection("other-model", "Qwen/Qwen2.5-7B").unwrap_err();
        assert!(error.contains("other-model"));
        assert!(error.contains("Qwen/Qwen2.5-7B"));
    }

    #[test]
    fn serve_config_applies_validated_scheduler_overrides() {
        let config = ServeConfig {
            max_batch_size: Some(4),
            kv_cache_tokens: Some(10_000),
            default_max_tokens: Some(512),
            max_prefill_tokens_per_pass: Some(1024),
            max_queued_requests: Some(32),
        }
        .scheduler_config(Some(32_768))
        .unwrap();
        assert_eq!(config.max_batch_size, 4);
        assert_eq!(config.default_max_tokens, 512);
        assert_eq!(config.page_size, 16);
        assert_eq!(config.num_cache_pages, 625);

        for invalid in [
            ServeConfig {
                max_batch_size: Some(0),
                ..ServeConfig::default()
            },
            ServeConfig {
                kv_cache_tokens: Some(0),
                ..ServeConfig::default()
            },
            ServeConfig {
                default_max_tokens: Some(0),
                ..ServeConfig::default()
            },
            ServeConfig {
                max_prefill_tokens_per_pass: Some(0),
                ..ServeConfig::default()
            },
            ServeConfig {
                max_queued_requests: Some(0),
                ..ServeConfig::default()
            },
        ] {
            assert!(invalid.scheduler_config(Some(32_768)).is_err());
        }
    }

    #[tokio::test]
    async fn full_admission_queue_returns_too_many_requests() {
        let scheduler = Arc::new(Mutex::new(Scheduler::new_with_limits(
            SchedulerConfig::default(),
            crate::scheduler::DEFAULT_MAX_PREFILL_TOKENS_PER_PASS,
            1,
        )));
        let request = || ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![Message {
                role: "user".into(),
                content: "hello".into(),
            }],
            stream: true,
            max_tokens: Some(1),
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
            stop: None,
        };
        scheduler.lock().await.enqueue(request());
        let state = Arc::new(Mutex::new(AppState {
            model_id: "test-model".into(),
            binary: None,
            engine: None,
            scheduler: scheduler.clone(),
            default_max_tokens: 1,
            scheduler_wake: Arc::new(SchedulerWake::default()),
            tokenizer: None,
            chat_format: Arc::new(ChatFormat::default()),
            require_model_assets: false,
        }));

        let response = chat_completions(State(state), Ok(Json(request()))).await;
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[RETRY_AFTER], "1");
        let stats = scheduler.lock().await.stats();
        assert_eq!(stats.queued_requests, 1);
        assert_eq!(stats.rejected_requests_total, 1);
    }

    #[tokio::test]
    async fn dropped_response_guard_cancels_queued_request() {
        let scheduler = Arc::new(Mutex::new(Scheduler::new(SchedulerConfig::default())));
        let id = scheduler.lock().await.enqueue(stub_request(4)).0;
        let cleanup = StreamDrainGuard::new(id, scheduler.clone());
        drop(cleanup);

        wait_until("drop cleanup to cancel the queued request", || async {
            scheduler.lock().await.is_idle()
        })
        .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn scheduler_loop_runs_off_runtime_and_stops_with_server_guard() {
        let scheduler = Arc::new(Mutex::new(Scheduler::new(SchedulerConfig::default())));
        let first = scheduler.lock().await.enqueue(stub_request(1)).0;
        let guard =
            start_scheduler_loop(scheduler.clone(), None, Arc::new(SchedulerWake::default()));

        wait_until(
            "the blocking scheduler loop to generate the request",
            || async { scheduler.lock().await.is_finished(first) },
        )
        .await;

        let running = guard.running.clone();
        drop(guard);
        assert!(!running.load(Ordering::Acquire));

        let second = scheduler.lock().await.enqueue(stub_request(1)).0;
        tokio::time::sleep(Duration::from_millis(30)).await;
        let sched = scheduler.lock().await;
        assert_eq!(sched.queue_depth(), 1);
        assert!(!sched.running_requests().contains(&second));
    }

    /// Generous bound for scheduler-loop liveness checks: long enough that a
    /// slow, shared CI runner never trips it, since healthy runs finish in
    /// milliseconds.
    const LIVENESS_TIMEOUT: Duration = Duration::from_secs(10);

    /// Idle heartbeat for loops under test. It exceeds every wait in these
    /// tests, so a parked loop can only make progress in time if `notify`
    /// woke it; it stays finite so that, should a regression lose the
    /// shutdown notification, runtime teardown (which joins the blocking
    /// loop) still ends and the test fails instead of hanging CI.
    const TEST_HEARTBEAT: Duration = Duration::from_secs(30);

    fn stub_request(max_tokens: u32) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![Message {
                role: "user".into(),
                content: "hello".into(),
            }],
            stream: false,
            max_tokens: Some(max_tokens),
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
            stop: None,
        }
    }

    /// Poll `done` until it holds, panicking with `what` after
    /// [`LIVENESS_TIMEOUT`].
    async fn wait_until<F, Fut>(what: &str, done: F)
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        wait_until_within(LIVENESS_TIMEOUT, what, done).await;
    }

    /// Poll `done` until it holds, panicking with `what` after `limit`.
    /// Polls with a short async sleep rather than a hot `yield_now` loop so
    /// the observer does not contend for the scheduler mutex on every
    /// decode step.
    async fn wait_until_within<F, Fut>(limit: Duration, what: &str, mut done: F)
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        tokio::time::timeout(limit, async {
            while !done().await {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out after {limit:?} waiting for {what}"));
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum PaceEvent {
        AfterBatch,
        Park,
    }

    /// Voluntary context switches of the calling thread so far: times it
    /// blocked or slept. Preemption by competing load is counted separately
    /// (as non-voluntary), so this tells a delay the loop imposes on itself
    /// apart from a busy machine, which wall-clock time cannot.
    #[cfg(target_os = "linux")]
    fn voluntary_context_switches() -> Option<u64> {
        std::fs::read_to_string("/proc/thread-self/status")
            .ok()?
            .lines()
            .find_map(|line| line.strip_prefix("voluntary_ctxt_switches:"))?
            .trim()
            .parse()
            .ok()
    }

    #[cfg(not(target_os = "linux"))]
    fn voluntary_context_switches() -> Option<u64> {
        None
    }

    /// Production pacing with every call recorded, together with the loop
    /// thread's voluntary context-switch count at that point, so tests can
    /// assert the loop's cadence by counting rather than by timing it.
    struct RecordingPacing {
        inner: SchedulerWake,
        events: StdMutex<Vec<(PaceEvent, Option<u64>)>>,
        /// Set on the first park; lets an observer wait without taking a
        /// lock the loop thread also uses.
        parked: AtomicBool,
    }

    impl RecordingPacing {
        fn new(heartbeat: Duration) -> Self {
            Self {
                inner: SchedulerWake::with_heartbeat(heartbeat),
                events: StdMutex::new(Vec::new()),
                parked: AtomicBool::new(false),
            }
        }

        fn events(&self) -> Vec<(PaceEvent, Option<u64>)> {
            self.events.lock().unwrap().clone()
        }

        fn record(&self, event: PaceEvent) {
            let switches = voluntary_context_switches();
            self.events.lock().unwrap().push((event, switches));
        }
    }

    impl SchedulerPacing for RecordingPacing {
        fn wake_epoch(&self) -> u64 {
            self.inner.wake_epoch()
        }

        fn after_batch(&self) {
            self.record(PaceEvent::AfterBatch);
            self.inner.after_batch();
        }

        fn park(&self, observed: u64, running: &AtomicBool) {
            self.record(PaceEvent::Park);
            self.parked.store(true, Ordering::Release);
            self.inner.park(observed, running);
        }

        fn notify(&self) {
            SchedulerPacing::notify(&self.inner);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn active_scheduler_batches_have_no_fixed_inter_token_sleep() {
        // The regression this guards against paced the loop with a fixed
        // sleep after every decode step. Wall-clock deadlines cannot catch
        // that reliably: on a saturated runner each `yield_now` can cost a
        // full timeslice, as much as the sleep did. Instead count what the
        // loop does between decode steps.
        const TOKENS: u32 = 50;
        let scheduler = Arc::new(Mutex::new(Scheduler::new(SchedulerConfig::default())));
        let id = scheduler.lock().await.enqueue(stub_request(TOKENS)).0;
        // Nothing calls `notify` and the heartbeat outlasts the liveness
        // wait, so a loop that parked while the batch was active would stall
        // and fail the wait below.
        let pacing = Arc::new(RecordingPacing::new(TEST_HEARTBEAT));
        let guard = start_scheduler_loop(scheduler.clone(), None, pacing.clone());

        // The loop parks only once it has run out of work. Polling an atomic
        // (not the scheduler or event mutex) keeps the observer from
        // contending with decode steps.
        wait_until(
            "the scheduler loop to finish the batch and go idle",
            || async { pacing.parked.load(Ordering::Acquire) },
        )
        .await;
        drop(guard);
        assert!(scheduler.lock().await.is_finished(id));

        // One non-delaying `after_batch` per decode step and no park until
        // the work ran out.
        let events = pacing.events();
        let first_park = events
            .iter()
            .position(|(event, _)| *event == PaceEvent::Park)
            .expect("waited for a park");
        let active = &events[..first_park];
        assert!(
            active.len() == TOKENS as usize
                && active
                    .iter()
                    .all(|(event, _)| *event == PaceEvent::AfterBatch),
            "each of the {TOKENS} decode steps should be followed directly by the next \
             with no park while the batch was active; got {:?}",
            events.iter().map(|(event, _)| event).collect::<Vec<_>>()
        );

        // Between the first and last decode step the loop thread must not
        // have blocked: a sleep or wait per token would add at least one
        // voluntary context switch per step. Competing load only causes
        // preemption, which is not counted. Leave slack for an incidental
        // block (for example allocator lock contention with other tests).
        if let (Some((_, Some(first))), Some((_, Some(last)))) = (active.first(), active.last()) {
            let blocked = last - first;
            assert!(
                blocked < u64::from(TOKENS) / 2,
                "scheduler loop blocked {blocked} times across {TOKENS} decode steps; \
                 it appears to sleep or wait between tokens"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn enqueue_notification_wakes_an_idle_scheduler() {
        let scheduler = Arc::new(Mutex::new(Scheduler::new(SchedulerConfig::default())));
        // The heartbeat outlasts LIVENESS_TIMEOUT, so the parked loop can only
        // reach the request in time if `notify` wakes it.
        let wake = Arc::new(SchedulerWake::with_heartbeat(TEST_HEARTBEAT));
        let guard = start_scheduler_loop(scheduler.clone(), None, wake.clone());

        // Wait until the loop has found no work and blocked on the condvar.
        // `parks` is bumped under the wake mutex right before blocking, so
        // once it is observed the `notify` below cannot race ahead of the
        // wait. A loop that polled with a sleep instead of parking would
        // never get past this point.
        wait_until("the idle scheduler loop to park", || async {
            wake.parks() >= 1
        })
        .await;

        let id = scheduler.lock().await.enqueue(stub_request(1)).0;
        wake.notify();

        wait_until("the woken scheduler to finish the request", || async {
            scheduler.lock().await.is_finished(id)
        })
        .await;
        drop(guard);
    }

    #[test]
    fn rendered_chat_prompt_does_not_reapply_tokenizer_special_tokens() {
        use tokenizers::processors::template::TemplateProcessing;
        use tokenizers::AddedToken;

        let mut tokenizer = make_byte_level_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("[BOS]", true)]);
        let bos_id = tokenizer.token_to_id("[BOS]").unwrap();
        let processor = TemplateProcessing::builder()
            .try_single("[BOS] $A")
            .unwrap()
            .special_tokens(vec![("[BOS]", bos_id)])
            .build()
            .unwrap();
        tokenizer.with_post_processor(Some(processor));

        let encoded = encode_rendered_prompt(Some(&tokenizer), "Hello").unwrap();
        assert!(!encoded.is_empty());
        assert_ne!(encoded[0], bos_id);

        let with_post_processor = tokenizer.encode("Hello", true).unwrap();
        assert_eq!(with_post_processor.get_ids()[0], bos_id);
    }

    /// Build a minimal ByteLevel BPE tokenizer that maps each byte 33..=126
    /// ("!".."~") to a single token id. Enough to round-trip ASCII text
    /// through the incremental decoder so we can verify the
    /// suffix-emission rule without depending on a downloaded model.
    fn make_byte_level_tokenizer() -> tokenizers::Tokenizer {
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        let mut vocab: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
        // Same ordering as the synthetic gen script: sorted alphabet.
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort();
        for (i, c) in alphabet.iter().enumerate() {
            vocab.insert(c.to_string(), i as u32);
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .unwrap();
        let mut tk = tokenizers::Tokenizer::new(bpe);
        tk.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
        tk.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tk
    }

    /// Concatenating all per-tick deltas from the incremental decoder
    /// must equal the full-buffer decode at the end. This is the
    /// load-bearing invariant — if it ever breaks we'd be emitting
    /// non-suffix mid-stream which corrupts client UIs.
    #[test]
    fn incremental_decoder_deltas_concat_to_full() {
        let tk = make_byte_level_tokenizer();
        let encoded = tk.encode("Hello, world!", false).unwrap();
        let ids = encoded.get_ids().to_vec();
        assert!(ids.len() >= 5, "expected several tokens, got {ids:?}");

        let mut dec = IncrementalDecoder::new();
        let mut accumulated = String::new();
        for id in &ids {
            let delta = dec.push(*id, format!("[{id}]"), Some(&tk));
            accumulated.push_str(&delta);
        }
        let full = tk.decode(&ids, true).unwrap();
        assert_eq!(accumulated, full);
    }

    /// Without a tokenizer, the decoder must fall back to the
    /// scheduler's per-token string. Lets plumbing tests still produce
    /// visible content even on a binary built without tokenizer.json.
    #[test]
    fn incremental_decoder_falls_back_when_no_tokenizer() {
        let mut dec = IncrementalDecoder::new();
        let d1 = dec.push(7, "alpha".into(), None);
        let d2 = dec.push(9, "beta".into(), None);
        assert_eq!(d1, "alpha");
        assert_eq!(d2, "beta");
    }

    async fn read_json_response(response: Response) -> (StatusCode, String, serde_json::Value) {
        let status = response.status();
        let content_type = response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        (status, content_type, json)
    }

    fn test_state(chat_format: ChatFormat, require_model_assets: bool) -> Arc<Mutex<AppState>> {
        Arc::new(Mutex::new(AppState {
            model_id: "test-model".into(),
            binary: None,
            engine: None,
            scheduler: Arc::new(Mutex::new(Scheduler::new(SchedulerConfig::default()))),
            default_max_tokens: 16,
            scheduler_wake: Arc::new(SchedulerWake::default()),
            tokenizer: None,
            chat_format: Arc::new(chat_format),
            require_model_assets,
        }))
    }

    #[tokio::test]
    async fn router_returns_json_error_for_malformed_json_missing_messages_unknown_route_and_template_exception(
    ) {
        use axum::body::Body;
        use axum::http::Request;
        use tower::ServiceExt;

        let app = router(test_state(ChatFormat::default(), false));
        let (status, ct, body) = read_json_response(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from("{not json"))
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(ct.starts_with("application/json"), "{ct}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"].get("param").is_some());
        assert!(body["error"].get("code").is_some());

        let (status, ct, body) = read_json_response(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"model":"test-model"}"#))
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(ct.starts_with("application/json"), "{ct}");
        assert_eq!(body["error"]["type"], "invalid_request_error");

        let (status, ct, body) = read_json_response(
            app.oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/does-not-exist")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(ct.starts_with("application/json"), "{ct}");
        assert_eq!(body["error"]["type"], "not_found");

        let format = ChatFormat::parse(
            br#"{"chat_template": "{{ raise_exception('roles must alternate') }}"}"#,
        )
        .unwrap();
        let app = router(test_state(format, true));
        let (status, ct, body) = read_json_response(
            app.oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(ct.starts_with("application/json"), "{ct}");
        assert_eq!(body["error"]["type"], "model_input_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("roles must alternate"),
            "{body}"
        );
    }
}
