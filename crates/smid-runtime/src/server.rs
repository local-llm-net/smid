//! axum server and routing.

use std::sync::Arc;

use anyhow::Result;
use axum::{
    extract::State,
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use serde_json::json;
use tokio::sync::Mutex;
use tokio::time::{interval, Duration};
use tracing::{info, warn};

use crate::api::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, Choice, ChunkChoice,
    DeltaMessage, Message, ModelInfo, ModelsResponse, ValidateFingerprintRequest,
    ValidateFingerprintResponse,
};
use crate::engine::Engine;
use crate::scheduler::{RequestId, Scheduler, SchedulerConfig, SchedulerHandle};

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
}

/// Start the Smid runtime server.
///
/// Phase 1: loads the `.smid` binary, compiles an Engine, starts the
/// scheduler loop with real forward passes, and serves the OpenAI-compatible API.
pub async fn serve(
    addr: &str,
    binary: Option<smid_ir::binary::SmidBinaryArchive>,
) -> Result<()> {
    let (archive, model_id, kernel_count, weight_count) = match binary {
        Some(ref b) => {
            let meta = b.metadata();
            let id = meta.model_name.to_string();
            let k = meta.kernel_entries.len();
            let w = meta.weight_entries.len();
            (Some(id.clone()), id, k, w)
        }
        None => {
            warn!("no .smid binary provided; serving in stub mode");
            (None, "smid-stub".to_string(), 0, 0)
        }
    };

    info!(
        "loaded .smid binary: model={}, kernels={}, weights={}",
        model_id, kernel_count, weight_count
    );

    // Build an Engine from the binary (cpu fallback if no GPU).
    let engine: Option<Arc<Engine>> = match archive.as_ref().and_then(|id| binary.as_ref().map(|b| (id, b))) {
        Some((_, b)) => {
            match Engine::from_binary(b) {
                Ok(e) => {
                    info!("engine compiled: {} kernels available", e.num_kernels());
                    Some(Arc::new(e))
                }
                Err(e) => {
                    warn!("failed to compile engine from binary: {}. using stub mode.", e);
                    None
                }
            }
        }
        None => None,
    };

    let scheduler = Arc::new(Mutex::new(Scheduler::new(SchedulerConfig::default())));
    let scheduler_clone = scheduler.clone();
    let engine_clone = engine.clone();

    // Spawn the scheduler loop: composes batches and generates tokens every 10ms.
    tokio::spawn(async move {
        let mut tick = interval(Duration::from_millis(10));
        loop {
            tick.tick().await;
            let mut sched = scheduler_clone.lock().await;
            let batch = sched.step();
            if !batch.requests.is_empty() {
                sched.generate_tokens(&batch, &engine_clone);
            }
        }
    });

    let state = Arc::new(Mutex::new(AppState {
        model_id,
        binary,
        engine,
        scheduler,
    }));

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/smid/validate-fingerprint", post(validate_fingerprint))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("Smid runtime listening on {}", addr);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health() -> impl IntoResponse {
    Json(json!({"status": "ok"}))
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
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let sched_handle = {
        let state = state.lock().await;
        state.scheduler.clone()
    };

    let (id, rx) = {
        let mut sched = sched_handle.lock().await;
        sched.enqueue(req)
    };

    if rx.is_some() {
        stream_response(id.0, rx.unwrap()).await
    } else {
        blocking_response(id.0, sched_handle).await
    }
}

async fn blocking_response(id: u64, sched_handle: SchedulerHandle) -> Response {
    let tokens: Vec<String> = Vec::new();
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

    let content = format!("Generated {} tokens for request {}", tokens.len(), id);

    let response = ChatCompletionResponse {
        id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
        object: "chat.completion".into(),
        model: "smid-model".into(),
        choices: vec![Choice {
            index: 0,
            message: Message {
                role: "assistant".into(),
                content,
            },
            finish_reason: Some("stop".into()),
        }],
    };

    Json(response).into_response()
}

async fn stream_response(_id: u64, mut rx: tokio::sync::mpsc::Receiver<String>) -> Response {
    let model_id = "smid-model".to_string();
    let stream = async_stream::stream! {
        let mut i = 0u32;
        while let Some(token) = rx.recv().await {
            if token == "[DONE]" {
                yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
                break;
            }
            let chunk = ChatCompletionChunk {
                id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
                object: "chat.completion.chunk".into(),
                model: model_id.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: DeltaMessage {
                        role: if i == 0 { Some("assistant".into()) } else { None },
                        content: Some(token),
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                yield Ok::<_, std::convert::Infallible>(Event::default().data(json));
            }
            i += 1;
        }
    };

    Sse::new(stream).into_response()
}

async fn validate_fingerprint(Json(req): Json<ValidateFingerprintRequest>) -> impl IntoResponse {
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

        let actual_hash = blake3::hash(output.output_text.as_bytes()).to_hex().to_string();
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn health_ok() {
        let _ = health().await;
    }
}
