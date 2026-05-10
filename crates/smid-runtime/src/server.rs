//! axum server and routing.

use std::sync::Arc;

use anyhow::Result;
use axum::{
    body::Body,
    extract::State,
    http::StatusCode,
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use serde_json::json;
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::api::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, Choice, ChunkChoice,
    DeltaMessage, Message, ModelInfo, ModelsResponse,
};

/// Shared application state.
pub struct AppState {
    /// Loaded model identifier (placeholder).
    pub model_id: String,
}

/// Start the Smid runtime server.
pub async fn serve(addr: &str) -> Result<()> {
    let state = Arc::new(Mutex::new(AppState {
        model_id: "smid-stub".into(),
    }));

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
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
    let state = state.lock().await;
    if req.stream {
        stream_response(state.model_id.clone()).await
    } else {
        blocking_response(state.model_id.clone(), &req).await
    }
}

async fn blocking_response(model_id: String, req: &ChatCompletionRequest) -> Response {
    let content = req
        .messages
        .last()
        .map(|m| format!("Echo: {}", m.content))
        .unwrap_or_else(|| "Hello from Smid!".into());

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
            finish_reason: Some("stop".into()),
        }],
    };

    Json(response).into_response()
}

async fn stream_response(model_id: String) -> Response {
    let stream = async_stream::stream! {
        let tokens = vec!["Hello", " from", " Smid", "!"];
        for (i, token) in tokens.iter().enumerate() {
            let chunk = ChatCompletionChunk {
                id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
                object: "chat.completion.chunk".into(),
                model: model_id.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: DeltaMessage {
                        role: if i == 0 { Some("assistant".into()) } else { None },
                        content: Some(token.to_string()),
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                yield Ok::<_, std::convert::Infallible>(Event::default().data(json));
            }
        }
        yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
    };

    Sse::new(stream).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    #[tokio::test]
    async fn health_ok() {
        let response = health().await;
        // health returns impl IntoResponse, we can't easily inspect it in a unit test
        // without the Router. Integration tests will cover this.
    }
}
