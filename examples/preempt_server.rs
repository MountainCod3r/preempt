//! `preempt_server` — serve Gemma 3 behind the preemptible runtime as an HTTP
//! model server (OpenAI-compatible completions + chat, with SSE streaming).
//!
//! Each request forks the shared base backend (copy-on-write weights, fresh KV
//! cache) and drives a preemptible `Session`; the runtime's layer-granularity
//! poll loop is what yields each token.
//!
//! Endpoints:
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/completions      { prompt, max_tokens?, temperature?, stream? }
//!   POST /v1/chat/completions { messages, max_tokens?, temperature?, stream? }
//!
//! Usage:
//!   preempt_server --model <dir> --tokenizer <path> [--device cuda|cpu] \
//!                  [--host 0.0.0.0] [--port 8080]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use preempt::*;
use serde::Deserialize;
use tokio_stream::wrappers::UnboundedReceiverStream;

const MODEL_ID: &str = "gemma-3-27b-it";

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------

struct Config {
    model_dir: PathBuf,
    tokenizer: PathBuf,
    device: String,
    host: String,
    port: u16,
}

fn parse_args() -> Config {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = Config {
        model_dir: PathBuf::new(),
        tokenizer: PathBuf::new(),
        device: "cuda".into(),
        host: "0.0.0.0".into(),
        port: 8080,
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                cfg.model_dir = args[i + 1].clone().into();
                i += 1;
            }
            "--tokenizer" => {
                cfg.tokenizer = args[i + 1].clone().into();
                i += 1;
            }
            "--device" => {
                cfg.device = args[i + 1].clone();
                i += 1;
            }
            "--host" => {
                cfg.host = args[i + 1].clone();
                i += 1;
            }
            "--port" => {
                cfg.port = args[i + 1].parse().expect("invalid --port");
                i += 1;
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }
    assert!(!cfg.model_dir.as_os_str().is_empty(), "--model is required");
    assert!(!cfg.tokenizer.as_os_str().is_empty(), "--tokenizer is required");
    cfg
}

// ---------------------------------------------------------------------------
// request/response
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Content,
}

/// Message content: plain text, or an array of parts (text / image_url) for
/// multimodal messages. The text-only Gemma backend consumes the text parts;
/// image parts are accepted and ignored (no vision tower is loaded).
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Content {
    fn text(&self) -> String {
        match self {
            Content::Text(s) => s.clone(),
            Content::Parts(parts) => parts
                .iter()
                .filter(|p| p.kind == "text")
                .filter_map(|p| p.text.clone())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Deserialize)]
#[allow(dead_code)] // image_url is accepted (multimodal API) but ignored by the text-only backend
struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default, rename = "image_url")]
    image_url: Option<ImageUrl>,
}

#[derive(Deserialize)]
struct ImageUrl {
    #[allow(dead_code)]
    url: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default)]
    stream: bool,
}

fn default_max_tokens() -> usize {
    64
}
fn default_temperature() -> f32 {
    0.0
}

// ---------------------------------------------------------------------------
// app state
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AppState {
    base: Arc<Mutex<GemmaBackend>>,
    tokenizer: Arc<tokenizers::Tokenizer>,
}

fn load_backend(cfg: &Config) -> GemmaBackend {
    let gemma = GemmaConfig::gemma3_27b();
    match cfg.device.as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => GemmaBackend::from_safetensors_cuda(&cfg.model_dir, gemma, 0)
            .expect("failed to load model on CUDA"),
        _ => GemmaBackend::from_safetensors_bf16(&cfg.model_dir, gemma)
            .expect("failed to load model on CPU"),
    }
}

// ---------------------------------------------------------------------------
// tokenization
// ---------------------------------------------------------------------------

/// Apply Gemma 3's chat template (assistant -> model role) and return token ids.
fn chat_ids(tok: &tokenizers::Tokenizer, messages: &[ChatMessage]) -> Vec<u32> {
    let bos = tok.token_to_id("<bos>").unwrap_or(2);
    let sot = tok.token_to_id("<start_of_turn>").unwrap_or(105);
    let eot = tok.token_to_id("<end_of_turn>").unwrap_or(106);

    let enc = |s: &str| -> Vec<u32> {
        tok.encode(s, false)
            .map(|e| e.get_ids().to_vec())
            .unwrap_or_default()
    };

    let mut ids = vec![bos];
    for m in messages {
        let role = if m.role == "assistant" { "model" } else { m.role.as_str() };
        ids.push(sot);
        ids.extend(enc(&format!("{role}\n")));
        ids.extend(enc(m.content.text().trim()));
        ids.push(eot);
    }
    // generation prompt
    ids.push(sot);
    ids.extend(enc("model\n"));
    ids
}

// ---------------------------------------------------------------------------
// generation core (synchronous; runs inside spawn_blocking)
// ---------------------------------------------------------------------------

struct GenOut {
    text: String,
}

/// Fork the base backend and run a preemptible decode; `on_token` fires for each
/// sampled token (for streaming).
fn generate(
    state: &AppState,
    ids: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    mut on_token: impl FnMut(u32),
) -> GenOut {
    let backend = state.base.lock().expect("base backend poisoned").fork();
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let mut session = Session::new(
        0,
        backend,
        ids,
        SessionConfig {
            max_new_tokens: max_tokens,
            temperature,
            seed,
        },
    )
    .with_eos(106);

    loop {
        match session.step() {
            Yield::Token { id } => on_token(id),
            Yield::Finished => break,
            _ => {}
        }
    }

    let tokens = session.generated().to_vec();
    let text = state.tokenizer.decode(&tokens, true).unwrap_or_default();
    GenOut { text }
}

// ---------------------------------------------------------------------------
// handlers
// ---------------------------------------------------------------------------

async fn health() -> &'static str {
    "ok"
}

async fn list_models() -> impl IntoResponse {
    Json(serde_json::json!({
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model"}],
    }))
}

/// Gemma 3 chat template (Jinja), from the model's `chat_template.json`.
const GEMMA_CHAT_TEMPLATE: &str = r#"{{ bos_token }}
{%- if messages[0]['role'] == 'system' -%}
    {%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}
    {%- set loop_messages = messages[1:] -%}
{%- else -%}
    {%- set first_user_prefix = "" -%}
    {%- set loop_messages = messages -%}
{%- endif -%}
{%- for message in loop_messages -%}
    {%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}
    {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else "") }}
    {{ message['content'] | trim }}
    {{ '<end_of_turn>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{ '<start_of_turn>model\n' }}
{%- endif -%}
"#;

async fn chat_template() -> impl IntoResponse {
    Json(serde_json::json!({
        "model": MODEL_ID,
        "template": GEMMA_CHAT_TEMPLATE,
    }))
}

fn chunk_json(content: &str) -> String {
    serde_json::json!({
        "id": "preempt",
        "object": "chat.completion.chunk",
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}],
    })
    .to_string()
}

fn done_json() -> String {
    serde_json::json!({
        "id": "preempt",
        "object": "chat.completion.chunk",
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })
    .to_string()
}

async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> impl IntoResponse {
    let ids: Vec<u32> = state
        .tokenizer
        .encode(req.prompt.as_str(), true)
        .map(|e| e.get_ids().to_vec())
        .unwrap_or_default();

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, axum::Error>>();
        let state2 = state.clone();
        tokio::task::spawn_blocking(move || {
            generate(&state2, ids, req.max_tokens, req.temperature, |id| {
                let text = state2.tokenizer.decode(&[id], true).unwrap_or_default();
                let _ = tx.send(Ok(Event::default().data(chunk_json(&text))));
            });
            let _ = tx.send(Ok(Event::default().data(done_json())));
            let _ = tx.send(Ok(Event::default().data("[DONE]")));
        });
        Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let state2 = state.clone();
        let out = tokio::task::spawn_blocking(move || {
            generate(&state2, ids, req.max_tokens, req.temperature, |_| {})
        })
        .await
        .unwrap_or_else(|_| GenOut { text: String::new() });
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "id": "preempt",
                "object": "text_completion",
                "model": MODEL_ID,
                "choices": [{"index": 0, "text": out.text, "finish_reason": "stop"}],
            })),
        )
            .into_response()
    }
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> impl IntoResponse {
    let ids = chat_ids(&state.tokenizer, &req.messages);

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, axum::Error>>();
        let state2 = state.clone();
        tokio::task::spawn_blocking(move || {
            generate(&state2, ids, req.max_tokens, req.temperature, |id| {
                let text = state2.tokenizer.decode(&[id], true).unwrap_or_default();
                let _ = tx.send(Ok(Event::default().data(chunk_json(&text))));
            });
            let _ = tx.send(Ok(Event::default().data(done_json())));
            let _ = tx.send(Ok(Event::default().data("[DONE]")));
        });
        Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let state2 = state.clone();
        let out = tokio::task::spawn_blocking(move || {
            generate(&state2, ids, req.max_tokens, req.temperature, |_| {})
        })
        .await
        .unwrap_or_else(|_| GenOut { text: String::new() });
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "id": "preempt",
                "object": "chat.completion",
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": out.text},
                    "finish_reason": "stop",
                }],
            })),
        )
            .into_response()
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() {
    let cfg = parse_args();
    println!("loading model from {} (device={})...", cfg.model_dir.display(), cfg.device);
    let backend = load_backend(&cfg);
    let tokenizer = tokenizers::Tokenizer::from_file(&cfg.tokenizer)
        .expect("failed to load tokenizer");
    let state = AppState {
        base: Arc::new(Mutex::new(backend)),
        tokenizer: Arc::new(tokenizer),
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat_template", get(chat_template))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse().expect("bad addr");
    println!("preempt server listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind failed");
    axum::serve(listener, app).await.expect("server error");
}
