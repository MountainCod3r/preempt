//! `preempt_server` — serve Gemma 3 through the *preemptible* runtime as an HTTP
//! model server (OpenAI-compatible completions + chat, with SSE streaming).
//!
//! The chat endpoint is **preemptible**: each conversation holds a persistent
//! `Session` (KV cache survives across turns, no re-prefill), driven by a
//! background engine that steps sessions layer-by-layer. A new message that
//! arrives mid-generation interrupts the running generation and the decision
//! gate chooses **fold** (inject the new message into the current path) vs
//! **branch** (fork a divergent path). Both paths stream tokens, tagged with a
//! branch id, so a client can render them side-by-side.
//!
//! Endpoints:
//!   GET  /health, /v1/models, /v1/chat_template
//!   POST /v1/completions       (stateless, single-shot)
//!   POST /v1/chat/completions  (preemptible; body: {conversation, messages, ...})
//!
//! Usage:
//!   preempt_server --model <dir> --tokenizer <path> [--device cuda|cpu]
//!                  [--gate-model <fork.onnx> --gate-tokenizer <tok.json>]
//!                  [--host 0.0.0.0] [--port 8080]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use preempt::*;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;

const MODEL_ID: &str = "gemma-3-27b-it";

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------

struct Config {
    model_dir: PathBuf,
    tokenizer: PathBuf,
    device: String,
    /// Model size: "27b" (default) or "4b".
    size: String,
    host: String,
    port: u16,
    gate_model: String,
    gate_tokenizer: String,
}

fn parse_args() -> Config {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = Config {
        model_dir: PathBuf::new(),
        tokenizer: PathBuf::new(),
        device: "cuda".into(),
        size: "27b".into(),
        host: "0.0.0.0".into(),
        port: 8080,
        gate_model: String::new(),
        gate_tokenizer: String::new(),
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { cfg.model_dir = args[i + 1].clone().into(); i += 1; }
            "--tokenizer" => { cfg.tokenizer = args[i + 1].clone().into(); i += 1; }
            "--device" => { cfg.device = args[i + 1].clone(); i += 1; }
            "--size" => { cfg.size = args[i + 1].clone(); i += 1; }
            "--host" => { cfg.host = args[i + 1].clone(); i += 1; }
            "--port" => { cfg.port = args[i + 1].parse().expect("invalid --port"); i += 1; }
            "--gate-model" => { cfg.gate_model = args[i + 1].clone(); i += 1; }
            "--gate-tokenizer" => { cfg.gate_tokenizer = args[i + 1].clone(); i += 1; }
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
#[allow(dead_code)]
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
#[allow(dead_code)] // temperature is accepted for API compat; generation is greedy
struct ChatRequest {
    /// Conversation id; conversations are created on first use. May also be
    /// supplied via the `x-conversation-id` header (the OpenCode plugin keys it
    /// to the session id).
    #[serde(default = "default_conversation")]
    conversation: String,
    messages: Vec<ChatMessage>,
    #[serde(default = "default_temperature")]
    temperature: f32,
    /// Stream format: `"preempt"` (default, branch-tagged) or `"openai"`
    /// (standard OpenAI-compatible chunks; main branch only).
    #[serde(default = "default_format")]
    format: String,
    /// Accepted for OpenAI API compat (ignored; the chat endpoint always streams).
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct CompletionRequest {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default)]
    stream: bool,
}

/// A control operation on a conversation: `pause`, `resume`, or `abort`.
#[derive(Deserialize)]
struct ConversationControl {
    action: String,
}

fn default_conversation() -> String {
    "default".to_string()
}
fn default_max_tokens() -> usize {
    64
}
fn default_temperature() -> f32 {
    0.0
}
fn default_format() -> String {
    "preempt".to_string()
}

// ---------------------------------------------------------------------------
// stream chunk (custom SSE protocol)
// ---------------------------------------------------------------------------

/// One streamed event: a token delta (`c` = content, `r` = reasoning), a new
/// branch announcement (`new`), or a done marker (`done`), tagged with `b`.
#[derive(Serialize, Clone)]
struct Chunk {
    b: u32,
    #[serde(skip_serializing_if = "String::is_empty")]
    c: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    r: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    new: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    done: bool,
}

// ---------------------------------------------------------------------------
// chat engine
// ---------------------------------------------------------------------------

struct SessionState {
    session: Session<GemmaBackend>,
    control: Control,
    branch: u32,
    /// Number of `generated()` tokens already streamed (so injected tokens are
    /// not re-streamed).
    streamed: usize,
    finished: bool,
}

struct Conversation {
    stream: broadcast::Sender<Chunk>,
    main: SessionState,
    branches: Vec<SessionState>,
    /// True while a response is actively being generated (a new message then
    /// interrupts + deliberates); false when idle.
    generating: bool,
    /// The seq length at the start of the current response (the turn boundary),
    /// used as the truncation target for `abandon`.
    response_start: usize,
    /// When the last client stopped listening mid-generation, if any (used to
    /// abandon a generation whose client disconnected).
    no_listeners_since: Option<Instant>,
    /// True while the generation is parked (pause); `step_all` skips it.
    paused: bool,
}

/// How long a generation keeps running after its last client disconnects before
/// it is abandoned. Gives a quick "stop then steer" a chance to still hit the
/// fold/branch/abandon gate instead of being rolled back first.
const DISCONNECT_GRACE: Duration = Duration::from_millis(500);

impl Conversation {
    /// Abandon the current generation: roll back to the turn boundary and free
    /// the abandoned response's KV cache. The conversation stays alive for the
    /// next message.
    fn abandon(&mut self) {
        self.main.session.truncate_to(self.response_start);
        self.main.finished = true;
        self.branches.clear();
        self.generating = false;
        self.no_listeners_since = None;
    }
}

struct ChatEngine {
    base: Arc<Mutex<GemmaBackend>>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    gate: Arc<dyn Gate>,
    convs: HashMap<String, Conversation>,
    next_branch: u32,
}

fn session_config() -> SessionConfig {
    SessionConfig {
        // Generous budget; turns end at EOS (token 106), not this cap.
        max_new_tokens: 4096,
        temperature: 0.0,
        seed: 0,
    }
}

impl ChatEngine {
    /// Tokenize a user message wrapped in the Gemma 3 chat template. When
    /// `close_previous` is set (interrupting a running generation), an
    /// `<end_of_turn>` is prepended to close the model's unfinished turn before
    /// the new user turn.
    fn tokenize_user_turn(&self, text: &str, close_previous: bool) -> Vec<u32> {
        let sot = self.tokenizer.token_to_id("<start_of_turn>").unwrap_or(105);
        let eot = self.tokenizer.token_to_id("<end_of_turn>").unwrap_or(106);
        let enc = |s: &str| -> Vec<u32> {
            self.tokenizer
                .encode(s, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default()
        };
        let mut ids = Vec::new();
        if close_previous {
            ids.push(eot);
            ids.extend(enc("\n"));
        }
        ids.push(sot);
        ids.extend(enc("user\n"));
        ids.extend(enc(text.trim()));
        ids.push(eot);
        ids.extend(enc("\n"));
        ids.push(sot);
        ids.extend(enc("model\n"));
        ids
    }

    /// Ensure a conversation exists, returning a fresh receiver to its stream.
    fn ensure(&mut self, conv: String) -> broadcast::Receiver<Chunk> {
        if !self.convs.contains_key(&conv) {
            let (tx, _) = broadcast::channel(128);
            let backend = self.base.lock().expect("base poisoned").fork();
            // Empty prompt placeholder; the first message is injected below.
            let session = Session::new(0, backend, vec![2], session_config()).with_eos(106);
            self.convs.insert(
                conv.clone(),
                Conversation {
                    stream: tx.clone(),
                    main: SessionState {
                        session,
                        control: Control::new(),
                        branch: 0,
                        streamed: 0,
                        finished: false,
                    },
                    branches: Vec::new(),
                    generating: false,
                    response_start: 1, // the initial prompt (BOS) is one token
                    no_listeners_since: None,
                    paused: false,
                },
            );
        }
        self.convs[&conv].stream.subscribe()
    }

    /// Handle a new user message: if a response is being generated, interrupt it
    /// and consult the gate (fold / branch / abandon); otherwise just fold it in.
    fn handle_message(&mut self, conv: String, text: String) -> broadcast::Receiver<Chunk> {
        let rx = self.ensure(conv.clone());

        // Phase 1: read conversation state (immutable borrow).
        let (generating, response_start) = {
            let c = self.convs.get(&conv).unwrap();
            (c.generating, c.response_start)
        };

        // Phase 2: deliberate (if a response is being generated).
        let mut close_previous = generating;
        let mut action = Action::Inject;
        if generating {
            let context = Context {
                generated_tokens: self.convs.get(&conv).unwrap().main.session.generated().to_vec(),
            };
            let question = Deliberation {
                prompt: format!(
                    "New message arrived mid-generation: \"{}\". Should the agent \
                     fold this into its current path, fork a divergent branch, or \
                     abandon the current path?",
                    text
                ),
                inject: None,
            };
            action = self.gate.decide(&question, &context).action;
            if matches!(action, Action::Abandon) {
                // The abandoned response is dropped, so there's nothing to close.
                close_previous = false;
            }
        }

        // Phase 3: act (mutable borrow).
        let tokens = self.tokenize_user_turn(&text, close_previous);
        let conv_ref = self.convs.get_mut(&conv).unwrap();

        if generating {
            conv_ref.main.control.request_preempt(1);
            match action {
                Action::Branch => {
                    // Fork the pre-interrupt state: the branch continues WITHOUT
                    // the new message, exploring the "what if we didn't fold" path.
                    let branch_id = self.next_branch;
                    self.next_branch += 1;
                    let branch_session = conv_ref.main.session.fork(branch_id as u64);
                    let _ = conv_ref.stream.send(Chunk {
                        b: branch_id,
                        c: String::new(),
                        r: String::new(),
                        new: true,
                        done: false,
                    });
                    conv_ref.branches.push(SessionState {
                        session: branch_session,
                        control: Control::new(),
                        branch: branch_id,
                        streamed: 0,
                        finished: false,
                    });
                }
                Action::Abandon => {
                    // Roll back to the turn boundary, dropping the abandoned
                    // response's KV cache + residual.
                    conv_ref.main.session.truncate_to(response_start);
                }
                Action::Inject => {}
            }
        }

        // Fold the new message into the current path regardless.
        conv_ref.main.session.inject(&tokens);
        conv_ref.main.session.resume();
        conv_ref.main.finished = false;
        conv_ref.paused = false;
        conv_ref.no_listeners_since = None;
        conv_ref.response_start = conv_ref.main.session.tokens().len();
        conv_ref.generating = true;

        rx
    }

    /// Advance every live session one step (one layer / embed / sample),
    /// streaming new tokens. Skips paused conversations and abandons a
    /// generation whose client disconnected.
    fn step_all(&mut self) {
        for conv in self.convs.values_mut() {
            if conv.paused {
                continue;
            }

            // Abandon on disconnect: a generation with no client listening for
            // a grace period is rolled back to the turn boundary and freed.
            if conv.generating && conv.stream.receiver_count() == 0 {
                match conv.no_listeners_since {
                    None => {
                        conv.no_listeners_since = Some(Instant::now());
                        continue;
                    }
                    Some(t) if t.elapsed() < DISCONNECT_GRACE => continue,
                    Some(_) => {
                        conv.abandon();
                        continue;
                    }
                }
            } else {
                conv.no_listeners_since = None;
            }

            let tx = conv.stream.clone();
            if step_session(&mut conv.main, &tx, &self.tokenizer) {
                conv.generating = false;
            }
            for b in conv.branches.iter_mut() {
                step_session(b, &tx, &self.tokenizer);
            }
        }
    }
}

fn step_session(
    st: &mut SessionState,
    tx: &broadcast::Sender<Chunk>,
    tok: &tokenizers::Tokenizer,
) -> bool {
    if st.finished {
        return false;
    }
    match st.session.run(&st.control, TimeBudget::none()) {
        Yield::Token { id } => {
            let text = tok.decode(&[id], true).unwrap_or_default();
            let _ = tx.send(Chunk {
                b: st.branch,
                c: text,
                r: String::new(),
                new: false,
                done: false,
            });
            st.streamed = st.session.generated().len();
            false
        }
        Yield::Finished => {
            st.finished = true;
            let _ = tx.send(Chunk {
                b: st.branch,
                c: String::new(),
                r: String::new(),
                new: false,
                done: true,
            });
            true
        }
        Yield::Preempted => {
            // The interrupt was applied in `handle_message` (inject/fork); just
            // clear the flag and continue.
            st.control.clear();
            false
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// gate loading
// ---------------------------------------------------------------------------

#[cfg(feature = "ort")]
fn load_gate(cfg: &Config, tok: Arc<tokenizers::Tokenizer>) -> Arc<dyn Gate> {
    if !cfg.gate_model.is_empty() && !cfg.gate_tokenizer.is_empty() {
        let tok2 = tok.clone();
        match OrtGate::from_files(&cfg.gate_model, &cfg.gate_tokenizer) {
            Ok(gate) => {
                eprintln!("using OrtGate: {}", cfg.gate_model);
                return Arc::new(gate.with_renderer(Arc::new(move |ctx: &Context| {
                    tok2.decode(&ctx.generated_tokens, true).unwrap_or_default()
                })));
            }
            Err(e) => eprintln!("failed to load OrtGate ({e}); falling back to StubGate"),
        }
    }
    eprintln!("using StubGate (keyword heuristic)");
    Arc::new(StubGate::new())
}

#[cfg(not(feature = "ort"))]
fn load_gate(_cfg: &Config, _tok: Arc<tokenizers::Tokenizer>) -> Arc<dyn Gate> {
    Arc::new(StubGate::new())
}

// ---------------------------------------------------------------------------
// app state + handlers
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AppState {
    engine: Arc<Mutex<ChatEngine>>,
    tokenizer: Arc<tokenizers::Tokenizer>,
}

fn load_backend(cfg: &Config) -> GemmaBackend {
    let gemma = match cfg.size.as_str() {
        "4b" => GemmaConfig::gemma3_4b(),
        _ => GemmaConfig::gemma3_27b(),
    };
    match cfg.device.as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => GemmaBackend::from_safetensors_cuda(&cfg.model_dir, gemma, 0)
            .expect("failed to load model on CUDA"),
        _ => GemmaBackend::from_safetensors_bf16(&cfg.model_dir, gemma)
            .expect("failed to load model on CPU"),
    }
}

async fn health() -> &'static str {
    "ok"
}

async fn list_models() -> impl IntoResponse {
    Json(serde_json::json!({
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model"}],
    }))
}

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

// Pause / resume / abort a conversation's generation. Lets a client (e.g. the
// OpenCode plugin) map stop/steer onto the runtime's preemption primitives
// without holding an in-flight HTTP stream.
async fn conversation_control(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<ConversationControl>,
) -> impl IntoResponse {
    let mut engine = state.engine.lock().expect("engine poisoned");
    let Some(conv) = engine.convs.get_mut(&id) else {
        return (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": "no such conversation"})))
            .into_response();
    };
    match req.action.as_str() {
        "pause" => conv.paused = true,
        "resume" => conv.paused = false,
        "abort" => conv.abandon(),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "unknown action"})),
            )
                .into_response();
        }
    }
    Json(serde_json::json!({"conversation": id, "ok": true})).into_response()
}

// Preemptible chat: the last user message is sent to the conversation's session
// (interrupting any running generation); the response streams SSE chunks.
async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatRequest>,
) -> impl IntoResponse {
    let text = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.text())
        .unwrap_or_default();

    // Stable conversation id: the body field wins, else the per-session header
    // (the OpenCode plugin sets `x-conversation-id` = session id).
    let conversation = if req.conversation == "default" {
        headers
            .get("x-conversation-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string())
            .unwrap_or(req.conversation)
    } else {
        req.conversation.clone()
    };

    // OpenAI-compatible streaming when the client asks for it (body field or
    // the `x-preempt-format` header).
    let openai = req.format == "openai"
        || headers
            .get("x-preempt-format")
            .and_then(|v| v.to_str().ok())
            .map(|s| s == "openai")
            .unwrap_or(false);

    let rx = {
        let mut engine = state.engine.lock().expect("engine poisoned");
        engine.handle_message(conversation.clone(), text)
    };

    if openai {
        // Standard OpenAI chunk stream: main branch (b == 0) only; branches are
        // dropped (OpenCode has no notion of a speculative side-path).
        let mut main_done = false;
        let stream = BroadcastStream::new(rx).map_while(move |item| {
            if main_done {
                return None;
            }
            let chunk = match item {
                Ok(c) => c,
                Err(_) => return None,
            };
            if chunk.b != 0 {
                // Branch token: skip without emitting anything (keep streaming).
                return Some(Ok::<Event, std::convert::Infallible>(Event::default().comment("")));
            }
            if chunk.done {
                main_done = true;
                Some(Ok::<Event, std::convert::Infallible>(
                    Event::default().data(openai_chunk("", Some("stop"))),
                ))
            } else if chunk.c.is_empty() {
                Some(Ok::<Event, std::convert::Infallible>(Event::default().comment("")))
            } else {
                Some(Ok::<Event, std::convert::Infallible>(
                    Event::default().data(openai_chunk(&chunk.c, None)),
                ))
            }
        });
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    // Research protocol: branch-tagged chunks (main + branches in parallel).
    let mut main_done = false;
    let stream = BroadcastStream::new(rx).map_while(move |item| {
        if main_done {
            return None;
        }
        let chunk = match item {
            Ok(c) => c,
            Err(_) => return None,
        };
        let payload = serde_json::to_string(&chunk).unwrap_or_default();
        if chunk.b == 0 && chunk.done {
            main_done = true;
        }
        Some(Ok::<Event, std::convert::Infallible>(Event::default().data(payload)))
    });

    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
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
            let backend = state2.engine.lock().unwrap().base.lock().unwrap().fork();
            let mut session = Session::new(0, backend, ids, session_config()).with_eos(106);
            loop {
                match session.step() {
                    Yield::Token { id } => {
                        let text = state2.tokenizer.decode(&[id], true).unwrap_or_default();
                        let _ = tx.send(Ok(Event::default().data(chunk_json(&text))));
                    }
                    Yield::Finished => {
                        let _ = tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    _ => {}
                }
            }
        });
        Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let state2 = state.clone();
        let text = tokio::task::spawn_blocking(move || {
            let backend = state2.engine.lock().unwrap().base.lock().unwrap().fork();
            let mut session = Session::new(0, backend, ids, session_config()).with_eos(106);
            loop {
                match session.step() {
                    Yield::Finished => break,
                    _ => {}
                }
            }
            state2.tokenizer.decode(session.generated(), true).unwrap_or_default()
        })
        .await
        .unwrap_or_default();
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "id": "preempt",
                "object": "text_completion",
                "model": MODEL_ID,
                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            })),
        )
            .into_response()
    }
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

/// OpenAI-compatible streaming chunk; `finish_reason: "stop"` on the final delta.
fn openai_chunk(content: &str, finish_reason: Option<&str>) -> String {
    let fr = finish_reason
        .map(|s| serde_json::Value::String(s.to_string()))
        .unwrap_or(serde_json::Value::Null);
    serde_json::json!({
        "id": "preempt",
        "object": "chat.completion.chunk",
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": fr}],
    })
    .to_string()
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
    let tok = Arc::new(tokenizer);
    let gate = load_gate(&cfg, tok.clone());

    let engine = Arc::new(Mutex::new(ChatEngine {
        base: Arc::new(Mutex::new(backend)),
        tokenizer: tok.clone(),
        gate,
        convs: HashMap::new(),
        next_branch: 1,
    }));

    // Background engine: step sessions continuously (cooperative scheduling).
    let engine2 = engine.clone();
    tokio::spawn(async move {
        loop {
            {
                let mut e = engine2.lock().unwrap();
                e.step_all();
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    });

    let state = AppState {
        engine,
        tokenizer: tok,
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat_template", get(chat_template))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/conversations/:id/control", post(conversation_control))
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse().expect("bad addr");
    println!("preempt server listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind failed");
    axum::serve(listener, app).await.expect("server error");
}
