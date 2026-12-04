//! The trained fork/inject classifier, served behind the [`Gate`] trait via
//! ONNX Runtime.
//!
//! `OrtGate` loads the exported `fork.onnx` model (fixed `[1, max_len]` input,
//! single `logits` output) and its `tokenizer.json`, and answers
//! [`Gate::decide`] by rendering the deliberation + context to text, tokenizing,
//! running the model, and thresholding the fork probability.
//!
//! This is the runtime side of the pipeline in `training/`. The one seam a real
//! deployment must fill is [`OrtGate::with_renderer`]: the classifier is trained
//! on *text*, but the runtime only has token ids, so the main model's
//! detokenizer must render [`Context::generated_tokens`] back to text.

use std::sync::{Arc, Mutex};

use crate::gate::{Action, Context, Decision, Deliberation, Gate};

/// Renders a session's context (`generated_tokens`) to text for the classifier.
///
/// Supply the main model's detokenizer here; the default is a placeholder that
/// renders token ids as space-separated numbers.
pub type ContextRenderer = Arc<dyn Fn(&Context) -> String + Send + Sync>;

fn default_renderer(context: &Context) -> String {
    if context.generated_tokens.is_empty() {
        "the agent has not produced any output yet".to_string()
    } else {
        context
            .generated_tokens
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// A gate backed by the trained classifier (ONNX model + HF tokenizer).
pub struct OrtGate {
    // `Session::run` takes `&mut self`, so the session lives behind a mutex so
    // `Gate::decide(&self)` can run it.
    session: Mutex<ort::session::Session>,
    tokenizer: tokenizers::Tokenizer,
    max_len: usize,
    /// If confidence in the chosen action is below this, abstain to the safe
    /// default (Inject).
    abstain: f32,
    render: ContextRenderer,
}

impl OrtGate {
    /// Load the ONNX model and tokenizer.
    pub fn from_files(model_path: &str, tokenizer_path: &str) -> Result<Self, OrtGateError> {
        let environment = ort::init()
            .build()
            .map_err(|e| OrtGateError::Ort(e.to_string()))?;
        let session = ort::session::Session::builder(&environment)
            .map_err(|e| OrtGateError::Ort(e.to_string()))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| OrtGateError::Ort(e.to_string()))?
            .commit_from_file(model_path)
            .map_err(|e| OrtGateError::Ort(e.to_string()))?;
        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
            .map_err(|e| OrtGateError::Tokenizer(e.to_string()))?;
        Ok(OrtGate {
            session: Mutex::new(session),
            tokenizer,
            max_len: 256,
            abstain: 0.0,
            render: Arc::new(default_renderer),
        })
    }

    pub fn with_max_len(mut self, max_len: usize) -> Self {
        self.max_len = max_len;
        self
    }

    /// Set a low-confidence band: below `abstain` the gate defers to Inject.
    pub fn with_abstain(mut self, abstain: f32) -> Self {
        self.abstain = abstain;
        self
    }

    pub fn with_renderer(mut self, render: ContextRenderer) -> Self {
        self.render = render;
        self
    }

    /// Render the classifier input: question first, then context, `[SEP]`-separated.
    fn render_input(&self, question: &Deliberation, context: &Context) -> String {
        format!("{} [SEP] {}", question.prompt, (self.render)(context))
    }

    /// Tokenize and pad/truncate to `max_len`, returning `(ids, mask)` as `i64`.
    fn encode(&self, text: &str) -> (Vec<i64>, Vec<i64>) {
        let enc = self
            .tokenizer
            .encode(text, true)
            .expect("tokenizer encode failed");
        let mut ids: Vec<i64> = enc.get_ids().iter().map(|&i| i as i64).collect();
        let mut mask: Vec<i64> = enc
            .get_attention_mask()
            .iter()
            .map(|&i| i as i64)
            .collect();
        if ids.len() > self.max_len {
            ids.truncate(self.max_len);
            mask.truncate(self.max_len);
        } else {
            ids.resize(self.max_len, 0);
            mask.resize(self.max_len, 0);
        }
        (ids, mask)
    }
}

impl Gate for OrtGate {
    fn decide(&self, question: &Deliberation, context: &Context) -> Decision {
        let (ids, mask) = self.encode(&self.render_input(question, context));

        let input_ids = ort::value::Tensor::from_array(([1usize, self.max_len], ids))
            .expect("failed to build input_ids tensor");
        let attention_mask = ort::value::Tensor::from_array(([1usize, self.max_len], mask))
            .expect("failed to build attention_mask tensor");

        let mut session = self.session.lock().expect("session mutex poisoned");
        let outputs = session
            .run(ort::inputs!["input_ids" => input_ids, "attention_mask" => attention_mask])
            .expect("onnx inference failed");

        let (_, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .expect("logits output missing or wrong dtype");
        // Three logits: fold, branch, abandon. Softmax + argmax.
        let l = [logits[0], logits[1], logits[2]];
        let max = l[0].max(l[1]).max(l[2]);
        let e = [(l[0] - max).exp(), (l[1] - max).exp(), (l[2] - max).exp()];
        let sum = e[0] + e[1] + e[2];
        let p = [e[0] / sum, e[1] / sum, e[2] / sum];

        let (action, confidence) = if p[2] >= p[0] && p[2] >= p[1] {
            (Action::Abandon, p[2])
        } else if p[1] >= p[0] {
            (Action::Branch, p[1])
        } else {
            (Action::Inject, p[0])
        };

        if confidence < self.abstain {
            Decision {
                action: Action::Inject,
                confidence,
            }
        } else {
            Decision { action, confidence }
        }
    }
}

/// Errors from loading or configuring the [`OrtGate`].
#[derive(Debug)]
pub enum OrtGateError {
    Ort(String),
    Tokenizer(String),
}

impl std::fmt::Display for OrtGateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrtGateError::Ort(e) => write!(f, "ort error: {e}"),
            OrtGateError::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
        }
    }
}

impl std::error::Error for OrtGateError {}
