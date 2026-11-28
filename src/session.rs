//! The session: a resumable generation, the runtime's "task".
//!
//! A session is not a running function call. It is a *continuation* — a state
//! machine that can be paused at any transformer-layer boundary and resumed with
//! its attention state (the KV cache) fully intact. The [`DecodeState::InToken`]
//! variant is the context switch: it holds exactly `(layer, residual)`, which is
//! everything needed to resume a forward pass mid-token.

use std::time::Instant;

use crate::backend::{Backend, Tensor};
use crate::control::{Control, TimeBudget};
use crate::kv::KvHandle;

pub type SessionId = u64;

/// A deterministic, clonable pseudo-random generator (a 64-bit LCG).
///
/// The RNG is part of a session's state because it is where nondeterministic
/// sampling lives. Snapshotting it with the continuation is what makes a resumed
/// generation reproduce an uninterrupted one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15).max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Configuration for a session.
#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    /// Maximum number of *new* tokens to generate (excluding the prompt).
    pub max_new_tokens: usize,
    /// Sampling temperature. `<= 0.0` means greedy argmax.
    pub temperature: f32,
    /// RNG seed.
    pub seed: u64,
}

/// Where a session is in its decode. This *is* the task context.
#[derive(Debug, Clone, PartialEq)]
pub enum DecodeState {
    /// About to embed the next token (`seq[kv.seq_len()]`).
    Embed,
    /// Mid-token: `layer` layers done, `residual` carries the hidden state.
    InToken {
        layer: usize,
        residual: Tensor,
    },
    /// Forward pass complete; logits ready to sample.
    Sampling {
        logits: Vec<f32>,
        rng: Rng,
    },
    Finished,
}

/// The outcome of driving a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Yield {
    /// One unit of work was done; keep going.
    Continue,
    /// A token was sampled and appended to the output.
    Token { id: u32 },
    /// A higher-priority interrupt wants the core; state is preserved.
    Preempted,
    /// The time/step budget for this slice is exhausted; state is preserved.
    BudgetExhausted,
    /// Generation complete.
    Finished,
}

/// A resumable generation.
pub struct Session<B: Backend> {
    pub id: SessionId,
    backend: B,
    kv: KvHandle,
    /// Prompt tokens followed by generated tokens (and any injected tokens).
    seq: Vec<u32>,
    prompt_len: usize,
    eos: Option<u32>,
    force_stop: bool,
    pending_steering: Option<Vec<f32>>,
    state: DecodeState,
    rng: Rng,
    config: SessionConfig,
    /// Scheduling priority (higher runs first).
    pub priority: i32,
    /// Optional deadline for earliest-deadline-first scheduling.
    pub deadline: Option<Instant>,
}

impl<B: Backend> Session<B> {
    pub fn new(id: SessionId, backend: B, prompt: Vec<u32>, config: SessionConfig) -> Self {
        assert!(!prompt.is_empty(), "prompt must not be empty");
        let kv = KvHandle::new(backend.n_layers(), backend.kv_dim());
        let prompt_len = prompt.len();
        Session {
            id,
            backend,
            kv,
            seq: prompt,
            prompt_len,
            eos: None,
            force_stop: false,
            pending_steering: None,
            state: DecodeState::Embed,
            rng: Rng::new(config.seed),
            config,
            priority: 0,
            deadline: None,
        }
    }

    pub fn with_eos(mut self, eos: u32) -> Self {
        self.eos = Some(eos);
        self
    }

    pub fn state(&self) -> &DecodeState {
        &self.state
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Number of tokens whose forward pass is fully written to the KV cache.
    pub fn processed(&self) -> usize {
        self.kv.seq_len()
    }

    /// The full token sequence (prompt + generated + injected).
    pub fn tokens(&self) -> &[u32] {
        &self.seq
    }

    /// Only the generated tokens.
    pub fn generated(&self) -> &[u32] {
        &self.seq[self.prompt_len..]
    }

    pub fn kv(&self) -> &KvHandle {
        &self.kv
    }

    /// The priority the scheduler should treat as authoritative. In the full
    /// design this is `max(base_priority, inherited_ceiling)` — see
    /// `docs/scheduling.md`.
    pub fn effective_priority(&self) -> i32 {
        self.priority
    }

    // ---- interrupt application (the "ISR handlers", run in the scheduler) ----

    pub fn force_stop(&mut self) {
        self.force_stop = true;
    }

    /// Force-decode `tokens` next (e.g., a tool result), then resume sampling.
    pub fn inject(&mut self, tokens: &[u32]) {
        self.seq.extend_from_slice(tokens);
        // If we were idle with pending logits, abandon them and embed the
        // injected tokens first. If mid-token, the injection takes effect once
        // the current token completes.
        if matches!(self.state, DecodeState::Sampling { .. }) {
            self.state = DecodeState::Embed;
        }
    }

    /// Activation steering: add `delta` to the residual on the next embed.
    pub fn steer(&mut self, delta: Vec<f32>) {
        self.pending_steering = Some(delta);
    }

    pub fn reprioritize(&mut self, priority: i32, deadline: Option<Instant>) {
        self.priority = priority;
        self.deadline = deadline;
    }

    // ---- the decode kernel ----

    /// Advance the decode by exactly one unit of work (one embed, one layer, or
    /// one sample). Returns [`Yield::Continue`] for intermediate steps.
    pub fn step(&mut self) -> Yield {
        let state = std::mem::replace(&mut self.state, DecodeState::Embed);
        match state {
            DecodeState::Embed => {
                let idx = self.kv.seq_len();
                assert!(idx < self.seq.len(), "no token to embed");
                let mut residual = self.backend.embed(self.seq[idx]);
                if let Some(delta) = self.pending_steering.take() {
                    debug_assert_eq!(delta.len(), residual.data.len());
                    for (r, d) in residual.data.iter_mut().zip(delta) {
                        *r += d;
                    }
                }
                self.state = DecodeState::InToken {
                    layer: 0,
                    residual,
                };
                Yield::Continue
            }

            DecodeState::InToken { layer, residual } => {
                let (res, kv) = self.backend.run_layer(layer, &residual);
                self.kv.append_layer(layer, &kv);

                if layer + 1 == self.backend.n_layers() {
                    // This token's forward pass is complete. If there are more
                    // queued tokens (prefill, or an injection landed mid-token),
                    // embed the next one; otherwise sample.
                    if self.kv.seq_len() < self.seq.len() {
                        self.state = DecodeState::Embed;
                    } else {
                        let logits = self.backend.logits(&res);
                        self.state = DecodeState::Sampling {
                            logits,
                            rng: self.rng.clone(),
                        };
                    }
                } else {
                    self.state = DecodeState::InToken {
                        layer: layer + 1,
                        residual: res,
                    };
                }
                Yield::Continue
            }

            DecodeState::Sampling { logits, rng } => {
                if self.force_stop {
                    self.state = DecodeState::Finished;
                    return Yield::Finished;
                }
                let mut r = rng;
                let token = sample_token(&logits, &mut r, self.config.temperature);
                self.rng = r;

                // EOS is a stop sentinel, not output.
                if Some(token) == self.eos {
                    self.seq.push(token);
                    self.state = DecodeState::Finished;
                    return Yield::Finished;
                }

                self.seq.push(token);
                let reached_max = self.seq.len() - self.prompt_len >= self.config.max_new_tokens;
                // Emit the token we just sampled; if it was the last one, mark
                // the session finished so the *next* step reports Finished.
                self.state = if reached_max {
                    DecodeState::Finished
                } else {
                    DecodeState::Embed
                };
                Yield::Token { id: token }
            }

            DecodeState::Finished => {
                self.state = DecodeState::Finished;
                Yield::Finished
            }
        }
    }

    /// Run until a token is emitted, the session finishes, a preemption is
    /// requested at or above this session's priority, or the budget is spent.
    ///
    /// This is the interruptible decode loop: it polls [`Control`] once per unit
    /// of work (i.e., once per layer), giving layer-granularity preemption.
    pub fn run(&mut self, ctl: &Control, mut budget: TimeBudget) -> Yield {
        loop {
            if ctl.should_preempt(self.effective_priority()) {
                return Yield::Preempted;
            }
            if budget.exhausted() {
                return Yield::BudgetExhausted;
            }
            match self.step() {
                Yield::Continue => budget.tick(),
                other => return other,
            }
        }
    }
}

/// Sample one token from logits. Greedy argmax when `temperature <= 0.0`,
/// otherwise temperature-scaled softmax sampling driven by `rng`.
fn sample_token(logits: &[f32], rng: &mut Rng, temperature: f32) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits
        .iter()
        .map(|&l| ((l - max) / temperature).exp())
        .collect();
    let sum: f32 = exps.iter().sum();
    let u = rng.next_f32() * sum;
    let mut acc = 0.0;
    for (i, &e) in exps.iter().enumerate() {
        acc += e;
        if u < acc {
            return i as u32;
        }
    }
    (exps.len() - 1) as u32
}
