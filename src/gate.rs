//! The decision gate: a small model (or heuristic) that decides, at a
//! *deliberation* interrupt, whether to fold context into the current path or
//! fork a divergent branch.
//!
//! This is the research seam. [`StubGate`] is a deterministic placeholder that
//! nails the plumbing and provides a baseline; a real implementation replaces
//! it with a decision model such as *laya* — a non-autoregressive "System 1"
//! classifier that answers typed questions with calibrated probabilities in a
//! single forward pass (see `docs/decision-gate.md`).
//!
//! The gate answers one typed question: **"should this interruption be folded
//! into the current path, or explored as a divergent branch?"** Its answer is
//! either [`Action::Inject`] (fold in, no fork) or [`Action::Branch`] (fork a
//! path from the pre-interrupt state). A real gate would also `abstain` (defer
//! to the safe default: inject).

/// A deliberation interrupt's question.
#[derive(Debug, Clone, PartialEq)]
pub struct Deliberation {
    /// Human/model-readable description of the decision.
    pub prompt: String,
    /// Tokens to fold into the current path if the decision is [`Action::Inject`].
    pub inject: Option<Vec<u32>>,
}

/// A lightweight summary of a session's state, passed to the gate.
///
/// The stub ignores this. A real gate (e.g. laya) would render
/// `generated_tokens` to text via a tokenizer — or, better, a distilled
/// summary — and use it as the "state" input alongside the question.
#[derive(Debug, Clone, PartialEq)]
pub struct Context {
    /// Generated token ids (prompt excluded).
    pub generated_tokens: Vec<u32>,
}

/// How to handle a deliberation interrupt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Fold the context into the current path; do not fork.
    Inject,
    /// Fork a divergent branch from the pre-interrupt state.
    Branch,
    /// Abandon the current generation: the ask is so divergent that the current
    /// path should be killed and all effort redirected to the new ask.
    Abandon,
}

/// The gate's verdict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decision {
    pub action: Action,
    /// Confidence in `[0, 1]`. The stub always reports `1.0`; a real gate
    /// reports its calibrated probability (and may abstain below a threshold).
    pub confidence: f32,
}

impl Decision {
    pub fn inject() -> Self {
        Decision {
            action: Action::Inject,
            confidence: 1.0,
        }
    }

    pub fn branch() -> Self {
        Decision {
            action: Action::Branch,
            confidence: 1.0,
        }
    }

    pub fn abandon() -> Self {
        Decision {
            action: Action::Abandon,
            confidence: 1.0,
        }
    }
}

/// A decision gate. Object-safe and thread-safe so the scheduler (and the
/// serving layer) can hold an `Arc<dyn Gate>` across threads.
///
/// A real gate may be synchronous (in-process classifier) or asynchronous
/// (driven as its own preemptible session — future work); the synchronous
/// shape is the smallest useful seam.
pub trait Gate: Send + Sync {
    fn decide(&self, question: &Deliberation, context: &Context) -> Decision;
}

/// A deterministic keyword-based placeholder gate.
///
/// It branches when `Deliberation::prompt` mentions divergence. The real
/// research question is whether a *learned* gate beats this heuristic — the
/// stub exists so the plumbing and the baseline exist first.
#[derive(Debug, Clone)]
pub struct StubGate {
    /// If set, always return this action (ignoring the prompt).
    always: Option<Action>,
    /// Otherwise, branch when the prompt contains any of these (lowercased).
    branch_hints: Vec<String>,
}

impl StubGate {
    /// The default heuristic: branch on words that suggest divergence.
    pub fn new() -> Self {
        Self::with_hints(["branch", "fork", "alternative", "explore", "diverg"])
    }

    pub fn with_hints<I, S>(hints: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        StubGate {
            always: None,
            branch_hints: hints.into_iter().map(Into::into).collect(),
        }
    }

    pub fn always_inject() -> Self {
        StubGate {
            always: Some(Action::Inject),
            branch_hints: Vec::new(),
        }
    }

    pub fn always_branch() -> Self {
        StubGate {
            always: Some(Action::Branch),
            branch_hints: Vec::new(),
        }
    }
}

impl Default for StubGate {
    fn default() -> Self {
        Self::new()
    }
}

impl Gate for StubGate {
    fn decide(&self, question: &Deliberation, _context: &Context) -> Decision {
        if let Some(action) = self.always {
            return Decision {
                action,
                confidence: 1.0,
            };
        }
        let lower = question.prompt.to_lowercase();
        let should_branch = self
            .branch_hints
            .iter()
            .any(|h| lower.contains(&h.to_lowercase()));
        if should_branch {
            Decision::branch()
        } else {
            Decision::inject()
        }
    }
}
