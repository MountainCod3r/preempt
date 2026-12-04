//! The backend abstraction.
//!
//! The scheduler and session logic are fully backend-agnostic. A backend owns
//! everything that is expensive or device-resident — the residual (hidden state)
//! and the KV cache — and exposes a *layer-granularity* stepping interface. The
//! core only ever sees control state: which layer to run next, the logits to
//! sample, and the RNG.
//!
//! The logits computation is exposed in *chunks* so that a single large `lm_head`
//! matmul can be interrupted: the session polls between chunks, tightening the
//! worst-case preemption latency from "one `lm_head`" down to "one chunk".

pub trait Backend {
    /// Number of transformer layers.
    fn n_layers(&self) -> usize;

    /// Vocabulary size (the length of the assembled logits vector).
    fn vocab(&self) -> usize;

    /// Begin the forward pass for `token` at absolute position `pos`, setting
    /// the internal residual to the token's embedding. Any pending steering is
    /// applied here.
    fn begin_token(&mut self, token: u32, pos: usize);

    /// Apply activation steering `delta` to the current residual if one exists,
    /// otherwise defer it to the next `begin_token`.
    fn steer(&mut self, delta: &[f32]);

    /// Run layer `layer`, transforming the residual in place and appending this
    /// layer's key/value to the (backend-owned) cache. Returns `true` if `layer`
    /// was the final layer.
    fn run_layer(&mut self, layer: usize) -> bool;

    /// Number of chunks the logits computation is split into (`>= 1`).
    ///
    /// Chunking the `lm_head` along the vocabulary dimension adds poll points
    /// *inside* the largest matmul of a decode step. A backend that does not
    /// want this returns `1`.
    fn logits_chunks(&self) -> usize;

    /// Compute chunk `i` of the logits, covering vocabulary indices
    /// `[i*cs, min((i+1)*cs, vocab))` where `cs = ceil(vocab / logits_chunks())`.
    /// Chunks tile the vocabulary exactly, so concatenating them reconstructs
    /// the full logits vector.
    fn logits_chunk(&self, i: usize) -> Vec<f32>;

    /// Fork this backend: an independent copy that shares immutable state
    /// (weights, past KV) and diverges on subsequent writes (copy-on-write).
    ///
    /// This is the branching primitive: a fork is cheap (it shares the KV cache)
    /// and only copies blocks on the first divergent write. Diagnostic
    /// counters/timings are reset for the new branch.
    fn fork(&self) -> Self
    where
        Self: Sized;

    /// Truncate the KV cache (and internal state) to the first `len` positions,
    /// discarding any tokens beyond. This is the "abandon" primitive: roll a
    /// generation back to a turn boundary and redirect, freeing the abandoned
    /// response's state.
    ///
    /// Default is a no-op (a backend with no rollback support); a backend that
    /// keeps a growing KV cache overrides it.
    fn truncate_to(&mut self, _len: usize) {}
}
