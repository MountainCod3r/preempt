//! The backend abstraction.
//!
//! The scheduler and session logic are fully backend-agnostic. A backend owns
//! everything that is expensive or device-resident — the residual (hidden state)
//! and the KV cache — and exposes a *layer-granularity* stepping interface. The
//! core only ever sees control state: which layer to run next, the logits to
//! sample, and the RNG.
//!
//! This is the design that lets a real backend (candle/CUDA) keep tensors on
//! device without copying through a host buffer at every layer boundary, while
//! the core remains `std`-only.

pub trait Backend {
    /// Number of transformer layers.
    fn n_layers(&self) -> usize;

    /// Vocabulary size (the length of the logits vector).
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

    /// Logits (length [`Backend::vocab`]) for the completed forward pass.
    fn logits(&self) -> Vec<f32>;
}
