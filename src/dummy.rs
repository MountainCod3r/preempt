//! A deterministic reference backend, used by the tests and as a template for
//! real backends.
//!
//! It performs no real math — it applies a fixed, deterministic transform per
//! layer — but it exercises the full [`Backend`] contract: embed, per-layer
//! forward with a key/value output, and logits. Determinism is what lets the
//! tests prove that preempt-and-resume reproduces an uninterrupted run exactly.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::backend::{Backend, Tensor};

pub struct DummyBackend {
    n_layers: usize,
    hidden: usize,
    kv_dim: usize,
    vocab: usize,
    invocations: AtomicUsize,
}

impl DummyBackend {
    /// `hidden` must be `>= kv_dim` and `>= vocab`.
    pub fn new(n_layers: usize, hidden: usize, kv_dim: usize, vocab: usize) -> Self {
        assert!(kv_dim <= hidden, "kv_dim must be <= hidden");
        assert!(vocab <= hidden, "vocab must be <= hidden");
        DummyBackend {
            n_layers,
            hidden,
            kv_dim,
            vocab,
            invocations: AtomicUsize::new(0),
        }
    }

    /// Number of [`Backend::run_layer`] calls so far. The tests use this to
    /// prove that resume continues rather than recomputes.
    pub fn invocation_count(&self) -> usize {
        self.invocations.load(Ordering::Relaxed)
    }
}

impl Backend for DummyBackend {
    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn embed(&self, token: u32) -> Tensor {
        let mut data = vec![0.0; self.hidden];
        for (i, x) in data.iter_mut().enumerate() {
            *x = (token as f32 + 1.0) * ((i + 1) as f32);
        }
        Tensor::from_vec(vec![self.hidden], data)
    }

    fn run_layer(&mut self, layer: usize, residual: &Tensor) -> (Tensor, Vec<f32>) {
        self.invocations.fetch_add(1, Ordering::Relaxed);
        let w = (layer as f32 + 1.0) * 0.5;
        let data: Vec<f32> = residual.data.iter().map(|&x| x * w + 1.0).collect();
        let kv: Vec<f32> = data.iter().take(self.kv_dim).copied().collect();
        (Tensor::from_vec(vec![self.hidden], data), kv)
    }

    fn logits(&self, residual: &Tensor) -> Vec<f32> {
        residual.data[..self.vocab].to_vec()
    }
}
