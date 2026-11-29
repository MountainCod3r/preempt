//! A deterministic reference backend, used by the tests and as a template for
//! real backends.
//!
//! It performs no real math — it applies a fixed, deterministic transform per
//! layer — but it exercises the full [`Backend`] contract and keeps its KV state
//! in a real paged [`KvHandle`], so the "state in the attention heads" is a
//! first-class object even here. Determinism is what lets the tests prove that
//! preempt-and-resume reproduces an uninterrupted run exactly.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::backend::Backend;
use crate::kv::KvHandle;

pub struct DummyBackend {
    n_layers: usize,
    hidden: usize,
    kv_dim: usize,
    vocab: usize,
    logits_chunks: usize,
    residual: Option<Vec<f32>>,
    kv: KvHandle,
    pending_steer: Option<Vec<f32>>,
    invocations: AtomicUsize,
    logits_chunk_invocations: AtomicUsize,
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
            logits_chunks: 1,
            residual: None,
            kv: KvHandle::new(n_layers, kv_dim),
            pending_steer: None,
            invocations: AtomicUsize::new(0),
            logits_chunk_invocations: AtomicUsize::new(0),
        }
    }

    /// Split the logits computation into `n` chunks (to exercise the resumable
    /// `Finalize` state and mid-logits preemption).
    pub fn with_logits_chunks(mut self, n: usize) -> Self {
        self.logits_chunks = n.max(1);
        self
    }

    /// Number of [`Backend::run_layer`] calls so far. The tests use this to
    /// prove that resume continues rather than recomputes.
    pub fn invocation_count(&self) -> usize {
        self.invocations.load(Ordering::Relaxed)
    }

    /// Number of [`Backend::logits_chunk`] calls so far (same purpose).
    pub fn logits_chunk_count(&self) -> usize {
        self.logits_chunk_invocations.load(Ordering::Relaxed)
    }
}

impl Backend for DummyBackend {
    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn begin_token(&mut self, token: u32, pos: usize) {
        debug_assert_eq!(pos, self.kv.seq_len(), "positions out of sync");
        let mut data = vec![0.0; self.hidden];
        for (i, x) in data.iter_mut().enumerate() {
            *x = (token as f32 + 1.0) * ((i + 1) as f32);
        }
        if let Some(delta) = self.pending_steer.take() {
            for (r, d) in data.iter_mut().zip(delta) {
                *r += d;
            }
        }
        self.residual = Some(data);
    }

    fn steer(&mut self, delta: &[f32]) {
        match &mut self.residual {
            Some(res) => {
                debug_assert_eq!(res.len(), delta.len());
                for (r, d) in res.iter_mut().zip(delta) {
                    *r += d;
                }
            }
            None => self.pending_steer = Some(delta.to_vec()),
        }
    }

    fn run_layer(&mut self, layer: usize) -> bool {
        self.invocations.fetch_add(1, Ordering::Relaxed);
        let res = self.residual.as_ref().expect("run_layer before begin_token");
        let w = (layer as f32 + 1.0) * 0.5;
        let data: Vec<f32> = res.iter().map(|&x| x * w + 1.0).collect();
        let kv: Vec<f32> = data.iter().take(self.kv_dim).copied().collect();
        self.kv.append_layer(layer, &kv);
        self.residual = Some(data);
        layer + 1 == self.n_layers
    }

    fn logits_chunks(&self) -> usize {
        self.logits_chunks
    }

    fn logits_chunk(&self, i: usize) -> Vec<f32> {
        self.logits_chunk_invocations.fetch_add(1, Ordering::Relaxed);
        let res = self.residual.as_ref().expect("logits before forward pass");
        // ceil(vocab / chunks): chunks tile [0, vocab) exactly.
        let cs = self.vocab.div_ceil(self.logits_chunks);
        let start = i * cs;
        let end = (start + cs).min(self.vocab);
        res[start..end].to_vec()
    }

    fn fork(&self) -> Self {
        DummyBackend {
            n_layers: self.n_layers,
            hidden: self.hidden,
            kv_dim: self.kv_dim,
            vocab: self.vocab,
            logits_chunks: self.logits_chunks,
            residual: self.residual.clone(),
            // COW: the fork shares the KV blocks and copies only on write.
            kv: self.kv.fork(),
            pending_steer: self.pending_steer.clone(),
            invocations: AtomicUsize::new(self.invocations.load(Ordering::Relaxed)),
            logits_chunk_invocations: AtomicUsize::new(
                self.logits_chunk_invocations.load(Ordering::Relaxed),
            ),
        }
    }
}
