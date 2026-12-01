//! Stage 1 of the real-model integration: a Gemma-3-style decoder backend
//! (RoPE + grouped-query attention + sliding-window/full attention layers +
//! GeGLU MLP) with *random* weights.
//!
//! These tests prove the layer-by-layer decode and preemption correctness of
//! the architecture before real Gemma 3 27B weights are loaded (Stage 2). The
//! backend is deterministic *for a fixed set of weights*, so preemption tests
//! compare two branches forked from a single backend rather than two freshly
//! built instances (whose random weights would differ).

#![cfg(feature = "candle")]

use preempt::*;

fn config() -> SessionConfig {
    SessionConfig {
        max_new_tokens: 8,
        temperature: 0.0,
        seed: 42,
    }
}

fn run_to_completion(s: &mut Session<GemmaBackend>) -> Vec<u32> {
    let mut out = Vec::new();
    loop {
        match s.step() {
            Yield::Token { id } => out.push(id),
            Yield::Finished => break,
            Yield::Continue => {}
            other => panic!("unexpected yield in uninterrupted run: {other:?}"),
        }
    }
    out
}

fn advance_until_layer(s: &mut Session<GemmaBackend>, target: usize) {
    loop {
        let y = s.step();
        assert!(!matches!(y, Yield::Finished), "finished before reaching layer");
        if let DecodeState::InToken { layer, .. } = s.state() {
            if *layer == target {
                return;
            }
        }
    }
}

#[test]
fn gemma_backend_decodes_tokens() {
    let backend = GemmaBackend::new(GemmaConfig::tiny());
    let mut s = Session::new(0, backend, vec![1, 2, 3], config());

    let out = run_to_completion(&mut s);
    assert_eq!(out.len(), 8, "should generate exactly max_new_tokens");
    assert!(
        out.iter().all(|&t| (t as usize) < GemmaConfig::tiny().vocab),
        "tokens must be in-vocab"
    );
}

#[test]
fn gemma_backend_decodes_with_mismatched_head() {
    // The Gemma 3 layout: `n_heads * head_dim != hidden`, so the Q/K/V/O
    // projections are a different width than the residual stream.
    let backend = GemmaBackend::new(GemmaConfig::tiny_mismatched_head());
    let mut s = Session::new(0, backend, vec![1, 2, 3], config());

    let out = run_to_completion(&mut s);
    assert_eq!(out.len(), 8);
    assert!(
        out.iter().all(|&t| (t as usize) < GemmaConfig::tiny().vocab),
        "tokens must be in-vocab"
    );
}

#[test]
fn gemma_backend_shape() {
    let cfg = GemmaConfig::tiny();
    let backend = GemmaBackend::new(cfg);
    assert_eq!(backend.vocab(), cfg.vocab);
    assert_eq!(backend.n_layers(), cfg.n_layers);
    // logits_chunk_size == vocab disables chunking (single monolithic lm_head).
    assert_eq!(backend.logits_chunks(), 1);
}

#[test]
fn gemma_backend_preempt_preserves_output() {
    // One backend, forked into two: they share weights, so their outputs are
    // directly comparable. This also exercises the `fork()` COW path.
    let base = GemmaBackend::new(GemmaConfig::tiny());

    // Reference: uninterrupted.
    let mut a = Session::new(0, base.fork(), vec![1, 2, 3], config());
    let out_a = run_to_completion(&mut a);

    // Interrupted: emit one token, preempt mid-token (after layer 2), resume.
    let mut b = Session::new(0, base, vec![1, 2, 3], config());
    let mut out_b = Vec::new();
    loop {
        match b.step() {
            Yield::Token { id } => {
                out_b.push(id);
                break;
            }
            Yield::Finished => panic!("finished before emitting a token"),
            Yield::Continue => {}
            other => panic!("unexpected yield: {other:?}"),
        }
    }
    advance_until_layer(&mut b, 2);
    out_b.extend(run_to_completion(&mut b));

    assert_eq!(out_a, out_b, "preempted run diverged from uninterrupted run");
}

#[test]
fn gemma_backend_sliding_window_long_seq() {
    // Force a sequence longer than the sliding window so local layers exercise
    // the `narrow` path (attending only the recent window). Fork + preempt must
    // still reproduce the uninterrupted output exactly.
    let mut cfg = GemmaConfig::tiny();
    cfg.sliding_window = 8; // shorter than the generated sequence (3 + 8 = 11)

    let base = GemmaBackend::new(cfg);
    let mut a = Session::new(0, base.fork(), vec![1, 2, 3], config());
    let out_a = run_to_completion(&mut a);

    let mut b = Session::new(0, base, vec![1, 2, 3], config());
    advance_until_layer(&mut b, 1);
    let out_b = run_to_completion(&mut b);

    assert_eq!(out_a, out_b, "sliding-window preempted run diverged");
}
