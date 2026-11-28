//! End-to-end smoke test for the `candle` backend (compiled only with the
//! `candle` feature). Verifies a real GEMM-based decoder runs through the
//! session machinery and produces in-vocabulary tokens.

#![cfg(feature = "candle")]

use preempt::*;

#[test]
fn candle_backend_decodes_tokens() {
    let backend = CandleBackend::new(CandleConfig::new(2, 64, 4, 256));
    let mut s = Session::new(
        0,
        backend,
        vec![1, 2, 3],
        SessionConfig {
            max_new_tokens: 4,
            temperature: 0.0,
            seed: 0,
        },
    );

    let mut out = Vec::new();
    loop {
        match s.step() {
            Yield::Token { id } => out.push(id),
            Yield::Finished => break,
            Yield::Continue => {}
            other => panic!("unexpected yield: {other:?}"),
        }
    }

    assert_eq!(out.len(), 4, "should generate exactly max_new_tokens");
    assert!(out.iter().all(|&t| (t as usize) < 256), "tokens must be in-vocab");
}

#[test]
fn candle_backend_logits_shape() {
    let backend = CandleBackend::new(CandleConfig::new(2, 64, 4, 256));
    assert_eq!(backend.vocab(), 256);
    assert_eq!(backend.n_layers(), 2);
}
