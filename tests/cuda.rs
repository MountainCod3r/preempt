//! CUDA smoke test — compiled only with the `cuda` feature, and run only on a
//! GPU host. Verifies `CandleBackend::cuda` constructs on device 0 and drives a
//! real forward pass + decode through the session machinery.

#![cfg(feature = "cuda")]

use preempt::*;

#[test]
fn cuda_backend_decodes_tokens() {
    let backend = CandleBackend::cuda(CandleConfig::new(2, 64, 4, 256), 0)
        .expect("CUDA device 0 unavailable (is a GPU present and the driver up?)");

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
fn cuda_backend_preempt_resume_preserves_output() {
    // The strongest property: preempting mid-token on CUDA and resuming yields
    // the same output as an uninterrupted run. (Layers sync on CUDA, so the
    // preemption boundary is genuinely quiescent.)
    let mk = || {
        let backend = CandleBackend::cuda(CandleConfig::new(2, 64, 4, 256), 0)
            .expect("CUDA device 0 unavailable");
        Session::new(
            0,
            backend,
            vec![1, 2, 3],
            SessionConfig {
                max_new_tokens: 4,
                temperature: 0.0,
                seed: 7,
            },
        )
    };

    let run = |s: &mut Session<CandleBackend>| {
        let mut out = Vec::new();
        loop {
            match s.step() {
                Yield::Token { id } => out.push(id),
                Yield::Finished => break,
                Yield::Continue => {}
                other => panic!("unexpected yield: {other:?}"),
            }
        }
        out
    };

    let mut a = mk();
    let out_a = run(&mut a);

    let mut b = mk();
    // Drive to the first token, then pause mid-way through the next token.
    loop {
        match b.step() {
            Yield::Token { .. } => break,
            Yield::Finished => panic!("no token"),
            Yield::Continue => {}
            _ => panic!("unexpected"),
        }
    }
    loop {
        b.step();
        if let DecodeState::InToken { layer: 2, .. } = b.state() {
            break;
        }
    }
    let out_b = run(&mut b);

    assert_eq!(out_a, out_b, "preempted CUDA run diverged");
}
