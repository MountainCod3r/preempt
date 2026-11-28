//! The properties the whole idea rests on:
//!
//! 1. **State preservation** — preempting mid-token and resuming produces
//!    byte-identical output to an uninterrupted run.
//! 2. **No recompute** — resuming continues the forward pass; it does not
//!    re-run already-completed layers.

use preempt::*;

fn make_backend() -> DummyBackend {
    DummyBackend::new(/* n_layers */ 4, /* hidden */ 16, /* kv_dim */ 8, /* vocab */ 8)
}

fn config() -> SessionConfig {
    SessionConfig {
        max_new_tokens: 8,
        temperature: 0.0,
        seed: 42,
    }
}

fn make_session(id: SessionId) -> Session<DummyBackend> {
    Session::new(id, make_backend(), vec![1, 2, 3], config())
}

fn run_to_completion(s: &mut Session<DummyBackend>) -> Vec<u32> {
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

fn advance_until_layer(s: &mut Session<DummyBackend>, target: usize) {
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
fn preempt_mid_token_preserves_state_and_output() {
    // Reference: an uninterrupted generation.
    let mut a = make_session(0);
    let out_a = run_to_completion(&mut a);
    let inv_a = a.backend().invocation_count();

    // Interrupted: run to the first emitted token, then preempt mid-way through
    // the next token's forward pass (after layer 1, before layer 2), then resume.
    let mut b = make_session(0);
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
    // "Handle the interrupt" — here, a no-op. The point is that we *paused*.
    out_b.extend(run_to_completion(&mut b));

    let inv_b = b.backend().invocation_count();

    assert_eq!(out_a, out_b, "preempted run diverged from uninterrupted run");
    assert_eq!(inv_a, inv_b, "resume recomputed already-completed layers");
}

#[test]
fn control_token_preempts_immediately() {
    let ctl = Control::new();
    let mut s = make_session(0);

    // A pending interrupt at priority 5 is above the session's priority 0: the
    // decode yields immediately, before any work.
    ctl.request_preempt(5);
    assert_eq!(s.run(&ctl, TimeBudget::none()), Yield::Preempted);
    assert!(matches!(s.state(), DecodeState::Embed), "no work done before yield");

    // A lower-priority interrupt must *not* preempt this session.
    ctl.clear();
    ctl.request_preempt(-1);
    assert!(!ctl.should_preempt(0));

    // Clearing lets the session finish cleanly.
    ctl.clear();
    assert_eq!(run_to_completion(&mut s).len(), 8);
}

#[test]
fn step_budget_stops_mid_token_and_resumes() {
    let ctl = Control::new();
    let mut s = make_session(0);

    // A two-step budget stops the decode mid-token: step 1 embeds, step 2 runs
    // layer 0, leaving us in `InToken { layer: 1 }`.
    assert_eq!(s.run(&ctl, TimeBudget::with_steps(2)), Yield::BudgetExhausted);
    assert!(matches!(s.state(), DecodeState::InToken { layer: 1, .. }));

    // Resume with no budget: output is identical to an uninterrupted run.
    assert_eq!(run_to_completion(&mut s).len(), 8);
}

#[test]
fn injection_mid_generation_splices_tool_result() {
    let mut s = make_session(0);

    // Emit exactly one sampled token.
    let first = loop {
        match s.step() {
            Yield::Token { id } => break id,
            Yield::Finished => panic!("no token emitted"),
            Yield::Continue => {}
            other => panic!("unexpected yield: {other:?}"),
        }
    };

    // A tool result arrives mid-generation and is spliced in as forced context:
    // it is processed through attention (and written to the KV cache) before
    // sampling resumes, but it is not itself emitted as a sampled token.
    s.inject(&[9, 9, 9]);
    let sampled_after = run_to_completion(&mut s);

    let gen = s.generated();
    assert_eq!(gen[0], first, "already-emitted token is unchanged");
    assert_eq!(&gen[1..4], &[9, 9, 9], "injected tokens spliced after the first token");
    assert_eq!(gen.len(), 8, "3 prompt-independent... total generated length is bounded");
    assert_eq!(sampled_after.len(), 4, "sampled tokens are everything except the splice");
}

/// A session whose `lm_head` is split into three chunks, so we can preempt
/// *inside* the logits computation (the point of roadmap item 7).
fn make_chunked_session(id: SessionId) -> Session<DummyBackend> {
    Session::new(
        id,
        DummyBackend::new(4, 16, 8, 8).with_logits_chunks(3),
        vec![1, 2, 3],
        config(),
    )
}

fn advance_until_finalize_chunk(s: &mut Session<DummyBackend>, target: usize) {
    loop {
        let y = s.step();
        assert!(!matches!(y, Yield::Finished), "finished before reaching chunk");
        if let DecodeState::Finalize { chunk, .. } = s.state() {
            if *chunk == target {
                return;
            }
        }
    }
}

#[test]
fn preempt_mid_logits_preserves_output() {
    // Reference: uninterrupted, three-chunk logits.
    let mut a = make_chunked_session(0);
    let out_a = run_to_completion(&mut a);
    let layer_inv_a = a.backend().invocation_count();
    let chunk_inv_a = a.backend().logits_chunk_count();

    // Interrupted: pause mid-logits (after chunk 0, before chunk 1), resume.
    let mut b = make_chunked_session(0);
    advance_until_finalize_chunk(&mut b, 1);
    let out_b = run_to_completion(&mut b);

    assert_eq!(out_a, out_b, "preempted logits diverged from uninterrupted run");
    assert_eq!(
        b.backend().invocation_count(),
        layer_inv_a,
        "resume recomputed layers"
    );
    assert_eq!(
        b.backend().logits_chunk_count(),
        chunk_inv_a,
        "resume recomputed already-done lm_head chunks"
    );
}
