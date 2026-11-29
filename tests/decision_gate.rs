//! The decision-gate research plumbing:
//!
//! 1. `Session::fork` captures state exactly and shares the KV prefix (COW).
//! 2. A [`Gate`] at a `Deliberate` interrupt decides fold-in vs. branch.
//! 3. The scheduler forks only on `Branch`, so the gate limits branching.

use std::sync::Arc;

use preempt::*;

fn config() -> SessionConfig {
    SessionConfig {
        max_new_tokens: 8,
        temperature: 0.0,
        seed: 42,
    }
}

fn make_session(id: SessionId) -> Session<DummyBackend> {
    Session::new(id, DummyBackend::new(4, 16, 8, 8), vec![1, 2, 3], config())
}

fn run_to_completion(s: &mut Session<DummyBackend>) -> Vec<u32> {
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
}

#[test]
fn fork_captures_state_and_shares_prefix() {
    // Reference: an uninterrupted generation.
    let mut a = make_session(0);
    let out_a = run_to_completion(&mut a);

    // Run a second session to its first token, then fork.
    let mut parent = make_session(0);
    loop {
        match parent.step() {
            Yield::Token { .. } => break,
            Yield::Finished => panic!("no token emitted"),
            Yield::Continue => {}
            _ => panic!("unexpected"),
        }
    }
    let inv_at_fork = parent.backend().invocation_count();
    let mut child = parent.fork(1);

    let out_parent = run_to_completion(&mut parent);
    let out_child = run_to_completion(&mut child);

    // 1. The fork captured the state exactly: the child continues the reference
    //    generation bit-for-bit from the fork point.
    assert_eq!(out_child, &out_a[1..], "forked continuation diverged from reference");
    assert_eq!(out_parent, out_child, "parent and child should be identical under greedy decode");

    // 2. No recompute: the child did exactly the same post-fork work as the
    //    parent (the shared prefix was not re-run).
    let parent_delta = parent.backend().invocation_count() - inv_at_fork;
    let child_delta = child.backend().invocation_count() - inv_at_fork;
    assert_eq!(child_delta, parent_delta, "fork recomputed the shared prefix");
}

#[test]
fn gate_inject_folds_without_branching() {
    let ctl = Control::new();
    let mut sched = Scheduler::with_gate(Arc::new(StubGate::always_inject()));
    sched.spawn(make_session(0));

    // Note: 9 is out of the dummy's vocab (0..8), which makes the injected
    // marker unambiguous — a sampled token can never equal it.
    sched.apply(Interrupt::Deliberate {
        session: 0,
        question: Deliberation {
            prompt: "fold this in".into(),
            inject: Some(vec![9, 9]),
        },
    });
    assert_eq!(sched.session_count(), 1, "an Inject decision must not fork");
    sched.run_until_idle(&ctl, TimeBudget::none());

    let finished = sched.finished_sessions();
    assert_eq!(finished.len(), 1);
    assert!(
        finished[0].generated().windows(2).any(|w| w == [9, 9]),
        "the injected context should be folded into the output"
    );
}

#[test]
fn gate_branch_forks_and_shares_prefix() {
    let ctl = Control::new();
    let mut sched = Scheduler::with_gate(Arc::new(StubGate::always_branch()));
    sched.spawn(make_session(0));

    // Generate two tokens, then deliberate mid-generation.
    sched.slice(&ctl, TimeBudget::none());
    sched.slice(&ctl, TimeBudget::none());
    sched.apply(Interrupt::Deliberate {
        session: 0,
        question: Deliberation {
            prompt: "explore an alternative".into(),
            inject: Some(vec![9, 9]),
        },
    });
    assert_eq!(sched.session_count(), 2, "a Branch decision must fork one new session");
    sched.run_until_idle(&ctl, TimeBudget::none());

    let gens: Vec<Vec<u32>> = sched
        .finished_sessions()
        .iter()
        .map(|s| s.generated().to_vec())
        .collect();

    assert_eq!(gens.len(), 2);
    // Both branches share the pre-fork prefix (the two tokens already emitted).
    assert_eq!(gens[0][..2], gens[1][..2], "branches must share the pre-fork prefix");
    // Exactly one folded in the injected context; the fork explores without it.
    assert_eq!(
        gens.iter().filter(|g| g.windows(2).any(|w| w == [9, 9])).count(),
        1,
        "exactly one path should contain the folded-in context"
    );
}

/// A custom gate that uses the *context* (not just the question) — demonstrating
/// that [`Gate`] is a pluggable trait, the seam where a decision model lands.
struct ContextLengthGate {
    branch_before: usize,
}

impl Gate for ContextLengthGate {
    fn decide(&self, _q: &Deliberation, ctx: &Context) -> Decision {
        if ctx.generated_tokens.len() < self.branch_before {
            Decision::branch()
        } else {
            Decision::inject()
        }
    }
}

#[test]
fn custom_gate_is_pluggable() {
    let ctl = Control::new();
    // Branch only while fewer than 3 tokens have been generated.
    let mut sched = Scheduler::with_gate(Arc::new(ContextLengthGate { branch_before: 3 }));
    sched.spawn(make_session(0));

    // After 2 tokens, the context length is 2 < 3, so the gate branches.
    sched.slice(&ctl, TimeBudget::none());
    sched.slice(&ctl, TimeBudget::none());
    sched.apply(Interrupt::Deliberate {
        session: 0,
        question: Deliberation {
            prompt: "any".into(),
            inject: Some(vec![9]),
        },
    });
    assert_eq!(sched.session_count(), 2, "gate should have branched while early");
    sched.run_until_idle(&ctl, TimeBudget::none());
}
