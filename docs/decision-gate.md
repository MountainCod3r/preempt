# Research note: a decision gate at the interrupt point

**Branch:** `research/decision-gate` · status: plumbing + heuristic baseline

## The idea

At a *deliberation* interrupt — a moment where an agent has a genuine choice —
consult a small **decision model** that answers one typed question:

> Should this interruption be folded into the current path, or explored as a
> divergent branch?

The model's answer (with a calibrated probability, and ideally an *abstain*
escape hatch) is a **gate on branching**: most interruptions fold in cheaply
(single path, append-only KV), and only the ones the gate judges worth exploring
fork a divergent path. This limits the combinatorial blow-up of unbounded
branching.

## Why this fits the runtime

The runtime already has the three primitives this needs:

1. **Copy-on-write fork** (`Backend::fork`) — a fork is a cheap page-table clone
   that shares the KV prefix and copies only on the first divergent write.
2. **A preemptible scheduler** — the gate can run as *another session* at high
   priority, inheriting priorities/budgets/preemption.
3. **Typed interrupts** — `Interrupt::Deliberate` is the seam where the gate is
   consulted, distinct from reaction interrupts (safety stop, force-EOS) which
   must *never* pay gate latency.

The latency tension (the runtime targets sub-ms-to-few-ms; a decision model is
tens of ms) is resolved by **"snapshot now, decide later"**: the scheduler takes
a cheap fork snapshot at the exact pre-interrupt state, continues the original on
the conservative *inject* path, and lets the gate decide asynchronously whether
to promote the snapshot into a branch.

## What is implemented

- `gate.rs` — `Deliberation` (question + inject tokens), `Context`, `Decision`,
  `Action::{Inject, Branch}`, and the object-safe `Gate` trait. `StubGate` is a
  keyword heuristic (`always_inject`, `always_branch`, or hint-based).
- `Backend::fork` — COW fork for `DummyBackend` (via `KvHandle::fork`) and
  `CandleBackend` (Arc-backed tensors diverge on the next `cat`).
- `Session::fork` — clones the exact `(position, layer, rng)` context so a branch
  *continues* rather than restarts.
- `Interrupt::Deliberate` + `Scheduler::deliberate` — snapshot → gate → inject or
  spawn, with finished sessions retained for inspection.

`tests/decision_gate.rs` proves the three load-bearing properties:
`fork` captures state bit-for-bit and does not recompute the prefix; an `Inject`
decision does not fork; a `Branch` decision forks one new session sharing the
pre-fork prefix.

## The seam (where a real model lands)

`StubGate` implements `Gate::decide(&Deliberation, &Context) -> Decision`. A real
gate replaces it with the same signature, e.g. a *laya*-style decision model:

- **State** → render `Context.generated_tokens` to text (tokenizer) or a
  distilled summary, plus the `Deliberation.prompt`.
- **Typed question** → `choice` over `{inject, branch}` (or a `noul` "is a
  divergent branch worth exploring?").
- **Answer** → `Decision { action, confidence }`, with an **abstain → inject**
  policy for low confidence (the safe default).

A synchronous classifier fits `Gate` directly. An *asynchronous* gate (the gate
as its own preemptible session) needs a "pending decision" queue in the
scheduler — left as future work, but the snapshot-already-taken design makes it a
drop-in.

## The research question

> Does a learned fork/inject gate reduce total decode compute (branches
> explored × cost) at fixed task success, versus **always-inject**,
> **always-fork**, and the **`StubGate` heuristic**?

Two cautions from the decision-model benchmarks (Oct 2026):

1. The raw laya checkpoint is weak out of the box (~54% on the mixed benchmark)
   and is meant to be *fine-tuned* on your own decisions — so a real gate needs
   fork/inject labels, or a conservative abstain-to-inject policy.
2. *Escape-hatch behavior* (how readily the model says "none of these" / abstains)
   moved accuracy more than model size — for a fork gate, tuning "when to abstain
   → inject" is most of the work.

## Next steps on this branch

1. *(future)* An asynchronous gate driven as a scheduler session.
2. *(future)* A tiny fork/inject benchmark (a task where branching sometimes
   pays) to compare the gate against the baselines.
3. *(future)* Fine-tune a small decision model (or use laya with fitted
   thresholds) and drop it behind `Gate`.
