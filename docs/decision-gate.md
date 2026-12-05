# Research note: a decision gate at the interrupt point

**Branch:** `research/decision-gate` · status: 3-way gate implemented + trained

## The idea

At a *deliberation* interrupt — a moment where an agent has a genuine choice —
consult a small **decision model** that answers one typed question:

> Should this interruption be folded into the current path, explored as a
> divergent branch, or should the current path be abandoned?

The model's answer is a **gate on branching**: most interruptions fold in cheaply
(single path, append-only KV), a few fork a divergent path, and the ones that
make the current work obsolete are **abandoned** outright — the divergent
original branch is killed and its KV freed, so no compute is wasted continuing a
path the user has already left behind.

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
to promote the snapshot into a branch or abandon it.

## What is implemented

- `gate.rs` — `Deliberation` (question + inject tokens), `Context`, `Decision`,
  `Action::{Inject, Branch, Abandon}`, and the object-safe `Gate` trait.
  `StubGate` is a keyword heuristic (`always_inject`, `always_branch`, or
  hint-based).
- `Backend::fork` — COW fork for `DummyBackend` (via `KvHandle::fork`) and
  `CandleBackend` (Arc-backed tensors diverge on the next `cat`).
- `Session::fork` — clones the exact `(position, layer, rng)` context so a branch
  *continues* rather than restarts.
- `Session::truncate_to` / `Backend::truncate_to` — the **abandon** mechanism:
  roll the KV cache back to the turn boundary and drop the partial response,
  rather than forking.
- `Interrupt::Deliberate` + `Scheduler::deliberate` — snapshot → gate → inject /
  branch / abandon, with finished sessions retained for inspection.

`tests/decision_gate.rs` proves the load-bearing properties: `fork` captures
state bit-for-bit and does not recompute the prefix; an `Inject` decision does
not fork; a `Branch` decision forks one new session sharing the pre-fork prefix.

## The seam (where the real model lands)

The real gate is the trained classifier served by `OrtGate` (`src/gate_ort.rs`,
feature `ort`):

- **State** → render `Context.generated_tokens` to text via the main model's
  detokenizer (`OrtGate::with_renderer`), then form `"{question} [SEP] {context}"`.
- **Typed question** → the `Deliberation.prompt`, encoded by the classifier's
  tokenizer (`bert-base-uncased`).
- **Answer** → three logits (`fold`, `branch`, `abandon`); softmax → argmax maps
  them to `Action::{Inject, Branch, Abandon}` with the winning class's
  probability as `confidence`. A low-confidence band (`OrtGate::with_abstain`)
  defers to `Inject` (the safe default).

The classifier is trained to answer this question directly; see
[`classifier-training.md`](classifier-training.md) and
[`../training/README.md`](../training/README.md).

## The research question

> Does a learned fold/branch/abandon gate reduce total decode compute (branches
> explored × cost) at fixed task success, versus **always-inject**,
> **always-fork**, and the **`StubGate` heuristic**?

## Next steps

1. *(future)* An asynchronous gate driven as a scheduler session (the
   snapshot-already-taken design makes this a drop-in).
2. *(future)* A tiny fold/branch/abandon benchmark (a task where branching
   sometimes pays) to compare the gate against the baselines.
3. *(future)* Merge task-reward labels into the distilled dataset and re-run
   `train.py` on the union.
