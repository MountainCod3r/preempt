# Scheduling: priorities, deadlines, and priority inheritance

This document specifies the scheduling model behind the runtime's "RTOS"
character. It is a *soft* real-time scheduler: it bounds preemption latency with
high probability, but it does not (and cannot) provide hard worst-case execution
time guarantees. Being honest about that boundary is part of the design.

---

## 1. The task model

A *task* is a [`Session`](../src/session.rs) — a resumable generation. Each task
carries two scheduling attributes:

- **priority** (`i32`): a static or dynamically assigned urgency level. Higher
  runs first. This is the analogue of an RTOS task priority.
- **deadline** (`Option<Instant>`): an absolute time by which the *next* unit of
  output is expected. `None` means "no deadline." A deadline is the analogue of a
  periodic task's period.

The scheduler combines the two into a single ready-queue key: **priority first,
then earliest deadline, then FIFO**. This is a fixed-priority scheduler with
earliest-deadline-first as the tie-breaker — simple, predictable, and cheap to
implement with a binary heap (see [`QueueEntry`](../src/scheduler.rs)).

## 2. Why not pure EDF?

Earliest-deadline-first is optimal for *hard* deadlines on *known* execution
times. Neither holds here:

1. **Execution time is data-dependent.** A layer's GEMM cost depends on input,
   cache state, and memory bandwidth — it is not a fixed `C`.
2. **Deadlines are soft.** Missing one degrades a response; it does not fail the
   system.

So we use priority as the primary key (deterministic, starvation-controllable via
aging) and deadline only to break ties *within* a priority class. If a deadline
matters, the caller raises the task's priority as the deadline approaches — a
deadline-driven *promotion*, rather than a deadline-driven *sort*. This is the
same trick rate-monotonic systems use, applied dynamically.

### Priority promotion on deadline approach

```
fn effective_priority(task) -> i32 {
    let base = task.priority;
    let urgency = match task.deadline {
        None => 0,
        Some(d) => {
            let remaining = d.saturating_duration_since(now());
            if remaining < panic_window { MAX } else { 0 }
        }
    };
    base + urgency
}
```

A task within `panic_window` of its deadline is promoted to the top, giving it a
chance to meet the deadline instead of being starved by a run of same-priority
peers.

## 3. Preemption: the poll point is the latency bound

The decode kernel polls [`Control`](../src/control.rs) once per layer. Therefore:

> **Preemption latency ≤ one layer-time + scheduling overhead.**

Layer-time for a 7B model is on the order of 0.5–2 ms on CPU and 0.2–0.6 ms on
GPU. That is below the control-loop rate of robotics (1–10 ms), audio (1–10 ms),
and human perception (~10 ms). It is achieved without touching the GEMM kernels
— the single `if` per layer costs effectively nothing.

Two refinements are documented but not yet implemented:

- **Interrupt coalescing** — if several interrupts arrive during one layer, they
  are all applied at the next poll point; the scheduler should batch them rather
  than re-preempting once per interrupt.
- **Early-exit for hard-ish bounds** — if a deadline *must* be met, the decoder
  can abort a layer mid-GEMM and retry, or return a degraded (shorter) response.
  This is the only route toward anything resembling a hard bound, and it costs
  throughput.

## 4. Priority inheritance and the priority-inversion trap

The classic RTOS bug: a low-priority task holds a lock (here: the KV block
allocator or the page-table mutex) that a high-priority interrupt needs. The
high-priority task blocks on the lock held by the low-priority task, which is in
turn preempted by a *medium*-priority task — so the high-priority task waits on
the medium task, inverting priority.

Three standard countermeasures, in order of preference for this runtime:

1. **Avoid the shared lock entirely.** Block allocation from the KV free-list is
   lock-free (compare-and-swap on a free-list head). The page table itself is
   per-session, so no cross-task lock is needed for the common path.
2. **Priority ceiling protocol** where a lock is unavoidable: every lock carries
   a ceiling equal to the highest priority of any task that may take it, and a
   task holding the lock runs at that ceiling.
3. **Priority inheritance**: a blocked high-priority task lends its priority to
   the lock holder, so the holder is not preempted by the medium task.

The current prototype sidesteps inversion by making the KV arena per-session (no
shared allocator) and the ready queue single-threaded. The moment we move to a
shared cross-session arena (§ [`kv-cache.md`](kv-cache.md#6-a-shared-arena)), a
lock-free free-list becomes mandatory.

A minimal ceiling lock is straightforward in Rust and is the intended primitive:

```rust
struct CeilingMutex<T> {
    inner: std::sync::Mutex<T>,
    ceiling: i32,
}
// On acquire, the caller raises its effective priority to `ceiling`
// for the duration of the critical section.
```

## 5. What "deadline" even means for a variable-time matmul

A deadline on a *generation* is ill-defined — a generation is an open-ended
sequence of tokens. Deadlines make sense on two coarser units:

- **Time-to-first-token (TTFT)**: the prefill must finish by `d`.
- **Per-token decode latency**: the next token must be emitted by `d` (relevant
  for speech and real-time control, where a token is the unit of reaction).

The scheduler therefore attaches deadlines to the *next unit of output*, not the
whole generation, and treats a miss as a signal to (a) promote the task, (b)
reduce its budget (emit a shorter or coarser answer), or (c) abort to a safe
state. This matches how an embodied agent actually fails: it does not "miss a
deadline and crash" — it reacts late, and a late-but-sound reaction is still
useful.

## 6. Soft vs. hard real-time, stated plainly

| | Hard RTOS | This runtime |
|---|---|---|
| ISR latency | bounded, µs, deterministic | bounded *in probability* to ~1 layer |
| Worst-case task time | known `C` (WCET) | unknown, data-dependent |
| Guarantee | deadline always met | deadline met with high probability |
| When it misses | system failure | degraded/late response |

The runtime is a **soft real-time** scheduler. It buys the *interface* of an RTOS
(preempt, priority, deadline) without the *guarantee*, because the guarantee is
unattainable on variable-time tensor compute. The honest framing matters: an
embodied agent that treats this as hard real-time will make safety claims it
cannot support.

## 7. References

The layer-granularity preemption point is not our invention; it is the point the
2026 serving-systems literature is converging on:

- **PulseInfer** — interleaves decode at *layer* granularity, explicitly
  "inspired by the OS interrupt model."
- **ConServe** — preempts offline inference at layer boundaries to harvest GPU.
- **Valve / Sereno** — bound preemption latency and rate to protect online
  requests.
- **"Deadline- and Freshness-Aware LLM Scheduling on Unified-Memory Platforms"**
  — frames the *choice of suspension point* as the latency-vs-overhead tradeoff
  this document §3 describes.
- **TypeGo — "An OS Runtime for Embodied Agents"** — the closest whole-system
  precedent: treats LLM inference as one task among real-time tasks and notes
  that raw LLM inference is too slow for real-time reaction, motivating exactly
  the preemption and prioritization described here.
