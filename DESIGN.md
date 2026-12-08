# Preempt — a preemptible, resumable LLM inference runtime

**Design Document** · v0.1

> An LLM inference runtime in Rust, structured like a small real-time operating
> system. A generation is a *task*, not a function call: it can be preempted at a
> bounded point and resumed with its attention state intact.

---

## 1. Problem statement

`llama.cpp` (and every other production inference engine) runs decode as a
straight-line loop:

```rust
for layer in 0..n_layers {
    residual = model.layer(layer, residual, &mut kv);
}
```

That loop is monolithic. If a higher-priority event arrives — a sensor interrupt
on a robot, a user pressing *stop*, a tool result coming back mid-generation, a
steering request — the engine has only two choices: finish the current token
(latency of one full decode step, milliseconds to tens of milliseconds), or throw
the work away and lose the attention state it has already built.

An RTOS never has this problem. Its answer to "something urgent happened" is the
same three-step dance every time:

1. **Save the running task's context** (its registers — here, its in-flight state),
2. **Run the interrupt handler** immediately,
3. **Restore the context and resume** exactly where it left off.

This document specifies an inference runtime that does the same, with the
attention state standing in for the register file.

### Goals

- **Bounded preemption latency.** Interrupts are observed within one *layer*
  of compute, not one full token.
- **Zero-loss resume.** Pausing never recomputes past work and never corrupts the
  KV cache. The state in the attention heads is *held*, not rebuilt.
- **Backend-agnostic core.** Scheduling and preemption logic is independent of
  whether layers execute on CPU, CUDA, or a future accelerator.
- **Soft real-time, honestly stated.** Bounded *with high probability*, not a hard
  WCET guarantee (see §6).

### Non-goals

- Hard real-time guarantees. A GEMM's runtime is input- and bandwidth-dependent;
  you cannot bound it tightly without worst-case early-exit.
- A new model format or a new set of GPU kernels. We build the *scheduler and
  control plane*; the compute comes from existing backends (candle, cuBLAS, etc.).

---

## 2. The central insight: state is cheap, interrupt *points* are the hard part

The user-facing phrase "maintaining state in the attention heads" captures the
entire feasibility argument. Let's make it precise.

### 2.1 What "the state" actually is

During autoregressive decode, the complete state of a generation is:

| State | Size (7B, 4k ctx) | Notes |
|---|---|---|
| **KV cache** (per-head K/V, all past positions) | ~0.5–2 GB | The attention state. Append-only during decode. |
| **Residual stream** (hidden state in flight) | ~KBs | The token being computed, carried layer-to-layer. |
| **Position + layer counters** | 2 integers | Where in the decode we are. |
| **Sampler RNG** | 8 bytes | Where the nondeterminism lives. |

The KV cache is *already resident in memory*. It is never moved by a pause. To
preempt, we do **not** copy it — we stop advancing a pointer and remember
`(position, layer, residual, rng)`. That is the whole context switch.

The reason this works is that a transformer layer boundary is already a
checkpoint: each layer finishes writing its own K/V into the cache and hands the
residual forward. There is no "half-finished attention" to preserve — the
residual *is* the complete continuation.

### 2.2 The tradeoff that decides everything

Interrupts are only "immediate" if the compute notices them quickly. How quickly
depends on where we put the poll points:

| Yield granularity | Preempt latency (7B, ballpark) | Cost |
|---|---|---|
| Request / turn | 100 ms – seconds | none |
| Token | 10–80 ms (CPU), 5–20 ms (GPU) | one flag check per token |
| **Layer** | 0.5–2 ms (CPU), 0.2–0.6 ms (GPU) | one flag check per layer |
| GEMM tile | <100 µs | rewrite kernels, lose cuBLAS/MKL, few–10% overhead |

**Design decision: layer granularity is the sweet spot.** It delivers
sub-millisecond-to-few-millisecond preemption — below the control-loop rate of
robotics (1–10 ms), audio (1–10 ms), and human perception (~10 ms) — while leaving
the GEMM kernels completely untouched. We keep cuBLAS/MKL/oneDNN per layer and
accept a single `if` per layer.

This is not a compromise we discovered in isolation; it is the point the 2026
systems literature is converging on (PulseInfer interleaves at *layer*
granularity "inspired by the OS interrupt model"; ConServe and Valve preempt at
layer boundaries; see `docs/scheduling.md` for references).

---

## 3. The RTOS mapping

| RTOS concept | Runtime equivalent |
|---|---|
| Task / thread | An inference **session** (one generation) |
| Priority / deadline | Request priority, or an explicit reaction deadline |
| Context switch (save regs) | Save `(position, layer, residual, rng)`; hold a KV handle — no copy |
| ISR (runs to completion) | High-priority handler: force-EOS, inject tokens, steer, reprioritize |
| Preemption latency | Time between poll points = one layer |
| Bottom half / deferred interrupt | ISR sets a flag + raises a priority; the decode kernel polls it |
| Memory arena / paging | **Paged KV cache**; the scheduler owns blocks, sessions hold block IDs |
| Priority inheritance | Prevent a low-priority session from blocking an interrupt on a shared lock |
| Tickless scheduler | Pop the highest-priority ready session, run it for a time slice |

---

## 4. Architecture

```
                    ┌──────────────────────────────┐
                    │   Interrupt sources          │
                    │  (signals, async events,     │
                    │   hardware, tool results)    │
                    └──────────────┬───────────────┘
                                   │ Interrupt { .. }
                                   ▼
                    ┌──────────────────────────────┐
                    │      Scheduler (kernel)      │
                    │  ready queue (priority/EDF)  │
                    │  paused set                  │
                    │  interrupt dispatch          │
                    └───────┬──────────────┬───────┘
                     spawn/ │              │ control token
                    requeue │              ▼
                    ┌───────┴───────┐   ┌──────────────────────────────┐
                    │   Session     │◄──│   Control (atomics)          │
                    │  continuation │   │  preempt flag + priority      │
                    └───────┬───────┘   └──────────────────────────────┘
                            │ holds handle (no copy)
                    ┌───────▼────────────────────────┐
                    │      Paged KV cache (arena)    │
                    │  blocks shared via Arc (COW)   │
                    └────────────────────────────────┘
                            │ runs layers through
                    ┌───────▼────────┐
                    │    Backend     │   ← candle / CUDA / stub
                    └────────────────┘
```

### 4.1 The continuation (the "task context")

A session is a **resumable state machine**, not a live stack:

```rust
enum DecodeState {
    Embed,                              // begin the forward pass for the next token
    InToken { layer: usize },           // mid-token: the next layer to run
    Finalize,                           // last layer done; compute logits (lm_head)
    Sampling { logits: Vec<f32>, rng: Rng }, // logits ready, about to sample
    Finished,
}
```

Notice what is *not* here: the residual stream and the KV cache. Those live
**inside the backend**, which is owned by the session. The context switch
therefore records only a layer index, a position, and an RNG — everything heavy
stays put, on-device, without being copied through a host buffer at every layer
boundary. The `InToken { layer }` variant *is* the context switch: preempting at
layer `l` means returning to the scheduler holding `(l, position, rng)`;
resuming means dropping back into `InToken { layer: l }` and continuing.

`Finalize` is a deliberate separate state: the `lm_head` projection is often the
single largest matmul in a decode step, so it gets its own poll point rather than
being bundled with the last layer (see `docs/measurements.md`).

### 4.2 The control token (the "interrupt flag")

```rust
struct Control {
    preempt_pending: AtomicBool,   // an interrupt wants the core
    preempt_priority: AtomicI32,   // priority of the highest pending interrupt
}
```

The decode kernel checks `Control::should_preempt(session_priority)` **once per
layer** — one relaxed atomic load and one comparison. Cost on the hot path:
effectively zero.

### 4.3 The interrupt (the "ISR request")

```rust
enum Interrupt {
    ForceEos   { session: SessionId },
    Inject     { session: SessionId, tokens: Vec<u32> }, // force-decode next
    Steering   { session: SessionId, delta: Vec<f32> },  // activation steering
    Reprioritize { session: SessionId, priority: i32, deadline: Option<Instant> },
    Pause      { session: SessionId },
    Resume     { session: SessionId },
}
```

An interrupt is *dispatchable state*, applied between slices. Crucially, the
handler does not run inside the matmul — it runs in the scheduler, and the decode
*observes* it at the next poll point. See §7 for why this two-tier split matters.

---

## 5. Two-tier interrupt handling: reaction vs. redirection

"Take an interrupt immediately" means two different things, and conflating them
is the classic mistake.

- **Reaction** — run a handler *right now* — does not require interrupting the
  matmul at all. The decode runs on its own thread/core; the handler runs
  concurrently; the decode observes the result lazily. This is Linux's "bottom
  half" pattern, and it costs nothing on the hot path.

- **Redirection** — the interrupt must *change* the generation (stop it, inject a
  token, steer it) — requires the decode to become *coherent* with the interrupt,
  which is exactly what the layer-granularity poll point provides.

The synthesis is two-tier:

1. An **immediate path**: a dedicated handler thread (or another core) reacts to
   the interrupt instantly, sets `Control` flags, updates priorities.
2. A **coherent path**: the decode kernel polls `Control` once per layer and
   yields, so redirection is applied within one layer-time.

You get "immediate reaction" without paying for "expensive preemption", and
"correct redirection" without racing the matmul.

---

## 6. Soft vs. hard real-time (an honest statement)

An RTOS gives bounded latency because its ISRs are tiny and deterministic. A
matmul is neither. What we can promise:

- **Soft real-time**: preemption latency is bounded *with high probability* to one
  layer-time, achieved via layer-granularity yields, time budgets, and (optionally)
  worst-case early-exit that aborts an overrunning layer.

What we cannot promise is a hard WCET. Document this loudly; the distinction is
what separates a credible system from a misleading one.

---

## 7. Failure modes (and how we address them)

1. **Priority inversion.** A low-priority session holds a lock (block allocator,
   KV page table) that a high-priority interrupt needs. Classic RTOS bug. We use
   lock-free block allocation and, where locking is unavoidable, priority
   inheritance / ceiling protocols (§ `docs/scheduling.md`).
2. **Fork/branch on interrupt.** Pause-and-resume is free (append-only KV), but
   *branching* — try a steering path, keep the pre-interrupt state to fall back to
   — requires **copy-on-write KV blocks**. This is the expensive case and the
   subject of `docs/kv-cache.md`.
3. **Sampler state.** The RNG is where nondeterminism lives; it must be
   snapshotted with the session or a resumed generation diverges from an
   uninterrupted one.
4. **Block fragmentation.** Many interleaved sessions of different lengths
   fragment the KV arena. Paged allocation (fixed-size blocks) plus a free list
   avoids the fragmentation that contiguous per-session buffers would cause.
5. **Recompute on resume.** A naive "resume" that restarts from layer 0 silently
   doubles compute. The continuation must remember its exact `(layer, residual)`.

---

## 8. Crate layout

```
preempt/
├── DESIGN.md            ← this document
├── docs/
│   ├── scheduling.md    ← priority/EDF/inheritance deep dive
│   └── kv-cache.md      ← paged KV + fork-on-write deep dive
├── src/
│   ├── lib.rs           ← public API
│   ├── backend.rs       ← Backend trait + Tensor (backend-agnostic core)
│   ├── control.rs       ← Control token, Interrupt, interrupt queue
│   ├── session.rs       ← Session, DecodeState, Yield, Rng, sampling
│   ├── scheduler.rs     ← ready queue, priorities, interrupt dispatch
│   ├── kv.rs            ← PagedKvCache / KvHandle, COW fork
│   └── dummy.rs         ← reference backend (deterministic, for tests)
└── tests/
    └── preempt.rs       ← proves preempt+resume preserves state & output
```

The core crate is intentionally dependency-free (`std` only). A real backend
(candle, CUDA) plugs in behind the `Backend` trait without touching the
scheduler. A `candle-core` backend ships behind the `candle` feature flag.

---

## 9. What the prototype proves

`tests/preempt.rs` asserts the two properties the whole idea rests on:

1. **State preservation.** Interrupt a generation mid-token (between layers),
   resume, and the emitted tokens are byte-identical to an uninterrupted run with
   the same seed.
2. **No recompute.** The total number of layer invocations is identical whether
   or not the generation was preempted — resume continues, it does not restart.

Plus a third, in the KV module: **fork-on-write** produces two divergent,
independently-writable generations from one shared prefix, at the cost of one
block copy, with the parent's state untouched.

And a fourth, measured on real compute: **the preemption latency is bounded by
one step.** See `docs/measurements.md` for the numbers — the short version is
that the median interrupt→yield latency is ~half a layer (interrupts land
mid-step uniformly), and the worst case is set by the single largest matmul,
the `lm_head`.

---

## 10. Roadmap

1. **Design doc** — done (this document).
2. **Prototype** — resumable `step()`/`run()` loop, `Control` token, scheduler,
   paged KV, reference backend, the tests above.
3. **Scheduling theory** — `docs/scheduling.md`.
4. **Fork-on-write KV** — `docs/kv-cache.md` + `kv.rs`.
5. **Bind a real backend** — done: `candle-core` backend + latency measurement
   (`docs/measurements.md`).
6. *(future)* Priority-inheritance lock primitives and deadline admission control.
7. **Tile the `lm_head`** — done: chunked logits (`logits_chunks`/`logits_chunk`)
   with poll points inside the matmul; cuts worst-case poll interval ~3×
   (`docs/measurements.md#item-7-tiling-the-lm_head`).
8. **CUDA backend** — `CandleBackend::cuda(cfg, ordinal)` + the `cuda` feature +
   `Dockerfile.cuda` + a gated test. Validated on the NVIDIA GB10 (DGX Spark) via
   `GemmaBackend::from_safetensors_cuda` (~4.1 ms/layer, `docs/measurements.md`).
9. *(future)* Tile the layer GEMMs for sub-layer preemption, and pipeline CUDA
   layers with streams/events instead of per-layer `synchronize()`.
