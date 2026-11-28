# Measurements: preemption latency on real compute

This documents item 5 of the roadmap — binding a real tensor backend and
measuring the actual preemption-latency distribution, rather than asserting a
theoretical bound.

## What was measured

A real transformer decoder (RMSNorm + multi-head attention with a growing KV
cache + SwiGLU MLP per layer, final RMSNorm + `lm_head`) is run on the CPU
through the `candle-core` backend behind the `Backend` trait. Weights are
randomly initialized — weight *values* do not affect matmul timing, only shapes
do — so the timings are faithful for the compute graph.

An "interrupt source" thread fires interrupts at a fixed rate and records the
fire time; the decode loop polls the `Control` token once per step and records
how long it takes to observe the interrupt and yield.

```
cargo run --release --example measure_latency --features candle \
    <hidden> <n_layers> <n_heads> <vocab> <samples> <interval_ms>
```

## Environment

- CPU-only: Intel Core i7-8650U (4 cores / 8 threads, mobile), 15 GiB RAM.
- `candle-core` 0.11 with its pure-Rust `gemm` kernels (no MKL/OpenBLAS, no GPU).
- Single-threaded GEMM; a machine with MKL or a GPU would be much faster, but the
  *shape of the result* (latency ≈ one step) is hardware-independent.

## Results

### Config A — `hidden=512, n_layers=8, n_heads=8, vocab=32000` (1000 samples)

| distribution | median | mean | p95 | p99 | max |
|---|---|---|---|---|---|
| layer time | 2.8 ms | 2.9 ms | 3.4 ms | 4.0 ms | 4.9 ms |
| **step time** (poll interval) | 2.8 ms | 2.6 ms | 5.5 ms | 6.0 ms | 9.9 ms |
| **preemption latency** | 1.8 ms | 2.1 ms | 4.5 ms | 4.9 ms | 8.8 ms |

### Config B — `hidden=768, n_layers=12, n_heads=12, vocab=32000` (500 samples)

| distribution | median | mean | p95 | p99 | max |
|---|---|---|---|---|---|
| layer time | 6.0 ms | 6.5 ms | 9.0 ms | 9.5 ms | 9.8 ms |
| **step time** (poll interval) | 5.9 ms | 6.0 ms | 10.4 ms | 12.9 ms | 16.1 ms |
| **preemption latency** | 5.0 ms | 5.8 ms | 9.4 ms | 12.0 ms | 15.0 ms |

## What the numbers say

1. **Layer-granularity preemption works.** The decode yields within one step:
   the median interrupt→yield latency (~1.8 ms / ~5.0 ms) is *less than* one
   layer time (~2.8 ms / ~6.0 ms), because an interrupt that lands mid-step waits
   only for the *remainder* of that step — uniformly distributed, hence ~half a
   step on average. The bound holds: **preemption latency ≤ one step**, and a
   step is one layer, one embed, one `lm_head`, or one sample.

2. **The worst case is set by the single largest matmul, not a layer.** In both
   configs the `step time` p99/max is ~2× the layer time. That tail is the
   `lm_head` — the `[1, hidden] × [hidden, vocab]` projection, which at
   `vocab=32000` is the biggest single matmul in the whole decode step
   (~16–25M MACs, several times larger than one transformer layer). The
   preemption-latency p99/max tracks it.

3. **This is why `Finalize` is its own state.** Because the `lm_head` gets its
   own poll point, an interrupt can land *between* the last layer and the
   `lm_head` — it never has to wait out `layer + lm_head` back-to-back. The
   remaining gap is that the `lm_head` matmul itself is a single uninterruptible
   operation.

## Implication for the design

If sub-`lm_head` preemption ever matters (a hard-ish bound tighter than ~5–12 ms
on CPU), the fix is the same trick applied one level down: **tile the `lm_head`
GEMM** and poll `Control` between tiles, exactly as one would tile a layer for
sub-layer granularity. This is roadmap item 7 — it is a kernel change, not an
architecture change; the scheduler, `Control` token, and continuation state are
unchanged.

For the RTOS framing: the runtime behaves like a cooperative scheduler with a
poll point per layer, and its worst-case interrupt latency is the worst-case
duration of *one* kernel invocation, currently dominated by the `lm_head`. That
is a precise, measured, and honest statement of the soft-real-time guarantee —
no WCET hand-waving.

---

## Item 7: tiling the `lm_head`

The finding above — "the worst case is the `lm_head`, not a layer" — is exactly
what roadmap item 7 addresses. The fix is the same trick one level down: split
the `lm_head` matmul along the vocabulary dimension into chunks, and add a poll
point between chunks. In the `Backend` trait this is `logits_chunks()` +
`logits_chunk(i)`, and in the session it is the `Finalize { chunk, logits }`
state, which resumes mid-`lm_head` without recomputing already-done chunks
(proven by `tests/preempt.rs::preempt_mid_logits_preserves_output`).

Measured cleanly (no interrupt thread, pure decode; `hidden=384, n_layers=4,
vocab=65536`), so the comparison isolates the matmul from scheduling noise:

| config | `lm_head` chunk (med / max) | **max step (poll interval)** |
|---|---|---|
| monolithic `lm_head` (`chunk=0`) | 8.9 ms / 13.1 ms | **13.2 ms** |
| tiled `lm_head` (`chunk=4096`, 16 chunks) | 0.60 ms / 1.6 ms | **4.1 ms** |

**The tiling cut the worst-case poll interval by 3.2×, from ~13 ms down to
~4 ms — which is now a *layer*, the next-largest unit.** The `lm_head` is no
longer the bottleneck; per-chunk cost (~0.6 ms) is comfortably below a layer
(~2 ms). The worst-case preemption latency tracks this: bounded by one step,
and one step is now bounded by one layer.

The remaining ceiling is a single transformer layer (~2–4 ms on this CPU). If a
tighter bound is ever needed, the same chunking applies to the layer GEMMs
(QKV/output/MLP projections) — a kernel change, not an architecture change; the
scheduler, `Control` token, and continuation state are untouched.

