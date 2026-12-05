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

---

## GPU: Gemma 3 27B on the DGX Spark (GB10, CUDA)

The same `Backend` layer loop, but with the **real** main model — Gemma 3 27B in
bf16 — on the NVIDIA GB10 (Grace-Blackwell, 128 GB unified memory, compute
capability 12.1, CUDA 13.0). This is the number the whole design exists for: the
per-layer preemption bound of a real 27B model on real GPU hardware.

> **Serving note:** the deployed server now runs Gemma 3 **4B** (`gemma3_4b()`) so
> the preemptible runtime and the vLLM baseline fit side-by-side in 128 GB. This
> section's 27B timings remain the documented per-layer bound of a full-size
> model; the 4B layer time is proportionally smaller.

A warm-up pass runs before timing: the first bf16 kernel invocation JIT-compiles
the PTX for sm_121, a one-time ~7 s cost that would otherwise dominate `max`.

```
cargo run --release --features "gemma-loader cuda" --example gemma_latency -- \
    <model_dir> cuda <tokens> [interval_ms]
```

### Pure decode (8 tokens, post-warm-up; 496 layer samples)

| distribution | median | mean | p95 | p99 | max |
|---|---|---|---|---|---|
| **layer time** | 4.09 ms | 4.19 ms | 5.01 ms | 5.39 ms | 5.58 ms |
| lm_head chunk time | 0.26 ms | 0.27 ms | 0.35 ms | 0.39 ms | 0.66 ms |
| step time (poll interval) | 0.37 ms | 2.16 ms | 4.59 ms | 5.19 ms | 5.59 ms |

### Preemption latency (16 tokens, 2 ms interrupt interval)

| distribution | median | mean | p95 | p99 | max |
|---|---|---|---|---|---|
| layer time | 4.08 ms | 4.11 ms | 4.23 ms | 5.06 ms | 5.57 ms |
| step time (poll interval) | 0.28 ms | 2.12 ms | 4.15 ms | 4.78 ms | 5.59 ms |
| **preemption latency** | 1.61 ms | 1.49 ms | 2.11 ms | 2.89 ms | 3.43 ms |

### What the GPU numbers say

1. **The real 27B's per-layer time on the GB10 is ~4.1 ms** — that is the
   layer-granularity preemption bound, on the real model, on real hardware.
2. **Preemption latency is ~1.6 ms median / ~2.9 ms p99 / ~3.4 ms max** — *less
   than one layer*, because an interrupt that lands mid-step waits only for the
   remainder of that step (uniformly distributed, hence ~half a step on
   average). The bound holds: **preemption latency ≤ one layer ≈ 4.1 ms**.
3. **The tiled `lm_head` is negligible** (0.26 ms/chunk, 65 chunks over
   `vocab=262208`): the layer, not the `lm_head`, is the ceiling. The chunking
   that mattered so much on CPU (13 ms → 4 ms) is a non-issue on GPU.
4. **One cold-start caveat**: the first bf16 kernel call JIT-compiles the PTX
   (~7 s). A production runtime would pre-warm (or precompile to cubin) at load.

