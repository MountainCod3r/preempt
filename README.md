# Preempt

A **preemptible, resumable LLM inference runtime** in Rust, structured like a
small real-time operating system — plus a research line on interrupt-driven
*branching* with a learned decision gate, and the pipeline that trains that gate.

## The idea in 30 seconds

A generation should be a **task**, not a function call. When a higher-priority
event arrives — a sensor interrupt, a user pressing *stop*, a tool result, a
steering request — the runtime should:

1. **pause** the generation at a bounded point (a transformer layer boundary),
2. **handle** the interrupt immediately, and
3. **resume** with the attention state (the KV cache) fully intact, recomputing
   nothing.

That is exactly how an RTOS treats a hardware interrupt, with the KV cache
playing the role of the register file. On top of that primitives, the research
line asks: *when an interrupt is a genuine fork point, should we explore a
divergent branch or fold the context in?* — and trains a tiny model to make that
call.

## Repository layout

```
src/        the runtime (std-only core + candle/CUDA backends)
examples/   measure_latency — preemption-latency harness
tests/      preempt, KV fork-on-write, decision-gate, CUDA smoke tests
training/   the fork/inject classifier (distill → train → export)
docs/       design, scheduling, KV cache, measurements, decision gate, classifier
```

## The runtime

A resumable `Session` (the "task"), a `Control` token polled once per layer (the
"interrupt flag"), a priority/EDF `Scheduler` (the "kernel"), and a paged KV
cache with copy-on-write fork (the "register file").

- **Bounded preemption latency** — interrupts observed once per *layer*; the
  `lm_head` is chunked so even the largest matmul is interruptible.
- **Zero-loss resume** — pausing never recomputes past work.
- **Backend-agnostic core** — `std`-only core; `candle-core` (CPU/CUDA) behind a
  `Backend` trait.

```bash
cargo test                                    # core (std-only)
cargo test --features candle                  # + candle backend
cargo run --release --example measure_latency --features candle   # latency measurement
```

Features: `candle` (CPU backend), `cuda` (CUDA backend, `CandleBackend::cuda`),
`ort` (ONNX Runtime gate, `OrtGate`).

### The Gemma backend (main-model integration)

`GemmaBackend` (`src/gemma_backend.rs`) is the decoder that serves the real main
model through the preemptible layer loop. Its architecture is faithful to
Gemma 3 — causal decode with **grouped-query attention**, **QK-norm**, **RoPE**
with separate global (1M) / local (10k) bases and linear scaling, alternating
**sliding-window / full** attention layers (one global layer in six), a **GeGLU**
MLP, the **sandwich (pre + post) norm** structure, and tied embeddings scaled by
`sqrt(hidden)` on input.

- **Stage 1** (done) — random weights; proves layer-by-layer decode + preemption
  correctness.
- **Stage 2a** (done) — `GemmaBackend::from_safetensors` (feature `gemma-loader`)
  maps the real HF weight names onto the decoder, transposing projections and
  tying embeddings; validated against an independent f32 reference (exact logit
  match) and a bf16 round-trip.
- **Stage 2b** (done) — the real 27B loads and its logits **match HF
  transformers** (same argmax, overlapping top-5). The compute dtype is **bf16**
  (Gemma's native dtype): f16 overflows on the 21504-wide MLP intermediates.

```bash
cargo test --features candle --test gemma_backend   # decode + preemption + sliding-window
cargo test --features gemma-loader --test gemma_loader   # weight loading + numeric parity
# on a host with the weights + rustc (the DGX Spark):
cargo run --release --features gemma-loader --example gemma_parity -- \
    <model_dir> <ref.json> bf16
```

`GemmaConfig::gemma3_27b()` is the exact text-config reference (hidden 5376, 62
layers, 32 Q / 16 KV heads, `head_dim` 128, `intermediate` 21504, sliding window
1024, `query_pre_attn_scalar` 168). The Gemma 3 27B checkpoint is at
`~/preempt/models/gemma-3-27b-it` on the Spark.

## The decision gate (research)

On a *deliberation* interrupt (distinct from reaction interrupts like safety
stop, which must never pay gate latency), a `Gate` decides **fold vs branch**:

- `Action::Inject` — fold the context into the current path (no fork).
- `Action::Branch` — fork a divergent path from the pre-interrupt state.

The scheduler uses **snapshot-now, decide-later**: it takes a cheap copy-on-write
fork at the exact pre-interrupt state, continues the original on the safe
*inject* path, and spawns the branch only if the gate says so. See
[`docs/decision-gate.md`](docs/decision-gate.md).

## The classifier (trained gate)

A small transformer encoder (~4–40M params) that implements `Gate`, trained by
distilling a strong teacher LLM. See [`training/README.md`](training/README.md)
and [`docs/classifier-training.md`](docs/classifier-training.md).

```bash
# on a GPU host (the DGX Spark):
python training/distill.py --teacher google/gemma-3-27b-it --n 1000 --output data.jsonl
python training/train.py --data data.jsonl --sweep --out runs   # pick the latency/accuracy knee
```

Trained on the DGX Spark (Gemma 3 27B teacher, 1000 examples): the `small` preset
(22M params) hits **0.79 AUROC at 1.66 ms** — a real fork/inject classifier, ~20×
faster than laya.

## Replication

The distilled training data and the exact commands are captured in
[`training/RUNBOOK.md`](training/RUNBOOK.md). The saved dataset lives at
`training/data/fork_inject_examples_gemma.jsonl`.

## Documentation

1. [`DESIGN.md`](DESIGN.md) — the runtime architecture and core arguments.
2. [`docs/scheduling.md`](docs/scheduling.md) — priorities, deadlines, priority inheritance.
3. [`docs/kv-cache.md`](docs/kv-cache.md) — paged KV cache and fork-on-write branching.
4. [`docs/measurements.md`](docs/measurements.md) — measured preemption latency (CPU + tiled `lm_head`).
5. [`docs/decision-gate.md`](docs/decision-gate.md) — the fork/inject gate and its plumbing.
6. [`docs/classifier-training.md`](docs/classifier-training.md) — the classifier pipeline.

## Status

Runtime (resumable decode, scheduler, paged KV + COW fork, tiled `lm_head`,
candle CPU/CUDA backends, measured latency) — complete. Decision-gate plumbing —
complete on `research/decision-gate`. Classifier — trained on the DGX Spark
(`small` preset: 0.79 AUROC @ 1.66 ms); served behind the `Gate` trait via the
`OrtGate` (feature `ort`) — load `fork.onnx` + `tokenizer.json`, supply the main
model's detokenizer via `OrtGate::with_renderer`.

Main-model integration: **complete** — the Gemma-3-faithful decoder (RoPE + GQA
+ QK-norm + sliding-window + sandwich norms + GeGLU) loads the real Gemma 3 27B
in bf16 and matches HF transformers' logits (same argmax). The full pipeline is
wired end-to-end: `Scheduler` + `Deliberate` interrupt + the trained `OrtGate`
(classifier) + the real backend + the main tokenizer as the gate's detokenizer,
verified on the DGX Spark (generation + Branch decision + fork). The CUDA
backend runs on the GB10: **~4.1 ms/layer** and **~1.6 ms median preemption
latency** (see `docs/measurements.md`).

## License

MIT OR Apache-2.0.
