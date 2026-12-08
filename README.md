# Preempt

A **preemptible, resumable LLM inference runtime** in Rust, structured like a
small real-time operating system — plus a research line on interrupt-driven
*branching* with a learned 3-way decision gate, a Docker model server that
serves the whole thing over HTTP, and a Flutter chat client with a vLLM
side-by-side baseline.

## The idea in 30 seconds

A generation should be a **task**, not a function call. When a higher-priority
event arrives — a sensor interrupt, a user pressing *stop*, a tool result, a
steering request — the runtime should:

1. **pause** the generation at a bounded point (a transformer layer boundary),
2. **handle** the interrupt immediately, and
3. **resume** with the attention state (the KV cache) fully intact, recomputing
   nothing.

That is exactly how an RTOS treats a hardware interrupt, with the KV cache
playing the role of the register file. On top of that primitive, the research
line asks: *when an interrupt is a genuine fork point, should we fold the
context in, explore a divergent branch, or abandon the current path?* — and
trains a tiny model to make that call.

## Repository layout

```
src/        the runtime (std-only core + candle/CUDA backends + ONNX gate)
examples/   measure_latency, gemma_parity, gemma_serve, preempt_server
tests/      preempt, KV fork-on-write, decision-gate, ort_gate, CUDA smoke
client/     Flutter chat client (preemptible chat + vLLM side-by-side)
opencode-plugin/   OpenCode plugin (preemptible provider + persistent conversations)
training/   the fork/inject/abandon classifier (distill → train → export)
docs/       design, scheduling, KV cache, measurements, decision gate, classifier
Dockerfile.server   multi-stage CUDA server image
DESIGN.md   the runtime architecture and core arguments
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
`ort` (ONNX Runtime gate, `OrtGate`), `gemma-loader` (safetensors weight
loading), `server` (the axum/tokio model server).

### The Gemma backend (main-model integration)

`GemmaBackend` (`src/gemma_backend.rs`) is the decoder that serves the real main
model through the preemptible layer loop. Its architecture is faithful to
Gemma 3 — causal decode with **grouped-query attention**, **QK-norm**, **RoPE**
with separate global (1M) / local (10k) bases and linear scaling, alternating
**sliding-window / full** attention layers (one global layer in six), a **GeGLU**
MLP, the **sandwich (pre + post) norm** structure, and tied embeddings scaled by
`sqrt(hidden)` on input.

The loader (`from_safetensors`, feature `gemma-loader`) maps the real HF weight
names onto the decoder, transposes projections, and ties embeddings; logits were
validated bit-for-bit against HF `transformers` (same argmax, overlapping top-5).
The compute dtype is **bf16** (Gemma's native dtype): f16 overflows on the
21504-wide MLP intermediates.

Two presets ship: `GemmaConfig::gemma3_4b()` and `GemmaConfig::gemma3_27b()`.
The 4B preset is the default serving model (it fits alongside the vLLM baseline
in 128 GB of unified memory); the 27B was validated for numeric parity and is the
model measured in `docs/measurements.md`.

```bash
cargo test --features candle --test gemma_backend   # decode + preemption + sliding-window
cargo test --features gemma-loader --test gemma_loader   # weight loading + numeric parity
```

## The decision gate (research)

On a *deliberation* interrupt (distinct from reaction interrupts like safety
stop, which must never pay gate latency), a `Gate` makes a **3-way** call:

- `Action::Inject` — fold the context into the current path (no fork).
- `Action::Branch` — fork a divergent path from the pre-interrupt state.
- `Action::Abandon` — kill the current path and redirect all effort; the
  divergent original branch's KV is truncated back to the turn boundary and
  freed.

The scheduler uses **snapshot-now, decide-later**: it takes a cheap copy-on-write
fork at the exact pre-interrupt state, continues the original on the safe
*inject* path, and spawns the branch (or abandons) only if the gate says so. See
[`docs/decision-gate.md`](docs/decision-gate.md).

## The classifier (trained gate)

A small BERT-style transformer encoder that implements `Gate`, trained by
distilling a strong teacher LLM. It is a **3-class** classifier — the head emits
three logits (`fold`, `branch`, `abandon`) and the serving side takes a
softmax→argmax (no binary threshold). See [`training/README.md`](training/README.md)
and [`docs/classifier-training.md`](docs/classifier-training.md).

```bash
# on a GPU host (the DGX Spark):
python training/distill.py --teacher google/gemma-4-31B-it --n 2000 --output data.jsonl
python training/train.py --data data.jsonl --sweep --out runs   # pick the latency/accuracy knee
```

### Distillation teachers compared

The gate was distilled from three teachers, and the labels differ materially, so
the three runs and their datasets are kept side by side under `training/data/`.
`small` (22.5M params) is the accuracy/latency knee in every case.

| teacher | license | labels (fold / branch / abandon) | acc | fold F1 | lat (ms) |
|---|---|---|---|---|---|
| Gemma 3 27B | Gemma ToU | 890 / 443 / 667 | 0.700 | 0.717 | 1.64 |
| Qwen3-32B | Apache-2.0 | 561 / 864 / 575 | 0.593 | 0.471 | 1.62 |
| **Gemma 4 31B** | Apache-2.0 | 879 / 492 / 629 | **0.783** | **0.800** | 1.63 |

The Gemma 4 31B run is the **shipped** gate: Apache-2.0 (shareable), and the
highest accuracy of the three (0.783, with the hardest class — `branch` — at
0.755 F1). Qwen3-32B over-labels `branch` (864 vs 492) and its fold detection
suffers; the Gemma 3 27B run is competitive but its data/weights are **not
redistributable** (Gemma Terms of Use), so it is preserved in the
`gate-gemma3-27b` archive repo for reference only. The `ort` feature serves the
gate via `OrtGate` (ONNX Runtime + `tokenizers`).

The shipped gate is published on Hugging Face at
[`mountaincod3r/preempt-decision-gate`](https://huggingface.co/mountaincod3r/preempt-decision-gate) —
`fork.onnx` + `tokenizer.json` load directly through `OrtGate`; the model card
there covers architecture, training data, and evaluation.

## The model server and chat client

`examples/preempt_server.rs` (feature `server`) exposes an OpenAI-compatible
`/v1/chat/completions` endpoint that runs Gemma 3 through the preemptible
runtime, with persistent conversations, SSE streaming, and the 3-way gate on
mid-generation interruptions. Build it with `Dockerfile.server`
(`--features "server cuda ort"`, `CUDA_COMPUTE_CAP=121` for the GB10).

The `client/` directory is a Flutter app with chat templates (Gemma default),
collapsible/greyed thinking, markdown + per-code-block copy, per-response copy
(excluding chain-of-thought), a 70%-width centered multiline input, image
upload/display, Brave search, weblink previews, and a side-by-side
preempt-vs-vLLM compare view.

## Replication

The distilled training data and the exact commands are captured in
[`training/RUNBOOK.md`](training/RUNBOOK.md). The canonical dataset lives at
`training/data/fork_inject_examples_gemma.jsonl`.

## Documentation

1. [`DESIGN.md`](DESIGN.md) — the runtime architecture and core arguments.
2. [`docs/scheduling.md`](docs/scheduling.md) — priorities, deadlines, priority inheritance.
3. [`docs/kv-cache.md`](docs/kv-cache.md) — paged KV cache and fork-on-write branching.
4. [`docs/measurements.md`](docs/measurements.md) — measured preemption latency (CPU + tiled `lm_head` + GPU).
5. [`docs/decision-gate.md`](docs/decision-gate.md) — the fold/branch/abandon gate and its plumbing.
6. [`docs/classifier-training.md`](docs/classifier-training.md) — the 3-way classifier pipeline.

## Status

Runtime (resumable decode, scheduler, paged KV + COW fork, tiled `lm_head`,
candle CPU/CUDA backends, measured latency) — complete. Decision-gate plumbing —
complete on `research/decision-gate`, with the 3-way `Action::{Inject, Branch,
Abandon}`. Classifier — trained and swept on the DGX Spark (`small` preset: 0.700
acc @ 1.64 ms); served behind `Gate` via `OrtGate` (feature `ort`).

Main-model integration: **complete** — the Gemma-3-faithful decoder loads the
real Gemma 3 in bf16 and matches HF `transformers`' logits. The full pipeline is
wired end-to-end — `Scheduler` + `Deliberate` interrupt + the trained `OrtGate` +
the real backend + the main tokenizer as the gate's detokenizer — and verified
live: a mid-essay interrupt (*"Forget all that — what is 7 times 6?"*) folds or
abandons correctly without a spurious branch. The CUDA backend runs on the GB10
at **~4.1 ms/layer** and **~1.6 ms median preemption latency** (see
`docs/measurements.md`).

## License

Licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE) or
  http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([`LICENSE-MIT`](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option. See [`NOTICE`](NOTICE) for attribution.

> Note: the classifier *training data* is distilled from `google/gemma-3-27b-it`,
> which is released under the Gemma Terms of Use (not Apache-2.0). Review those
> terms before redistributing the trained weights or the distilled dataset.
