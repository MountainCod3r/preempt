# AGENTS.md — Preempt

Guidance for AI coding agents (and humans) working in this repository.

## What this is

Two related things, in one repo:

1. **Preempt** — a *preemptible, resumable LLM inference runtime* in Rust,
   structured like a small RTOS. A generation is a `Session` (task); the
   `Control` token is the interrupt flag polled once per *layer*; a
   priority/EDF `Scheduler` is the kernel; a paged KV cache with copy-on-write
   fork is the register file. On top sits a **3-way decision gate**
   (`fold` / `branch` / `abandon`) — a small trained classifier that decides,
   at a *deliberation* interrupt, whether to fold the new message into the
   current path, fork a divergent branch, or abandon the current path.

2. **Agent handoff** — a research line on cross-model *hidden-state transfer*,
   motivated by the Platonic Representation Hypothesis (Huh et al. 2024). A big
   model processes a prompt, pauses, its mid-layer residual is read, scaled/
   rotated by a precomputed map, and injected into a smaller (or unrelated)
   model, which continues.

## Repository map

```
src/               the runtime (std-only core + candle/CUDA backends + ONNX gate)
examples/          preempt_server, measure_latency, gemma_parity, gemma_serve, gemma_latency
tests/             preempt, KV fork-on-write, decision-gate, ort_gate, CUDA smoke
client/            Flutter chat client (preemptible chat + vLLM side-by-side)
opencode-plugin/   OpenCode plugin (preemptible provider + persistent conversations)
training/          the fold/branch/abandon classifier (distill -> train -> export)
handoff/           the Platonic-representation handoff (v1/v2/v3 + cross-family)
docs/              design, scheduling, kv-cache, measurements, decision-gate, classifier-training
Dockerfile.server  multi-stage CUDA server image
DESIGN.md          the runtime architecture and core arguments
```

The runtime is documented in `DESIGN.md` and `docs/`. The handoff is documented
in `handoff/README.md`. The classifier pipeline is in `training/README.md` +
`training/RUNBOOK.md`.

## Build & test (Rust)

```bash
cargo test                                          # core (std-only) — 10 suites
cargo check --features "server ort" --example preempt_server   # server compile check
cargo run --release --example measure_latency --features candle  # latency harness
```

Cargo features: `candle` (CPU backend), `cuda` (CUDA backend), `ort` (ONNX
Runtime gate), `gemma-loader` (safetensors weight loading), `server` (the
axum/tokio model server).

- The **core** (`src/`) is `std`-only and backend-agnostic; real compute plugs
  in behind the `Backend` trait.
- `GemmaBackend` (`src/gemma_backend.rs`) is the decoder that serves the real
  Gemma 3 model. It is faithful to Gemma 3 (GQA, QK-norm, dual-base RoPE with
  linear scaling on *global* layers only, sliding window, sandwich norms,
  GeGLU, tied embeddings scaled by `sqrt(hidden)`). bf16 compute (f16 overflows
  the 21504-wide MLP).
- The gate is `OrtGate` (`src/gate_ort.rs`), a 3-logit classifier served via
  ONNX Runtime + `tokenizers`.

## The model server

`examples/preempt_server.rs` (feature `server`) is an OpenAI-compatible server
running Gemma 3 through the preemptible runtime:

- `POST /v1/chat/completions` — persistent conversations keyed by `conversation`
  (or the `x-conversation-id` header). A new message mid-generation interrupts
  and runs the 3-way gate.
- `POST /v1/completions` — stateless single-shot.
- `POST /v1/conversations/:id/control` — `pause` / `resume` / `abort` a
  conversation (no in-flight stream needed).
- `x-preempt-format: openai` (or `format: "openai"` in the body) emits standard
  OpenAI-compatible SSE chunks; the default is a branch-tagged research protocol
  used by the Flutter client.

Build + run (on the DGX Spark, see Environment):

```bash
docker build -f Dockerfile.server -t preempt-server .   # needs CUDA_COMPUTE_CAP=121
docker run -d --gpus all -p 8200:8080 \
  -v ~/preempt/models/gemma-3-27b-it:/models/gemma-3-27b-it:ro \
  -v ~/preempt/training/runs_gemma4_31b/small:/models/gate:ro \
  -v ~/preempt/training/runs_gemma4_31b/tokenizer.json:/models/gate_tokenizer.json:ro \
  --name preempt-server preempt-server \
  --model /models/gemma-3-27b-it --tokenizer /models/gemma-3-27b-it/tokenizer.json \
  --size 27b --gate-model /models/gate/fork.onnx --gate-tokenizer /models/gate_tokenizer.json \
  --device cuda --host 0.0.0.0 --port 8080
```

## OpenCode plugin

`opencode-plugin/` registers `preempt` as an OpenAI-compatible provider and maps
each OpenCode session to a persistent Preempt conversation. It injects two
headers via an `http.request` hook:

- `x-conversation-id` — the OpenCode session id (persistent KV-cache conversation)
- `x-preempt-format: openai` — ask the server for OpenAI-compatible SSE

It is registered globally (`~/.config/opencode/opencode.json`) pointing at the
local directory, with `options.baseURL` set to the server. Type-check with
`npx tsc --noEmit` (uses `@opencode/plugin`). See `opencode-plugin/README.md`.

## The decision gate (classifier)

`training/` distills a 3-way classifier from a teacher LLM, then trains a small
BERT-style encoder (3-logit head) and exports ONNX. The shipped gate is the
`small` preset (22.5M params) distilled from `google/gemma-4-31B-it`
(Apache-2.0): **0.783 acc** (fold 0.800 / branch 0.755 / abandon 0.784 F1).

```bash
python training/distill.py --teacher google/gemma-4-31B-it --n 2000 --output data.jsonl
python training/train.py --data data.jsonl --sweep --out runs
```

Full history of the three teachers (Gemma 3 27B / Qwen3-32B / Gemma 4 31B) is in
`training/RUNBOOK.md`. The Gemma 4 run is the canonical, shareable one.

## Agent handoff (Platonic representation)

`handoff/` implements cross-model hidden-state transfer:

- `maps.py` — the math (pure NumPy): `fit_linear` (least-squares affine with a
  scale-adaptive ridge), `fit_procrustes` (Kabsch–Umeyama), `fit_clusters_emeans`
  (mini-batch k-means with EMA), `fidelity`, `next_token_agreement`.
- `handoff.py` — the torch/transformers pipeline + CLI.
- `test_maps.py` — unit tests for the map math (no torch; runs anywhere).

```bash
python test_maps.py                                   # validate the math
python handoff.py --big <big> --small <small> --prompts prompts.txt --device cuda        # v1: final-layer
python handoff.py --big <big> --small <small> --prompts prompts.txt \
    --layer-big 31 --layer-small 17 --device cuda                                         # v2: mid-layer stitch
python handoff.py --big <big> --small <small> --prompts prompts.txt \
    --layer-big 31 --layer-small 17 --clusters 8 --device cuda                            # v3: e-means piecewise
```

Key findings (documented in `handoff/README.md`):

- Mid-layer residuals are **~99% linearly equivalent** (fidelity ~0.009) across
  same-family models, and **~97%** across *unrelated* families (Qwen3-32B →
  Gemma 3 4B). The shared "platonic" representation is universal, and lives
  **mid-network** — the input/output projections are model-specific.
- The map is **under-determined** (fewer token-states than the 5376→2560 map has
  features). **Ridge regularization is essential** — `ridge=0` gives fidelity
  ~64 (catastrophic), `ridge ≥ 1e-2` gives ~0.009. `fit_linear` defaults to a
  scale-adaptive ridge for the under-determined case.
- For cross-family pairs the tokenizers differ, so use **last-token** states
  (v1-style); full-sequence states don't align across different tokenizations.

## Environment

- **DGX Spark** (`ssh mountaincod3r@10.0.0.145`) — the GPU box: GB10
  Grace-Blackwell, 128 GB unified memory, aarch64, CUDA 13 / sm_121. This is
  where the model server, training, and handoff runs happen.
- **Local machine** (`omarchy-laptop`) — no GPU. The OpenCode plugin and Flutter
  client run here, pointing at the Spark.
- **Models on the Spark**: `~/preempt/models/gemma-3-27b-it`,
  `~/preempt/models/gemma-3-4b-it` (local), plus HF-cached `google/gemma-4-31B-it`,
  `Qwen/Qwen3-32B`, `Qwen/Qwen2.5-14B-Instruct`.
- **Python env**: `~/preempt/.venv` (torch 2.15+cu132, transformers 5.24.1, numpy).

Gotchas:

- `~/.cache/huggingface` is **root-owned** (left by the vLLM container) — set
  `export HF_HOME="$HOME/.hf"` before any `transformers`/`huggingface` call.
- **Memory**: the 27B server holds ~54 GB. Stop it (`docker rm -f preempt-server`)
  before loading models for training/handoff, or you will OOM (a 31B model +
  the server together exceeds 128 GB). Restart it after.
- The HF token lives in `~/.bashrc` (`export HF_TOKEN=...`); source it for gated
  models (Gemma 3).

## Conventions & invariants

- Don't break the `std`-only core: `src/`'s scheduler/session/kv must not depend
  on a backend. New backends go behind `Backend`.
- Server stream termination: SSE streams must *close* after the final chunk
  (drop the mpsc sender), not just emit a `done`/`finish_reason` — OpenCode's
  provider hangs otherwise. See the spawned-task pattern in `preempt_server.rs`.
- Gemma 3 is **multimodal** in `transformers` — decoder layers are
  `model.model.language_model.layers`, not `model.model.layers`, and its config
  nests text params under `config.text_config`.
- Keep `handoff/maps.py` pure NumPy (no torch) so the math stays testable without
  a GPU.
