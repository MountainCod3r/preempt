# Replication runbook — fold/branch/abandon classifier

How to reproduce the 3-way classifier training, end to end. The **canonical
(shareable) run** uses `google/gemma-4-31B-it` (Apache-2.0) as the teacher; two
earlier runs (Gemma 3 27B — non-shareable; Qwen3-32B — shareable but worse) are
documented in the history section.

## Environment (as of this run)

- **Host**: NVIDIA DGX Spark (GB10 Grace-Blackwell), 128 GB unified memory,
  aarch64, Ubuntu, Python 3.12.3.
- **Python env**: `~/preempt/.venv` — `torch 2.15.0+cu132`, `tokenizers 0.23.3`,
  `transformers 5.24.1`, `onnx 1.23.2`, `numpy 2.5.5`.
- **Teacher**: `google/gemma-4-31B-it` (bf16, on the GPU).

## 0. One-time setup

```bash
python3 -m venv .venv && .venv/bin/pip install -U pip
.venv/bin/pip install torch tokenizers transformers onnx onnxscript numpy
```

Three gotchas on the DGX Spark (root-owned caches left by the vLLM container):

1. `~/.cache/huggingface` is **root-owned** → `export HF_HOME="$HOME/.hf"`.
2. `~/.triton/cache` is **root-owned** → `export TRITON_CACHE_DIR="$HOME/.triton_cache"`.
3. The HF token lives in `~/.bashrc` → `eval "$(grep -h '^export HF_TOKEN=' ~/.bashrc ~/.profile | head -1)"`.

## 1. Distill labels

```bash
cd ~/preempt/training
eval "$(grep -h '^export HF_TOKEN=' ~/.bashrc ~/.profile 2>/dev/null | head -1)"
export HF_HOME="$HOME/.hf" TRITON_CACHE_DIR="$HOME/.triton_cache"

setsid nohup ../.venv/bin/python -u distill.py \
    --teacher google/gemma-4-31B-it \
    --n 2000 --gen-batch 10 --chunk 15 \
    --output data_gemma4_31b.jsonl \
    < /dev/null > distill_gemma4_31b.log 2>&1 &
```

- `--n 2000` — synthetic agent-mid-task + interruption examples.
- `--gen-batch 10` / `--chunk 15` — small batches; `extract_json_list` salvages
  truncated arrays and retries.
- `< /dev/null` — detach stdin so the SSH launcher closes.

This produced **2000 examples, 879 fold / 492 branch / 629 abandon**. Note the
labeling phase is *silent* until the final `wrote 2000 examples ...` line.

> **Memory**: Gemma 4 31B is multimodal and OOMs during `.to("cuda")` if the
> demo `preempt-server` / `vllm-gemma4b` Docker containers are holding memory.
> `docker rm -f` those first (they hold ~40 GB), then re-run.

## 2. Train + sweep

```bash
cd ~/preempt/training
../.venv/bin/python train.py --data data_gemma4_31b.jsonl --sweep --out runs_gemma4_31b
```

Default hyperparameters: `--max-len 256 --epochs 10 --batch-size 64 --lr 3e-4
--val-frac 0.15 --seed 0`, `WeightedRandomSampler` for balanced batches, accuracy
+ per-class F1. Each preset writes `runs_gemma4_31b/<preset>/{model.pt, fork.onnx}`
and `runs_gemma4_31b/tokenizer.json`.

## 3. Saved artifacts

- `data_gemma4_31b.jsonl` — the canonical (Apache-2.0, shareable) dataset; a copy
  is at `training/data/data_gemma4_31b.jsonl`.
- `runs_gemma4_31b/<preset>/fork.onnx` (+ `fork.onnx.data`) + `tokenizer.json` —
  the model for the Rust `OrtGate`.

## Results

| preset | params | acc | latency (ms) |
|---|---|---|---|
| micro | 4.5M | 0.730 | 0.46 |
| tiny | 7.7M | 0.753 | 0.71 |
| **small** | 22.5M | **0.783** | **1.63** |
| base | 41.0M | 0.793 | 2.94 |

Per-class F1 for `small`: fold 0.800 / branch 0.755 / abandon 0.784. **The knee
is `small`** (0.783 @ 1.63 ms; `base` adds only +0.010 for 1.8× the latency).

## History — why this teacher

Three distillations were run for the 3-way gate:

| teacher | license | labels (fold/branch/abandon) | best acc |
|---|---|---|---|
| Gemma 3 27B | Gemma ToU | 890 / 443 / 667 | 0.700 |
| Qwen3-32B | Apache-2.0 | 561 / 864 / 575 | 0.593 |
| **Gemma 4 31B** | Apache-2.0 | 879 / 492 / 629 | **0.783** |

- **Gemma 3 27B** labels well but is non-redistributable (Gemma ToU); its data
  lives in the `gate-gemma3-27b` archive repo.
- **Qwen3-32B** (the first shareable attempt) over-labels `branch` (864) and its
  fold detection collapses (fold F1 0.471).
- **Gemma 4 31B** (Apache-2.0, same Google family as Gemma 3) labels like its
  sibling and is both shareable *and* the best: 0.783 acc, branch F1 0.755.

## Reproducibility caveat

Distillation samples from the teacher (`temperature 0.7`), so re-running
`distill.py` produces a *different* dataset. `data_gemma4_31b.jsonl` is the
canonical, reproducible dataset: training is deterministic given it (`--seed 0`).
