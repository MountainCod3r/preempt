# Replication runbook — fork/inject classifier

How to reproduce the fork/inject classifier training, end to end.

## Environment (as of this run)

- **Host**: NVIDIA DGX Spark (GB10 Grace-Blackwell), 128 GB unified memory,
  aarch64, Ubuntu, Python 3.12.3.
- **Python env**: `~/preempt/.venv` — `torch 2.15.0+cu132`, `tokenizers 0.23.3`,
  `transformers 5.24.1`, `onnx 1.23.2`, `numpy 2.5.5`.
- **Teacher**: `google/gemma-3-27b-it` (bf16, on the GPU).

## 0. One-time setup

```bash
# on the Spark, from the repo root
python3 -m venv .venv && .venv/bin/pip install -U pip
.venv/bin/pip install torch tokenizers transformers onnx onnxscript numpy
```

Three gotchas on the DGX Spark (all root-owned caches left by the vLLM container):

1. `~/.cache/huggingface` is **root-owned** → point at a fresh cache:
   `export HF_HOME="$HOME/.hf"`.
2. `~/.triton/cache` is **root-owned** (if Triton is ever exercised) →
   `export TRITON_CACHE_DIR="$HOME/.triton_cache"`.
3. The HF token lives in `~/.bashrc` as `export HF_TOKEN=...`; source it:
   `eval "$(grep -h '^export HF_TOKEN=' ~/.bashrc ~/.profile | head -1)"`.

## 1. Distill labels

```bash
cd ~/preempt/training
eval "$(grep -h '^export HF_TOKEN=' ~/.bashrc ~/.profile 2>/dev/null | head -1)"
export HF_HOME="$HOME/.hf" TRITON_CACHE_DIR="$HOME/.triton_cache"

setsid nohup ../.venv/bin/python -u distill.py \
    --teacher google/gemma-3-27b-it \
    --n 1000 --gen-batch 10 --chunk 15 \
    --output data_gemma.jsonl \
    < /dev/null > distill_gemma.log 2>&1 &
```

- `--n 1000` — synthetic agent-mid-task + interruption examples.
- `--gen-batch 10` / `--chunk 15` — small batches; `extract_json_list` salvages
  truncated arrays and retries, so teacher truncation doesn't crash the run.
- `< /dev/null` — detach stdin so the SSH launcher closes (without it the
  `nohup` process inherits the SSH stdin and the launcher hangs).

This produced **1000 examples, 445 branch / 555 fold** — a realistic ~55/45
distribution (fold is the majority, correct for a gate that *limits* branching).

## 2. Train + sweep

```bash
cd ~/preempt/training
../.venv/bin/python train.py --data data_gemma.jsonl --sweep --out runs_gemma
```

Default hyperparameters (from `train.py`): `--max-len 256 --epochs 10
--batch-size 64 --lr 3e-4 --val-frac 0.15 --seed 0`. Training uses a
`WeightedRandomSampler` for balanced batches and evaluates at AUROC + best-F1
threshold (the fair metrics given any residual label imbalance). Each preset
writes `runs_gemma/<preset>/{model.pt, fork.onnx}` and `runs_gemma/tokenizer.json`.

## 3. Saved artifacts

- `data_gemma.jsonl` — the distilled examples (the canonical dataset; commit this).
  A copy is kept at `training/data/fork_inject_examples_gemma.jsonl` in the repo.
- `runs_gemma/<preset>/fork.onnx` + `runs_gemma/tokenizer.json` — model + tokenizer
  for the Rust `OrtGate`.

## Results

| preset | params | AUROC | best-F1 acc | f1 | latency (ms) |
|---|---|---|---|---|---|
| micro | 4.53M | 0.747 | 0.693 | 0.671 | 0.45 |
| tiny | 7.69M | 0.750 | 0.687 | 0.693 | 0.71 |
| **small** | 22.46M | **0.790** | 0.713 | 0.707 | **1.66** |
| base | 40.96M | 0.804 | 0.773 | 0.717 | 2.91 |

Latency is batch-1 on the GB10 GPU; even `base` is ~10× faster than laya's ~33 ms.
AUROC is the threshold-independent metric (0.5 = chance, 1.0 = perfect).

**The knee is `small`**: 0.79 AUROC at 1.66 ms. `base` adds only 0.014 AUROC for
~2× the latency. If latency is the hard constraint, `tiny` (0.75 AUROC / 0.71 ms)
is a strong fallback.

### What changed vs. the first (failed) attempt

The first attempt used `Qwen/Qwen2.5-14B-Instruct` and produced an *unlearnable*
dataset (798 branch / 202 fold, backwards, AUROC ~0.5). The two fixes that made
the signal learnable:

1. **Teacher** — switched to a stronger, newer model (Gemma 3 27B).
2. **Fold-biased prompts** — `fold` is the explicit default, `branch` is rare, so
   the teacher produced a realistic distribution instead of over-labeling branch.

## Reproducibility caveat

Distillation samples from the teacher (`temperature 0.7`), so re-running
`distill.py` produces a *different* dataset. The saved `data_gemma.jsonl` is the
canonical, reproducible dataset: training is deterministic given it (fixed
`--seed 0`).

## Appendix: why not Qwen3.8-27B (the newer teacher we tried first)

`Qwen/Qwen3.8-27B` (2026) is stronger on paper but unusable for this *decode-heavy*
distillation on the DGX Spark: its hybrid architecture (48 Gated-DeltaNet
linear-attention layers) needs Triton, which rolls back to CPU on aarch64, and
FlashQLA (the SM121 linear-attention replacement) only covers the chunked *prefill*
path, not the recurrent *decode* path. Both `causal-conv1d` and
`flash-linear-attention` were built from source (six environment fixes) but the
decode bottleneck remained, so we pivoted to a plain-transformer teacher.
