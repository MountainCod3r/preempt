# Replication runbook — fold/branch/abandon classifier

How to reproduce the 3-way classifier training, end to end.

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
    --n 2000 --gen-batch 10 --chunk 15 \
    --output data_3way.jsonl \
    < /dev/null > distill_3way.log 2>&1 &
```

- `--n 2000` — synthetic agent-mid-task + interruption examples.
- `--gen-batch 10` / `--chunk 15` — small batches; `extract_json_list` salvages
  truncated arrays and retries, so teacher truncation doesn't crash the run.
- `< /dev/null` — detach stdin so the SSH launcher closes (without it the
  `nohup` process inherits the SSH stdin and the launcher hangs).

This produced **2000 examples, 890 fold / 443 branch / 667 abandon**. The teacher
over-produced abandon relative to the ~55/30/15 prompt target; the
`WeightedRandomSampler` in `train.py` balances the batches regardless.

> Note: the generation phase logs `generated N/2000` every 10 examples, but the
> labeling phase is *silent* until it prints `wrote 2000 examples ...` at the
> very end. It is ~9 h at the teacher's decode rate.

## 2. Train + sweep

```bash
cd ~/preempt/training
../.venv/bin/python train.py --data data_3way.jsonl --sweep --out runs_gemma3way
```

Default hyperparameters (from `train.py`): `--max-len 256 --epochs 10
--batch-size 64 --lr 3e-4 --val-frac 0.15 --seed 0`. Training uses a
`WeightedRandomSampler` for balanced batches and evaluates accuracy + per-class
precision/recall/F1 (3 classes). Each preset writes
`runs_gemma3way/<preset>/{model.pt, fork.onnx}` and `runs_gemma3way/tokenizer.json`.

## 3. Saved artifacts

- `data_3way.jsonl` — the distilled examples (the canonical dataset; commit this).
  A copy is kept at `training/data/fork_inject_examples_gemma.jsonl` in the repo.
- `runs_gemma3way/<preset>/fork.onnx` (+ `fork.onnx.data` for the external
  weights) + `runs_gemma3way/tokenizer.json` — model + tokenizer for the Rust
  `OrtGate`.

## Results

| preset | params | acc | latency (ms) |
|---|---|---|---|
| micro | 4.5M | 0.643 | 0.46 |
| tiny | 7.7M | 0.667 | 0.71 |
| **small** | 22.5M | **0.700** | **1.64** |
| base | 41.0M | 0.697 | 2.94 |

Latency is batch-1 on the GB10 GPU; even `base` is ~10× faster than a large
decision model. Per-class F1 for `small`: fold 0.717 / branch 0.544 / abandon
0.777.

**The knee is `small`**: 0.700 acc at 1.64 ms. `base` adds nothing (0.697) for
~1.8× the latency. If latency is the hard constraint, `tiny` (0.667 acc /
0.71 ms) is a strong fallback.

## Reproducibility caveat

Distillation samples from the teacher (`temperature 0.7`), so re-running
`distill.py` produces a *different* dataset. The saved `data_3way.jsonl` is the
canonical, reproducible dataset: training is deterministic given it (fixed
`--seed 0`).

## Appendix: teacher and ONNX notes

- **Teacher** — `google/gemma-3-27b-it`, a plain-transformer model that decodes
  well on the GB10 without Triton.
- **ONNX export** — `train.py`'s `MultiHeadAttention` uses explicit slicing
  rather than `.chunk(3)`, because torch's exporter traces `chunk` to a `Split`
  node with a `num_outputs` attribute ONNX Runtime rejects. If a model was
  exported before this fix, re-export with `reexport_onnx.py` (weights unchanged,
  graph rewritten).
