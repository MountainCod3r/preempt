# Replication runbook — fork/inject classifier

How to reproduce the fork/inject classifier training, end to end.

## Environment (as of this run)

- **Host**: NVIDIA DGX Spark (GB10 Grace-Blackwell), 128 GB unified memory,
  aarch64, Ubuntu, Python 3.12.3.
- **Python env**: `~/preempt/.venv` — `torch 2.15.0+cu132`, `tokenizers 0.23.3`,
  `transformers 5.24.1`, `onnx 1.23.2`, `numpy 2.5.5`, `triton 3.9.0`.
- **Teacher**: `Qwen/Qwen2.5-14B-Instruct` (bf16, on the GPU).

## 0. One-time setup

```bash
# on the Spark, from the repo root
python3 -m venv .venv && .venv/bin/pip install -U pip
.venv/bin/pip install torch tokenizers transformers onnx numpy
```

Two gotchas on the DGX Spark:

1. `~/.cache/huggingface` is **root-owned** (the vLLM container downloaded its
   model as root), so user processes can't write there. Point at a fresh cache:
   `export HF_HOME="$HOME/.hf"`.
2. The HF token lives in `~/.bashrc` as `export HF_TOKEN=...`; source it in the
   same shell:
   `eval "$(grep -h '^export HF_TOKEN=' ~/.bashrc ~/.profile | head -1)"`.

## 1. Distill labels

```bash
cd ~/preempt/training
eval "$(grep -h '^export HF_TOKEN=' ~/.bashrc ~/.profile 2>/dev/null | head -1)"
export HF_HOME="$HOME/.hf"

nohup ../.venv/bin/python -u distill.py \
    --teacher Qwen/Qwen2.5-14B-Instruct \
    --n 1000 --gen-batch 10 --chunk 15 \
    --output data.jsonl \
    < /dev/null > distill.log 2>&1 &
```

- `--n 1000` — number of examples (synthetic agent-mid-task + interruption).
- `--gen-batch 10` / `--chunk 15` — scenarios per generation call, examples per
  labeling call (small batches + `extract_json_list` salvages truncated arrays
  and retries, so the teacher's token-limit truncation doesn't crash the run).
- `< /dev/null` — detach stdin so the SSH session closes (without it the
  `nohup` process inherits the SSH stdin and the launcher hangs).

## 2. Train + sweep

```bash
cd ~/preempt/training
../.venv/bin/python train.py --data data.jsonl --sweep --out runs
```

Default hyperparameters (from `train.py`): `--max-len 256 --epochs 5
--batch-size 64 --lr 3e-4 --val-frac 0.15 --seed 0`. Each preset writes
`runs/<preset>/{model.pt, fork.onnx}` and `runs/tokenizer.json`; the sweep prints
the `params / acc / precision / recall / latency` table for picking the knee.

## 3. Saved artifacts

- `data.jsonl` — the distilled examples (the canonical dataset; commit this).
  A copy is kept at `training/data/fork_inject_examples.jsonl` in the repo.
- `runs/<preset>/fork.onnx` + `runs/tokenizer.json` — the model + tokenizer for
  the Rust `OrtGate`.

## Results

| preset | params | val acc | precision | recall | latency (ms) |
|---|---|---|---|---|---|
| micro | 4.53M | 0.433 | 0.804 | 0.327 | 0.45 |
| tiny | 7.69M | 0.713 | 0.765 | 0.894 | 0.71 |
| small | 22.46M | 0.487 | 0.800 | 0.425 | 1.65 |
| base | 40.96M | 0.753 | 0.753 | 1.000 | 2.93 |

Latency is batch-1 on the GB10 GPU. Even `base` (2.93 ms) is ~10× faster than
laya's ~33 ms; `tiny` (0.71 ms) is ~46× faster.

### Findings (first pass — needs a tuning iteration)

1. **Label skew.** The teacher labeled 798/1000 *branch* vs 202 *fold* — backwards
   for a gate whose job is to *limit* branching. Class weighting was added to the
   loss, but the skew still dominates.
2. **Non-monotonic accuracy.** `small` (0.487) underperforms `tiny` (0.713) — the
   larger models aren't converging in 5 epochs on 850 examples.
3. **`base` collapses to "always branch"** (recall 1.000). It found the trivial
   80%-accuracy solution and the weighting wasn't enough to stop it.

Next steps: rebalance the labels (or prompt the teacher for a real fold/branch
mix), train longer with a proper LR schedule, and pick the decision threshold on
the val set (the weighted loss shifts it away from 0.5).

*The knee — where accuracy plateaus while latency keeps rising — is the
recommended serving size. On this data the knee is not yet meaningful (accuracy
is non-monotonic); re-tune before choosing a serving size.*

## Reproducibility caveat

Distillation samples from the teacher (`temperature 0.7`), so re-running
`distill.py` produces a *different* dataset. The saved `data.jsonl` is the
canonical, reproducible dataset: training is deterministic given it (fixed
`--seed 0`).
