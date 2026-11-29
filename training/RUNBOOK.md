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
| micro | 4.53M | *pending* | *pending* | *pending* | *pending* |
| tiny | 7.69M | *pending* | *pending* | *pending* | *pending* |
| small | 22.46M | *pending* | *pending* | *pending* | *pending* |
| base | 40.96M | *pending* | *pending* | *pending* | *pending* |

*The knee — where accuracy plateaus while latency keeps rising — is the
recommended serving size.*

## Reproducibility caveat

Distillation samples from the teacher (`temperature 0.7`), so re-running
`distill.py` produces a *different* dataset. The saved `data.jsonl` is the
canonical, reproducible dataset: training is deterministic given it (fixed
`--seed 0`).
