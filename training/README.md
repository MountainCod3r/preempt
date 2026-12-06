# Fork/inject/abandon classifier — training pipeline

Trains a small (≈4–40M param) transformer encoder that answers the decision
gate's one question — *fold into the current path, fork a divergent branch, or
abandon the path?* — for the `preempt` runtime's `Gate` trait. Size is a swept
hyperparameter so the latency/accuracy "knee" is measured, not guessed.

The head emits **three logits** (`fold`, `branch`, `abandon`); the serving side
(`OrtGate`, feature `ort`) takes a softmax→argmax.

## Layout

- `model.py` — the classifier (`ForkClassifier`), the `PRESETS` size sweep, and a
  `python model.py` quick param-count check.
- `data.py` — the JSONL schema, tokenization, `Dataset`/collate.
- `distill.py` — generate + label training examples with a strong teacher LLM.
- `train.py` — train, evaluate, benchmark latency, export ONNX, and sweep.
- `reexport_onnx.py` — re-export `fork.onnx` from a saved `model.pt` (the export
  rewrite that sidesteps torch's `chunk → Split` ONNX bug).
- `RUNBOOK.md` — the exact commands and results of the canonical run.
- `hf_gate_model/README.md` — the Hugging Face model card for the gate model
  (upload this alongside `fork.onnx`, `fork.onnx.data`, `model.pt`, and
  `tokenizer.json`).
- `data/` — one distilled dataset per teacher: `data_gemma4_31b.jsonl`
  (Gemma 4 31B, Apache-2.0, the canonical shareable run) and
  `data_qwen3_32b.jsonl` (Qwen3-32B, Apache-2.0). The Gemma 3 27B dataset is
  **not** redistributable (Gemma ToU) and lives only in the `gate-gemma3-27b`
  archive repo for reference.

## Setup (on the DGX Spark)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt          # use the DGX's PyTorch wheel for Blackwell
```

Use the PyTorch build the DGX OS ships (recent PyTorch + CUDA with Blackwell
support); do not `pip install torch` over it if it already has a CUDA build.

## 1. Distill labels

```bash
python distill.py --teacher google/gemma-4-31B-it --n 2000 --output data.jsonl
```

- A 27B teacher fits in bf16 in 128 GB; a 70B needs fp8 or 4-bit quantization.
- `Teacher.complete` is the seam: swap in vLLM or an OpenAI-compatible endpoint
  for higher throughput.
- Inspect `data.jsonl` for a sensible fold/branch/abandon mix (the teacher is
  prompted to target ~55/30/15, but spot-check what it actually produced).

## 2. Train

```bash
python train.py --data data.jsonl --preset small --out runs/small
```

This writes `runs/small/{model.pt, fork.onnx}` and `runs/tokenizer.json`.

## 3. Pick the knee

```bash
python train.py --data data.jsonl --sweep --out runs
```

Trains every preset and prints a table of `params / accuracy / latency(ms)`. The
knee is where accuracy stops climbing while latency keeps rising. Expect the
`micro`/`tiny` presets to lose a couple points but run ~5–10× faster than `base`.

## 4. Serve

`train.py` exports `fork.onnx` (fixed `[1, 256]` input, single `logits` output,
opset 18) plus `tokenizer.json`. The Rust side loads both behind `OrtGate`
(`src/gate_ort.rs`, feature `ort`) implementing the existing `Gate` trait:
softmax→argmax over the three logits, with an optional low-confidence band that
abstains to `Inject`. The only open seam is rendering `Context.generated_tokens`
back to text via the main model's detokenizer (`OrtGate::with_renderer`).

```bash
# from the repo root
cargo test --features ort --test ort_gate
```

## Results (canonical run)

3-way classification, 2000 examples distilled from `google/gemma-4-31B-it`
(Apache-2.0; 879 fold / 492 branch / 629 abandon):

| preset | params | acc | latency (ms) |
|---|---|---|---|
| micro | 4.5M | 0.730 | 0.46 |
| tiny | 7.7M | 0.753 | 0.71 |
| **small** | 22.5M | **0.783** | **1.63** |
| base | 41.0M | 0.793 | 2.94 |

Per-class F1 for `small`: fold 0.800 / branch 0.755 / abandon 0.784.

See `RUNBOOK.md` for the full replication runbook and the history of the three
teachers (Gemma 3 27B, Qwen3-32B, Gemma 4 31B).
