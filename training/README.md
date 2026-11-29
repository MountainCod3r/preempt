# Fork/inject classifier — training pipeline

Trains a small (≈4–40M param) transformer encoder that answers the decision
gate's one question — *fold into the current path, or fork a divergent branch?*
— for the `preempt` runtime's `Gate` trait. Size is a swept hyperparameter so the
latency/accuracy "knee" is measured, not guessed.

## Layout

- `model.py` — the classifier (`ForkClassifier`), the `PRESETS` size sweep, and a
  `python model.py` quick param-count check.
- `data.py` — the JSONL schema, tokenization, `Dataset`/collate.
- `distill.py` — generate + label training examples with a strong teacher LLM.
- `train.py` — train, evaluate, benchmark latency, export ONNX, and sweep.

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
python distill.py --teacher Qwen/Qwen2.5-32B-Instruct --n 2000 --output data.jsonl
```

- A 32B teacher fits in bf16 in 128 GB; a 70B needs fp8 or 4-bit quantization.
- `Teacher.complete` is the seam: swap in vLLM or an OpenAI-compatible endpoint
  for higher throughput.
- Inspect `data.jsonl` for a sensible fold/branch mix (the teacher is prompted to
  produce both, but spot-check that it did).

## 2. Train

```bash
python train.py --data data.jsonl --preset small --out runs/small
```

This writes `runs/small/{model.pt, fork.onnx}` and `runs/tokenizer.json`.

## 3. Pick the knee

```bash
python train.py --data data.jsonl --sweep --out runs
```

Trains every preset and prints a table of `params / accuracy / precision /
recall / latency(ms)`. The knee is where accuracy stops climbing while latency
keeps rising. Expect the `micro`/`tiny` presets to lose a couple points but run
~5–10× faster than `base`.

## 4. Serve (next step)

`train.py` exports `fork.onnx` (fixed `[1, max_len]` input, single `logits`
output) plus `tokenizer.json`. The Rust side loads both behind a new `OrtGate`
(ONNX Runtime `ort` crate + `tokenizers` crate) implementing the existing
`Gate` trait, with a low-confidence band that abstains to `inject`. That
integration is the next step once a model is trained; the only open detail is
rendering `Context.generated_tokens` back to text (the main model's
detokenizer).
