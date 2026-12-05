# A custom fold/branch/abandon classifier (decision-gate model)

**Branch:** `research/decision-gate` · status: trained + served via `OrtGate`

## Goal

A small, trained classifier that implements `Gate::decide(&Deliberation,
&Context) -> Decision` — deciding **fold vs branch vs abandon** — with
sub-2 ms latency on the GB10 (vs a large decision model's tens of ms) and a
low-confidence `abstain → inject` escape hatch.

## Architecture

A small BERT-style encoder:

```
tokenize(question + " [SEP] " + context)
  → tok-embed + learned position
  → N × [ pre-norm MHA + pre-norm GELU-FFN ]
  → LayerNorm → mean-pool over non-pad → Linear(hidden, 3) → logits
```

The head emits **three logits** — `fold`, `branch`, `abandon` — and the serving
side takes a softmax→argmax (no binary threshold, no separate abstain logit).

- **Tokenizer** — reused pretrained (`bert-base-uncased`, vocab 30522). The
  token embedding (`vocab × hidden`) dominates the count at the small end; a
  trained 8–16k BPE tokenizer is the lever to shrink it further.
- **Size sweep** (`model.PRESETS`):

  | preset | hidden/layers/heads | total params (≈) |
  |---|---|---|
  | micro | 128 / 3 / 4 | 4.5M |
  | tiny  | 192 / 4 / 4 | 7.7M |
  | small | 384 / 6 / 6 | 22.5M |
  | base  | 512 / 8 / 8 | 41.0M |

- **Output** — three logits → softmax → argmax. `Decision { action, confidence }`
  carries the winning class's probability; a low-confidence band defers to
  `Inject`.

## Data & distillation

Schema (JSONL):

```json
{"context": "...", "question": "...", "label": "fold|branch|abandon",
 "confidence": 0.9, "reason": "..."}
```

`distill.py` runs two teacher passes — **generate** diverse agent-mid-task +
interruption scenarios (targeting ~55% fold / 30% branch / 15% abandon), then
**label** each fold/branch/abandon with confidence and a one-line rationale. The
rationale is kept for eyeballing/analysis; confidence is kept as metadata (the
training loss is hard-label cross-entropy).

The current run used `google/gemma-3-27b-it` as the teacher and produced **2000
examples — 890 fold / 443 branch / 667 abandon** (the teacher over-produced
abandon vs. the 15% target; the balanced sampler handles the skew). The schema is
agnostic to label source, so task-reward labels can be merged in later.

## Training

- Loss: `CrossEntropyLoss` on hard labels; `AdamW` (lr 3e-4, wd 0.01),
  `OneCycleLR`, bf16 autocast, 10 epochs, batch 64. On the DGX this is minutes
  for any preset.
- A `WeightedRandomSampler` balances each batch ~1/3 per class so the model
  learns all three classes rather than collapsing to the majority.
- Split: 85/15 train/val (seed 0).
- Eval: accuracy + per-class precision/recall/F1.

## Latency & the knee

`train.py --sweep` trains all presets and reports `params / acc / latency(ms)`
(batch-1, median). Measured on the GB10:

| preset | params | acc | latency (ms) |
|---|---|---|---|
| micro | 4.5M | 0.643 | 0.46 |
| tiny | 7.7M | 0.667 | 0.71 |
| **small** | 22.5M | **0.700** | **1.64** |
| base | 41.0M | 0.697 | 2.94 |

**The knee is `small`**: 0.700 acc at 1.64 ms. `base` is actually *slightly
worse* (0.697) at 1.8× the latency, so accuracy has plateaued. Per-class F1 for
`small`: fold 0.717 / branch 0.544 / abandon 0.777. (`branch` is the hardest
class — it is the rarest and the closest to `fold`.)

## Export & serving

`train.py` writes, per preset:
- `model.pt` — PyTorch checkpoint,
- `fork.onnx` — fixed `[1, 256]` input, single `logits` (`[1, 3]`) output,
  opset 18 (with external `fork.onnx.data` for the weights),
- `tokenizer.json` — the exact tokenizer, for identical Rust-side tokenization.

The serving side is `OrtGate` (feature `ort`) behind the existing `Gate` trait:
ONNX Runtime (`ort` crate) + `tokenizers` crate, softmax→argmax with an optional
abstain band → `Decision`. The one seam a deployment must fill is
`OrtGate::with_renderer` — the classifier is trained on *text*, so the main
model's detokenizer must render `Context.generated_tokens` back to text. Run the
gate test with:

```bash
cargo test --features ort --test ort_gate   # from the repo root; or set ORT_MODEL/ORT_TOKENIZER
```

## Abstain / calibration

The serving side supports `OrtGate::with_abstain(threshold)`: if the winning
class's probability is below the threshold, the gate defers to `Inject` (the safe
default). Pick the threshold from the val set's precision-at-threshold curve
rather than trusting the raw softmax probability. The shipped default is `0.0`
(argmax, no abstain).
