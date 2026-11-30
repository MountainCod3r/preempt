# A custom fork/inject classifier (decision-gate model)

**Branch:** `research/decision-gate` · status: training pipeline written, to be
run on the DGX Spark.

## Goal

Replace `StubGate` (the keyword heuristic) with a small, trained classifier that
implements `Gate::decide(&Deliberation, &Context) -> Decision` — deciding
*fold vs branch* — with **~10× lower latency than laya** (421M → ~5–40M params)
and a calibrated `abstain → inject` escape hatch.

## Why the DGX Spark is a good fit

One box with 128 GB unified memory does the whole job: run the **teacher**
(32B+ for distillation), **train** the tiny student (minutes), and eventually
**serve** the classifier + main model + branches in a single address space.

## Architecture

A small BERT-style encoder:

```
tokenize(question + " [SEP] " + context)
  → tok-embed + learned position
  → N × [ pre-norm MHA + pre-norm GELU-FFN ]
  → LayerNorm → mean-pool over non-pad → Linear(hidden, 1) → logit
```

- **Tokenizer** — reused pretrained (`bert-base-uncased`, 30k wordpiece). The
  token embedding (`vocab × hidden`) dominates the count at the small end; a
  trained 8–16k BPE tokenizer is the lever to shrink it further.
- **Size sweep** (`model.PRESETS`):

  | preset | hidden/layers/heads | total params (≈) |
  |---|---|---|
  | micro | 128 / 3 / 4 | 4.6M |
  | tiny  | 192 / 4 / 4 | 7.7M |
  | small | 384 / 6 / 6 | 22M |
  | base  | 512 / 8 / 8 | 41M |

- **Output** — a single logit → sigmoid → `P(branch)`. `Decision { action,
  confidence }` thresholds it; low confidence defers to `inject`.

## Data & distillation

Schema (JSONL):

```json
{"context": "...", "question": "...", "label": "fold|branch",
 "confidence": 0.9, "reason": "..."}
```

`distill.py` runs two teacher passes — **generate** diverse agent-mid-task +
interruption scenarios, then **label** each fold/branch with confidence and a
one-line rationale. The rationale is kept for eyeballing/analysis; confidence is
kept for abstain calibration (the training loss is a hard-label BCE; a soft-label
variant is a one-line change).

This is the *bootstrap*. The schema is deliberately agnostic to label source, so
task-reward labels can flow in later and be merged by re-running `train.py` on
the union.

## Training

- Loss: `BCEWithLogitsLoss` on hard labels; `AdamW` (lr 3e-4, wd 0.01),
  `OneCycleLR`, bf16 autocast, ~5 epochs. On the DGX this is minutes for any
  preset.
- Split: 85/15 train/val.
- Eval: accuracy/precision/recall at 0.5 and 0.7 thresholds, plus the raw prob
  distribution for calibration.

## Latency & the knee

`train.py --sweep` trains all presets and reports `params / acc / precision /
recall / latency(ms)` (batch-1, median). The **knee** is where accuracy plateaus
while latency keeps rising — the answer to "how light can we go". Expected shape:
`micro`/`tiny` lose a couple of points but run 5–10× faster than `base`, and on
Blackwell even `base` is ~1–3 ms in FP16 (well under 1 ms in FP8), versus
laya's ~33 ms local.

## Export & serving

`train.py` writes, per preset:
- `model.pt` — PyTorch checkpoint,
- `fork.onnx` — fixed `[1, max_len]` input, single `logits` output, opset 17,
- `tokenizer.json` — the exact tokenizer, for identical Rust-side tokenization.

The serving side is the `OrtGate` (feature `ort`) behind the existing `Gate`
trait: ONNX Runtime (`ort` crate) + `tokenizers` crate, threshold + abstain band
→ `Decision`. It is built (`src/gate_ort.rs`) and compiles against the real
crates; the one seam a deployment must fill is [`OrtGate::with_renderer`] — the
classifier is trained on *text*, so the main model's detokenizer must render
`Context.generated_tokens` back to text. Run the gate test on the Spark with:

```bash
cargo test --features ort --test ort_gate   # from the repo root; or set ORT_MODEL/ORT_TOKENIZER
```

## Abstain / calibration

Mirroring the decision-model finding that *escape-hatch behavior matters more
than size*: pick the abstain band from the val set's precision-at-threshold
curve (e.g. defer to `inject` below the confidence where precision drops), rather
than trusting the raw probability. The eval already reports 0.5/0.7 thresholds;
a small calibration script is the natural next step.
