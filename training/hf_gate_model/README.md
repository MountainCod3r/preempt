---
language:
  - en
license: apache-2.0
pipeline_tag: text-classification
tags:
  - decision-gate
  - agent
  - interrupt-handling
  - bert
  - onnx
  - text-classification
widget:
  - text: "The user just changed the goal entirely — should the agent fold this in, fork a branch, or abandon the current path? [SEP] the agent is writing a report on Roman history for a school assignment"
    example_title: "Abandon"
  - text: "A tool returned an updated estimate of 12 instead of 15 — should the agent fold this in, fork a branch, or abandon the current path? [SEP] the agent is estimating project costs"
    example_title: "Fold"
---

# Preempt Decision Gate — `small` (fold / branch / abandon)

A tiny BERT-style encoder that acts as the **decision gate** for the
[Preempt](https://github.com/preempt) preemptible LLM runtime. At a *deliberation*
interrupt — a moment where an agent has a genuine choice — it answers one typed
question:

> Should this interruption be **folded** into the current path, explored as a
> **branch**, or should the current path be **abandoned**?

It emits three logits (`fold`, `branch`, `abandon`); the runtime takes a
softmax→argmax and maps them to `Action::{Inject, Branch, Abandon}`. This
**`small`** preset is the latency/accuracy knee of the size sweep: 22.5M params
at 1.64 ms (batch-1, GB10 GPU).

## Model details

| | |
|---|---|
| **Architecture** | BERT-style encoder (`ForkClassifier`), pre-norm MHA + GELU-FFN, mean-pool → 3-logit head |
| **Size (this preset)** | hidden 384 · 6 layers · 6 heads · FFN ×4 · `max_len` 256 |
| **Parameters** | ~22.5M |
| **Tokenizer** | `bert-base-uncased` (WordPiece, vocab 30522) |
| **Classes** | `fold` (0), `branch` (1), `abandon` (2) |
| **Output** | `[1, 3]` logits (softmax → argmax, no binary threshold) |
| **Format** | ONNX (opset 18) + PyTorch `model.pt` + `tokenizer.json` |

Input is rendered as `"{question} [SEP] {context}"`, tokenized/padded to
`[1, 256]`, with `input_ids` and `attention_mask` as the two inputs.

## Training data

2,000 synthetic examples of an autonomous agent mid-task interrupted by new
information, distilled from `google/gemma-3-27b-it` as the teacher. Label
distribution: **890 fold / 443 branch / 667 abandon**.

The examples are LLM-generated and *not* human-verified or task-reward-labeled;
they are the bootstrap dataset for the gate. The schema
(`{"context", "question", "label", "confidence", "reason"}`) is label-source
agnostic so task-reward labels can be merged in later.

## Training procedure

- **Loss**: `CrossEntropyLoss` on hard labels
- **Optimizer**: `AdamW` (lr 3e-4, wd 0.01) with `OneCycleLR`, bf16 autocast
- **Epochs / batch**: 10 / 64, 85/15 train/val split, seed 0
- **Sampling**: `WeightedRandomSampler` (balanced ~⅓ per class) to counter the label skew

## Evaluation

Held-out val set (3 classes):

| metric | value |
|---|---|
| **Accuracy** | **0.700** |
| F1 — fold | 0.717 |
| F1 — branch | 0.544 |
| F1 — abandon | 0.777 |
| **Latency** (batch-1, GB10 GPU) | **1.64 ms** |

Full size sweep (accuracy vs. latency, on the GB10):

| preset | params | acc | latency (ms) |
|---|---|---|---|
| micro | 4.5M | 0.643 | 0.46 |
| tiny | 7.7M | 0.667 | 0.71 |
| **small** | 22.5M | **0.700** | **1.64** |
| base | 41.0M | 0.697 | 2.94 |

## Intended use

As the `Gate` in the Preempt runtime (served via `OrtGate`, ONNX Runtime +
`tokenizers`). It is **not** a general-purpose text classifier and should not be
used as one.

## Files in this model

- `fork.onnx` — ONNX graph (opset 18); the weights are in the accompanying
  `fork.onnx.data` (external-data format).
- `model.pt` — PyTorch state dict (rebuild with `training/model.py`).
- `tokenizer.json` — the exact tokenizer for identical serving-side tokenization.

## Limitations

- **`branch` is the weakest class** (F1 0.544) — it is the rarest and closest to
  `fold`.
- **Synthetic labels**: distilled from an LLM teacher, not human-verified; there
  is no ground-truth task reward backing the decisions.
- **English only**, trained on synthetic agent scenarios; domain shift to
  real agent logs is untested.
- **Confidence is uncalibrated** — it is a softmax probability, not a calibrated
  likelihood. The runtime supports an `abstain → inject` band for this reason.
- **Bias/representativeness**: the label distribution reflects one teacher
  model's judgment and may inherit its biases.

## Licensing note

The model **code and architecture** are Apache-2.0, and the tokenizer
(`bert-base-uncased`) is Apache-2.0. However, the **training labels** were
distilled from `google/gemma-3-27b-it`, released under the **Gemma Terms of
Use** (not Apache-2.0). Review the Gemma Terms of Use before redistributing the
trained weights or the distilled dataset; the derived weights may be subject to
those terms rather than Apache-2.0.
