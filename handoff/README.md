# Platonic-representation handoff

A research spike on **cross-model hidden-state transfer**, motivated by the
[Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (Huh et
al., ICML 2024): representations in different models are converging, and related
by simple (linear / scale-rotate) maps.

**The idea.** A large model processes a prompt, pauses, and its hidden state is
read. That state is scaled/rotated by a precomputed alignment map and injected
into a smaller model, which *continues* processing — inheriting the large
model's "ideas" while paying only the small model's forward-pass cost.

## What the paper actually shows (important framing)

- The paper **measures** representational alignment (via mutual k-nearest
  neighbors / CKA), and finds it **increases with scale and performance**. It
  does **not** use k-means, and it does not produce a transfer map itself.
- The one place it applies a **rotation + scale + translation** map is the
  color-cooccurrence experiment (Appendix D), via the **Kabsch–Umeyama**
  algorithm.
- The *general* "map one model onto another" is **model stitching** (a learned
  affine layer), from the paper's related work (Lenc & Vedaldi 2015; Bansal et
  al. 2021; Moschella et al. 2022).

So this spike does what the paper motivates but doesn't implement: build the
alignment map and actually hand a hidden state across models.

## Plan (staged)

1. **v1 — final-layer transfer (this directory).** Align the two models'
   *final* hidden states, then test whether the mapped big-model state
   reproduces the small model's next-token predictions. This validates the
   core hypothesis before anything fancier.
2. **v2 — mid-layer stitching.** Big model runs early layers, small model runs
   late layers, with the residual mapped at the boundary (the "pause, read
   hidden state, continue" handoff proper). Needs care around the KV cache and
   layer correspondence.
3. **v3 — piecewise maps via [e-means](https://arxiv.org/abs/2611.09501).**
   Cluster the big model's hidden states (e-means, Meta FAIR 2026, a ~10×
   faster k-means) and fit a *per-cluster* scale/rotate map, handling the case
   where alignment is only locally linear.

## Files

- `maps.py` — the math (pure NumPy): `fit_linear` (least-squares affine),
  `fit_procrustes` (Kabsch–Umeyama), `fidelity`, `next_token_agreement`.
- `handoff.py` — the torch/transformers pipeline (v1) + CLI.
- `test_maps.py` — unit tests for the map math (no torch needed).

## Run

```sh
# validate the math (anywhere, no torch/GPU)
python test_maps.py

# v1 pipeline (GPU host, e.g. the DGX Spark once the GPU is free)
python handoff.py \
  --big  ~/preempt/models/gemma-3-27b-it \
  --small ~/preempt/models/gemma-3-4b-it \
  --prompts prompts.txt \
  --device cuda
```

`prompts.txt` is one prompt per line (a few hundred short prompts is plenty; the
map is a closed-form least-squares fit).

## Results (v1, final-layer linear map)

Gemma 3 27B → 4B, 236 prompts (188 train / 48 test), GB10 GPU:

| metric | value |
|---|---|
| Linear-map fidelity (test) | 0.596 |
| **No-map baseline** (big vs small next-token) | **0.938** |
| **Handoff** (mapped big → small next-token) | **0.917** |

**Interpretation.** The 27B and 4B models already predict the *same next token*
94% of the time with no map at all — a direct confirmation of representational
convergence at the output level. The crude linear map reproduces the small
model's prediction 92% of the time: it *transfers* the signal, but slightly
*below* the models' natural agreement, because (a) the fit is underdetermined
(188 samples for a 5376×2560 map ≈ 13.7M params) and (b) a cross-size map is
inherently lossy — squeezing 5376 dims into 2560 discards the big model's extra
capacity.

## Results (v2, mid-layer stitch)

Stitch big[..31] → linear map → small[17..], same corpus:

| metric | value |
|---|---|
| **Mid-layer fidelity (full-sequence)** | **0.0338** |
| No-map baseline (big vs small) | 0.938 |
| Stitch vs BIG | 0.896 |
| Stitch vs SMALL | 0.896 |

**The key finding: mid-layer alignment is ~17× stronger than final-layer.**
The mid-layer residuals are nearly *linearly equivalent* (0.034 fidelity) while
the final-layer states are only loosely related (0.596) — the "platonic"
shared representation lives in the middle of the network, and the input/output
projections are the model-specific parts. The stitch is mechanically correct
(produces sensible predictions 90% of the time), but it does not yet *add*
value: its agreement (0.896) is slightly below the no-map baseline (0.938)
because the imperfect map introduces ~4% residual error, and on the ~6% of
prompts where big and small *disagree* the stitch follows neither — it emits a
third token. v3 (e-means piecewise maps) and a per-position or regularized map
are the levers to close that gap.

## Results (v3, e-means piecewise maps)

Same stitch (big[..31] → small[17..]), but a *per-cluster* linear map: cluster
the big model's mid-layer states with e-means (8 clusters) and fit one map per
cluster, applied per-position at stitch time.

| map | stitch vs SMALL |
|---|---|
| global (single linear map) | 0.896 |
| **piecewise (8 e-means clusters)** | **0.917** |
| no-map baseline (big vs small) | 0.938 |

The piecewise map beats the global map (+2 points), confirming the cross-model
alignment is *locally* linear rather than globally — different regions of the
hidden space need different maps. It still falls short of the no-map baseline
(0.938), because each per-cluster map is fit on ~200 samples for a 5376×2560
map (still deeply underdetermined). The lever to close that gap is more data +
regularization (and a `k` sweep), not the clustering method itself.

## Results (v2.5 — regularization + more data)

With a proper ridge penalty and 426 prompts (3499 train token-states), the
picture changes decisively:

| ridge | test fidelity |
|---|---|
| 0 (unregularized) | **64.37** (catastrophic — near-singular least squares) |
| 1e-6 (old default) | 0.034 |
| **1e-2 … 1e4** | **0.0094** |

| metric | value |
|---|---|
| Mid-layer fidelity (best ridge) | **0.0094** |
| Stitch vs SMALL | **0.988** |
| Stitch vs BIG | 0.942 |
| No-map baseline (big vs small) | 0.930 |

**The earlier results were limited by the *unregularized* map, not by the
mechanism.** The 5376×2560 least-squares fit is near-singular (fewer token-states
than features), so ridge=0 blows up (fidelity 64) and even ridge=1e-6 was too
weak. With ridge ≥ 1e-2 the map reaches **99% reconstruction** and the stitch
reproduces the small model **98.8%** of the time — clean confirmation that the
mid-layer residuals are *almost exactly* linearly equivalent (the Platonic
hypothesis, in its strongest form).

The honest corollary: because the map is now near-exact, the stitch *is* the
small model — it transfers the aligned representation, not the big model's
*divergent* ideas (where big and small disagree). Transferring those would need
to preserve information the 5376→2560 squeeze discards; that is the next
frontier, not the map.

## Results (cross-family: Qwen3-32B → Gemma 3 4B)

Last-token states, scale-adaptive ridge, 426 prompts — two *unrelated* models
(Alibaba Qwen vs Google Gemma, different architectures/tokenizers/training):

| layer | test fidelity |
|---|---|
| early | 0.028 |
| mid | 0.027 |
| late | 0.078 |
| final | 0.368 |

The Platonic hypothesis holds **across unrelated families**: the mid/early
layers of Qwen3-32B (5120-dim) and Gemma 3 4B (2560-dim) are ~97% linearly
equivalent, and the representation *degrades* toward the output projection
(0.368 at the final layer) — the same mid-good / output-bad shape as the
same-family run. Cross-family mid-layer alignment (0.027) is ~3× weaker than
same-family (0.009) but still a near-exact linear map, so the shared
"platonic" representation is genuinely universal, not family-specific.

## Open design questions

- **Dimensional mismatch** — Gemma 3 27B (hidden 5376) → 4B (hidden 2560): the
  linear map handles this natively; Procrustes needs a PCA projection to a
  common rank first.
- **Layer correspondence** — where exactly to stitch (which `L_big ↔ L_small`);
  the paper notes this is non-trivial (pairwise alignment, take the max).
- **KV cache** — only the current-token hidden state transfers; the small model
  keeps a *fresh* KV, so it's "seeded with the big model's reasoning", not a
  full context transfer.
- **Same-size vs smaller** — same-size handoff is near-orthogonal (Procrustes);
  cross-size is a general linear map + dimension reduction.
