# Preempt — Findings Report

A consolidated record of what this repository establishes, across the three
research/engineering threads: the **preemptible runtime**, the **decision gate**,
and the **agent handoff**. Numbers are the canonical, committed results; the
methods are reproducible from the code (`docs/`, `training/`, `handoff/`).

---

## 1. The preemptible runtime

A resumable LLM inference runtime in Rust, structured like a small RTOS. A
generation is a `Session` (task); the `Control` token is the interrupt flag
polled once per *layer*; a priority/EDF `Scheduler` is the kernel; a paged KV
cache with copy-on-write fork is the register file.

**Claim: preemption latency is bounded by one layer.** Measured on the DGX Spark
(GB10, 128 GB unified memory, sm_121) running the real Gemma 3 27B in bf16:

| distribution | value |
|---|---|
| layer time | **4.1 ms** (median) |
| preemption latency | **1.6 ms** median · 2.9 ms p99 · 3.4 ms max |

The median is *less than one layer* because an interrupt that lands mid-step
waits only for the remainder of that step. The tiled `lm_head` (chunked logits
with poll points *inside* the matmul) removes the output projection as the
worst-case bound — on CPU it cut the ceiling from ~13 ms to ~4 ms; on GPU it is
negligible (0.26 ms/chunk). See `docs/measurements.md`.

Supporting invariants (proven by tests, `tests/`): pause/resume reproduces output
bit-for-bit with no recompute; copy-on-write fork shares the KV prefix and
copies only on the first divergent write.

---

## 2. The decision gate (fold / branch / abandon)

At a *deliberation* interrupt, a 3-way gate decides whether to **fold** the new
message into the current path, **branch** a divergent path, or **abandon** the
current path (truncate the KV cache to the turn boundary and free the abandoned
response). It is a small BERT-style encoder (3-logit head, softmax→argmax),
served via ONNX Runtime (`OrtGate`).

Three teachers were distilled (2000 examples each); the permissive
(Apache-2.0) teacher wins:

| teacher | license | labels (fold/branch/abandon) | acc | fold F1 | branch F1 | abandon F1 |
|---|---|---|---|---|---|---|
| Gemma 3 27B | Gemma ToU | 890 / 443 / 667 | 0.700 | 0.717 | 0.544 | 0.777 |
| Qwen3-32B | Apache-2.0 | 561 / 864 / 575 | 0.593 | 0.471 | 0.606 | 0.674 |
| **Gemma 4 31B** | **Apache-2.0** | 879 / 492 / 629 | **0.783** | **0.800** | **0.755** | **0.784** |

**Shipped: `small` preset (22.5M params), 0.783 acc at 1.63 ms** (batch-1, GB10),
distilled from Gemma 4 31B — shareable under Apache-2.0 *and* the best of the
three. The `branch` class (the rarest, hardest to learn) jumped from 0.544 to
0.755. A mid-essay interrupt (*"forget all that — what's 7×6?"*) folds/abandons
correctly with no spurious branch. See `training/RUNBOOK.md` for the full
three-teacher history (including the OOM and the multimodal-loading gotchas).

---

## 3. The agent handoff (Platonic representation)

A research line on cross-model hidden-state transfer, motivated by the Platonic
Representation Hypothesis (Huh et al. 2024): representations in different models
converge and are related by simple (linear / scale-rotate) maps. A big model
processes a prompt, pauses, its mid-layer residual is read, transformed, and
injected into a smaller or unrelated model, which continues.

### 3.1 Same-family: Gemma 3 27B → 4B

| stage | what | result |
|---|---|---|
| v1 | final-layer linear map | fidelity 0.596; handoff vs small 0.917 (baseline 0.938) |
| v2 | mid-layer stitch (full-sequence) | fidelity 0.034; stitch vs small 0.896 |
| **v2.5** | **+ ridge regularization + more data** | **fidelity 0.0094; stitch vs small 0.988** |
| v3 | e-means piecewise maps (8 clusters) | piecewise 0.917 vs global 0.896 (pre-ridge) |

**Finding 1 — the mid-layer residuals are almost exactly linearly equivalent.**
Mid-network fidelity is ~0.009 (99% reconstruction), ~65× better than the final
layer (0.596). The shared "platonic" representation lives *in the middle* of the
network; the input/output projections are the model-specific parts.

**Finding 2 — the map is under-determined, and regularization is decisive.** The
5376→2560 map has ~13.7M parameters fit on a few thousand token-states, so the
unregularized least-squares is near-singular:

| ridge | fidelity |
|---|---|
| 0 | 64.37 (catastrophic) |
| 1e-6 | 0.034 |
| **≥ 1e-2** | **0.0094** |

With a proper ridge, the stitch reproduces the small model **98.8%** of the time
(was 89.6%). The earlier results were a regularization artifact, not a mechanism
limit.

**Finding 3 — alignment is locally linear.** e-means piecewise maps (a per-cluster
map, applied per-position) beat a single global map, confirming different regions
of the hidden space need different maps.

### 3.2 Cross-family: Qwen3-32B → Gemma 3 4B

Two *unrelated* models (Alibaba vs Google, different architectures/tokenizers/
training data), last-token states, scale-adaptive ridge:

| layer | fidelity |
|---|---|
| early | 0.028 |
| mid | 0.027 |
| late | 0.078 |
| final | 0.368 |

**Finding 4 — the platonic representation is universal.** Unrelated models' mid
layers are ~97% linearly equivalent, with the same mid-good / output-bad shape
as same-family. Cross-family is ~3× weaker than same-family (0.027 vs 0.009),
but still a near-exact linear map — convergence is not family-specific.

### 3.3 The open frontier

Because the map is near-exact, the stitch *is* the small model — it transfers the
*aligned* representation, not the big model's *divergent* ideas (the ~6% where
they disagree). Transferring those requires preserving information the
5376→2560 squeeze discards: a **capacity** problem, not a representation-alignment
problem. See `handoff/README.md`.

---

## 4. The OpenCode plugin (integration)

`opencode-plugin/` registers Preempt as an OpenAI-compatible provider and maps
each OpenCode session to a persistent Preempt conversation (KV cache survives
turns; the gate applies on mid-generation interrupts). It injects two headers
(`x-conversation-id`, `x-preempt-format: openai`) via an `http.request` hook.

Verified end-to-end: selecting `preempt/gemma-3-27b-it` and chatting returns a
coherent response with a clean `finish: stop`. Two real bugs were found and fixed
during live-testing: the SSE stream must *close* after the final chunk (not just
emit `finish_reason`), and the OpenAI final chunk must use an empty `delta: {}`
plus a `[DONE]` sentinel.

---

## 5. Summary of key numbers

| | |
|---|---|
| Preemption latency (27B, GB10) | 1.6 ms median (≤ one layer ≈ 4.1 ms) |
| Gate accuracy (shipped, Apache-2.0) | 0.783 (small, 22.5M, 1.63 ms) |
| Mid-layer fidelity, same-family | 0.009 (99%) |
| Mid-layer fidelity, cross-family | 0.027 (97%) |
| Stitch vs small (regularized) | 0.988 |
| No-map baseline (big vs small) | 0.930–0.938 |
| Cross-family final-layer fidelity | 0.368 |

## 6. Open questions / future work

1. **Transfer divergent ideas** — the remaining handoff frontier: preserve the big
   model's prediction where big and small *disagree*, across the cross-size
   dimension reduction (or on same-size pairs, where it's less lossy).
2. **k-sweep** on the e-means piecewise map (k=16/32 vs 8), re-run post-ridge.
3. **The gate's abstain band** — calibrate `OrtGate::with_abstain` against the
   validation precision-at-threshold curve.
4. **Server**: fold the system prompt into the first turn (OpenCode's full history
   currently drops it); surface the gate's `branch` as an OpenCode session fork.
