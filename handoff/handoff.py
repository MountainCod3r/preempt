#!/usr/bin/env python3
"""Platonic-representation handoff: proof of concept (v1, final-layer transfer).

Idea (from the Platonic Representation Hypothesis, Huh et al. 2024): different
models' hidden states are converging to a shared representation, related by a
linear / scale-rotate map. If so, a LARGER model can process a prompt, pause,
have its hidden state read, and hand that state off to a SMALLER model which
continues generation -- the smaller model inherits the larger model's "ideas"
without paying for the larger model's forward pass.

v1 scope (this file): align the *final* hidden states (the vector that feeds the
output projection) of a big and small model, then test whether the mapped big
state reproduces the small model's next-token predictions. This validates the
core hypothesis before building the full mid-layer stitching (v2) and the
e-means piecewise maps (v3).

Run (on a GPU host, e.g. the DGX Spark):
    python handoff.py \
        --big  ~/preempt/models/gemma-3-27b-it \
        --small ~/preempt/models/gemma-3-4b-it \
        --prompts prompts.txt \
        --device cuda

prompts.txt is one prompt per line (a few hundred short prompts suffice for a
first look; the map is a least-squares fit, cheap to compute).
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import maps

_DEFAULT_PROMPTS = [
    "Explain how a transformer works in two sentences.",
    "What is the capital of France?",
    "Write a haiku about a river.",
    "What is the derivative of x squared?",
    "Summarize the theory of evolution.",
    "What causes the seasons?",
    "Name three prime numbers greater than 50.",
    "How does a jet engine work?",
    "What is photosynthesis?",
    "Translate 'good morning' into Spanish.",
]


def load(path_or_id: str, device: str):
    tok = AutoTokenizer.from_pretrained(path_or_id)
    model = AutoModelForCausalLM.from_pretrained(
        path_or_id, torch_dtype=torch.bfloat16
    ).to(device).eval()
    return model, tok


def collect_final_states(model, tok, prompts, device) -> np.ndarray:
    """Final (post-norm) hidden state at the LAST token, per prompt -> [N, d].

    This vector is what the model's lm_head consumes to predict the next token,
    so it is the natural "handoff state".
    """
    rows = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**ids, output_hidden_states=True)
        h = out.hidden_states[-1]  # [1, T, d], already final-normalized
        rows.append(h[0, -1, :].float().cpu().numpy())
    return np.stack(rows)


def logits_from_state(model, h: np.ndarray, device: str) -> np.ndarray:
    """Logits produced by the model's output head from a post-norm hidden state."""
    t = torch.from_numpy(np.asarray(h, dtype=np.float32)).to(device)
    with torch.no_grad():
        return model.lm_head(t.to(model.dtype)).float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Platonic-representation handoff (v1).")
    ap.add_argument("--big", required=True, help="big model path/HF id")
    ap.add_argument("--small", required=True, help="small model path/HF id")
    ap.add_argument("--prompts", default=None, help="prompts file (one per line)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    prompts = (
        [l.strip() for l in open(args.prompts) if l.strip()]
        if args.prompts
        else _DEFAULT_PROMPTS
    )

    big, big_tok = load(args.big, args.device)
    small, small_tok = load(args.small, args.device)

    print(f"collecting states on {len(prompts)} prompts...")
    X = collect_final_states(big, big_tok, prompts, args.device)      # [N, d_big]
    Y = collect_final_states(small, small_tok, prompts, args.device)  # [N, d_small]
    print(f"  big hidden dim = {X.shape[1]}, small hidden dim = {Y.shape[1]}")

    # Train/test split.
    n = len(prompts)
    idx = list(range(n))
    random.shuffle(idx)
    split = int(0.8 * n)
    tr, te = idx[:split], idx[split:]

    # --- linear map (handles dim mismatch) ---
    W, b = maps.fit_linear(X[tr], Y[tr])
    Yhat_te = maps.apply_linear(X[te], W, b)
    print("\n== linear map (least squares) ==")
    print(f"  test fidelity (norm residual) = {maps.fidelity(Yhat_te, Y[te]):.4f}")

    # --- Procrustes (only if dims match; else PCA-reduce for illustration) ---
    if X.shape[1] == Y.shape[1]:
        R, c, t = maps.fit_procrustes(X[tr], Y[tr])
        Yp_te = maps.apply_procrustes(X[te], R, c, t)
        print("\n== procrustes (rotation+scale) ==")
        print(f"  scale = {c:.4f}")
        print(f"  test fidelity = {maps.fidelity(Yp_te, Y[te]):.4f}")
    else:
        print(
            f"\n== procrustes skipped (dim mismatch {X.shape[1]} != {Y.shape[1]}) =="
        )

    # --- next-token agreement: does the mapped big state reproduce the small
    #     model's own prediction? ---
    small_logits = logits_from_state(small, Y[te], args.device)  # small's own logits
    big_logits = logits_from_state(big, X[te], args.device)      # big's own logits

    # Baseline: how much do the two models *already* agree at the output level,
    # with no map? (Tells us how much the map actually adds.)
    baseline = maps.next_token_agreement(big_logits, small_logits)
    print("\n== next-token agreement (no-map baseline: big vs small) ==")
    print(f"  {baseline:.3f}  ({baseline*len(te):.0f}/{len(te)} prompts)")

    # Handoff: mapped big state -> small model's output head.
    handoff_logits = logits_from_state(small, Yhat_te, args.device)
    agree = maps.next_token_agreement(handoff_logits, small_logits)
    print("\n== next-token agreement (handoff vs small model) ==")
    print(f"  {agree:.3f}  ({agree*len(te):.0f}/{len(te)} prompts)")

    # Sanity ceiling: how often does the small model agree with a perfect copy
    # of itself? (Should be ~1.0 -- confirms the pipeline is wired correctly.)
    agree_self = maps.next_token_agreement(small_logits, small_logits)
    print(f"  self-agreement sanity = {agree_self:.3f}")


if __name__ == "__main__":
    main()
