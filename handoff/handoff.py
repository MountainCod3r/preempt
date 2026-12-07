#!/usr/bin/env python3
"""Platonic-representation handoff (v1 final-layer + v2 mid-layer stitch).

Idea (from the Platonic Representation Hypothesis, Huh et al. 2024): different
models' hidden states are converging to a shared representation, related by a
linear / scale-rotate map. If so, a LARGER model can process a prompt, pause,
have its hidden state read, and hand that state off to a SMALLER model which
continues generation -- the smaller model inherits the larger model's "ideas"
without paying for the larger model's forward pass.

v1 (default): align the *final* hidden states and test whether the mapped big
state reproduces the small model's next-token prediction.

v2 (--layer-big/--layer-small): mid-layer stitch -- run the big model's first
L_big layers, map the residual into the small model's space, and inject it at
the small model's layer L_small, letting the small model's late layers continue.
Tests whether the stitch transfers the BIG model's prediction (its "ideas") or
collapses to the SMALL model's.

Run (on a GPU host, e.g. the DGX Spark):
    python handoff.py --big .../gemma-3-27b-it --small .../gemma-3-4b-it \
        --prompts prompts.txt --device cuda                  # v1
    python handoff.py --big ... --small ... --prompts prompts.txt \
        --layer-big 31 --layer-small 17 --device cuda        # v2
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


def collect_states(model, tok, prompts, device, layer=None) -> np.ndarray:
    """Hidden state at the LAST token, per prompt -> [N, d].

    `layer` selects the residual depth: None = final (post-norm, feeds lm_head),
    `k` = output after `k` layers (the pre-norm residual at the mid-layer
    stitch point). Uses output_hidden_states, so one forward pass yields every
    layer.
    """
    rows = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**ids, output_hidden_states=True)
        h = out.hidden_states[-1 if layer is None else layer]  # [1, T, d]
        rows.append(h[0, -1, :].float().cpu().numpy())
    return np.stack(rows)


def collect_all_layers(model, tok, prompts, device) -> np.ndarray:
    """Last-token hidden state at EVERY layer, per prompt -> [N, L+1, d].

    One forward pass per prompt (output_hidden_states); index [i, k, :] is the
    state after `k` layers (k == L is the post-norm final).
    """
    rows = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**ids, output_hidden_states=True)
        hs = torch.stack([h[0, -1, :] for h in out.hidden_states])  # [L+1, d]
        rows.append(hs.float().cpu().numpy())
    return np.stack(rows)  # [N, L+1, d]


def collect_layer_full_list(model, tok, prompts, device, layer):
    """Full-sequence hidden states at `layer`, one [T_i, d] array per prompt.

    The mid-layer stitch applies the map to *every* position, so the map must be
    fit on every position, not just the last token.
    """
    out = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            o = model(**ids, output_hidden_states=True)
        out.append(o.hidden_states[layer][0].float().cpu().numpy())  # [T_i, d]
    return out


def collect_mid_and_final(model, tok, prompts, device, layer):
    """One forward per prompt: full-sequence state at `layer` + last-token final.

    Returns (mid_list, final_rows) where mid_list is a list of [T_i, d] arrays
    and final_rows is [N, d].
    """
    mid_list = []
    final_rows = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            o = model(**ids, output_hidden_states=True)
        mid_list.append(o.hidden_states[layer][0].float().cpu().numpy())  # [T_i, d]
        final_rows.append(o.hidden_states[-1][0, -1, :].float().cpu().numpy())  # [d]
    return mid_list, np.stack(final_rows)


def logits_from_state(model, h: np.ndarray, device: str) -> np.ndarray:
    """Logits produced by the model's output head from a post-norm hidden state."""
    t = torch.from_numpy(np.asarray(h, dtype=np.float32)).to(device)
    with torch.no_grad():
        return model.lm_head(t.to(model.dtype)).float().cpu().numpy()


def apply_linear_torch(h, W, b):
    """Apply a numpy linear map (W [d_y, d_x], b [d_y]) to a torch tensor
    h [B, T, d_x], preserving h's dtype."""
    dtype = h.dtype
    Wt = torch.from_numpy(W).float().to(h.device)
    bt = torch.from_numpy(b).float().to(h.device)
    return (h.float() @ Wt.T + bt).to(dtype)


def _decoder_layers(model):
    """Return the ModuleList of transformer decoder layers for a model.

    Handles multimodal models (Gemma 3 wraps the transformer in a
    `language_model` submodule) and plain text-only models.
    """
    m = model.model if hasattr(model, "model") else model
    if hasattr(m, "language_model"):
        return m.language_model.layers
    return m.layers


def stitch_forward(big, small, tok, prompt, device, L_big, L_small, W, b):
    """Mid-layer stitch: big[0..L_big] -> T -> small[L_small..N].

    Runs the big model's first L_big layers, maps the residual into the small
    model's space, and injects it at the small model's layer L_small (via a
    forward hook that replaces that layer's output). Returns next-token logits.
    """
    ids = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        big_out = big(**ids, output_hidden_states=True)
    h_big = big_out.hidden_states[L_big]  # [1, T, d_big]
    h_small = apply_linear_torch(h_big, W, b)  # [1, T, d_small]

    def hook(module, args, output):
        # Gemma3DecoderLayer returns the residual tensor directly (the KV cache
        # is mutated in-place via a `cache` argument, not returned). Replace the
        # residual with the mapped big state.
        return h_small

    handle = _decoder_layers(small)[L_small - 1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            small_out = small(**ids)
    finally:
        handle.remove()
    return small_out.logits[0, -1, :].float().cpu().numpy()


def stitch_logits_all(big, small, tok, prompts, device, L_big, L_small, W, b) -> np.ndarray:
    return np.stack(
        [stitch_forward(big, small, tok, p, device, L_big, L_small, W, b) for p in prompts]
    )


def fit_piecewise(X, Y, assignments, k):
    """One linear map per cluster. Degenerate clusters fall back to a global map."""
    out = []
    for c in range(k):
        mask = assignments == c
        if mask.sum() < 2:
            out.append(maps.fit_linear(X, Y))
        else:
            out.append(maps.fit_linear(X[mask], Y[mask]))
    return out


def stitch_forward_piecewise(big, small, tok, prompt, device, L_big, L_small, cluster_maps, centroids):
    """Mid-layer stitch with a per-position map: each token's big state is mapped
    by its nearest cluster's map, then injected into the small model."""
    ids = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        big_out = big(**ids, output_hidden_states=True)
    h_big = big_out.hidden_states[L_big]  # [1, T, d_big]
    T = h_big.shape[1]

    h_f = h_big.float()
    ct = torch.from_numpy(centroids).float().to(device)
    d2 = ((h_f.unsqueeze(2) - ct.unsqueeze(0).unsqueeze(0)) ** 2).sum(-1)  # [1, T, k]
    assign = d2.argmin(-1)  # [1, T]

    d_small = cluster_maps[0][0].shape[0]
    h_small = torch.zeros(1, T, d_small, dtype=h_big.dtype, device=device)
    for c, (Wc, bc) in enumerate(cluster_maps):
        idx = (assign[0] == c).nonzero(as_tuple=False).flatten()
        if len(idx):
            h_small[0, idx, :] = apply_linear_torch(h_big[0, idx, :], Wc, bc)

    def hook(module, args, output):
        return h_small

    handle = _decoder_layers(small)[L_small - 1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            small_out = small(**ids)
    finally:
        handle.remove()
    return small_out.logits[0, -1, :].float().cpu().numpy()


def stitch_logits_all_piecewise(big, small, tok, prompts, device, L_big, L_small, cluster_maps, centroids):
    return np.stack(
        [stitch_forward_piecewise(big, small, tok, p, device, L_big, L_small, cluster_maps, centroids) for p in prompts]
    )


def run_v1(big, big_tok, small, small_tok, prompts, tr, te, args):
    print(f"collecting final states on {len(prompts)} prompts...")
    X = collect_states(big, big_tok, prompts, args.device)
    Y = collect_states(small, small_tok, prompts, args.device)
    print(f"  big hidden dim = {X.shape[1]}, small hidden dim = {Y.shape[1]}")

    W, b = maps.fit_linear(X[tr], Y[tr])
    Yhat_te = maps.apply_linear(X[te], W, b)
    print("\n== linear map (least squares) ==")
    print(f"  test fidelity (norm residual) = {maps.fidelity(Yhat_te, Y[te]):.4f}")

    if X.shape[1] == Y.shape[1]:
        R, c, t = maps.fit_procrustes(X[tr], Y[tr])
        Yp_te = maps.apply_procrustes(X[te], R, c, t)
        print("\n== procrustes (rotation+scale) ==")
        print(f"  scale = {c:.4f}")
        print(f"  test fidelity = {maps.fidelity(Yp_te, Y[te]):.4f}")
    else:
        print(f"\n== procrustes skipped (dim mismatch {X.shape[1]} != {Y.shape[1]}) ==")

    small_logits = logits_from_state(small, Y[te], args.device)
    big_logits = logits_from_state(big, X[te], args.device)
    baseline = maps.next_token_agreement(big_logits, small_logits)
    print("\n== next-token agreement (no-map baseline: big vs small) ==")
    print(f"  {baseline:.3f}  ({baseline*len(te):.0f}/{len(te)} prompts)")

    handoff_logits = logits_from_state(small, Yhat_te, args.device)
    agree = maps.next_token_agreement(handoff_logits, small_logits)
    print("\n== next-token agreement (handoff vs small model) ==")
    print(f"  {agree:.3f}  ({agree*len(te):.0f}/{len(te)} prompts)")
    agree_self = maps.next_token_agreement(small_logits, small_logits)
    print(f"  self-agreement sanity = {agree_self:.3f}")


def run_v2(big, big_tok, small, small_tok, prompts, tr, te, te_prompts, args):
    L_big, L_small = args.layer_big, args.layer_small
    print(f"collecting full-sequence states at big {L_big}, small {L_small}...")
    Xb, Xf = collect_mid_and_final(big, big_tok, prompts, args.device, L_big)
    Ys, Yf = collect_mid_and_final(small, small_tok, prompts, args.device, L_small)
    print(f"  big dim {Xb[0].shape[1]} -> small dim {Ys[0].shape[1]}")

    X_train = np.concatenate([Xb[i] for i in tr], axis=0)
    Y_train = np.concatenate([Ys[i] for i in tr], axis=0)
    X_test = np.concatenate([Xb[i] for i in te], axis=0)
    Y_test = np.concatenate([Ys[i] for i in te], axis=0)
    print(f"  ({X_train.shape[0]} train / {X_test.shape[0]} test token-states)")

    # Ridge sweep on fidelity (cheap): the map is underdetermined, so a stronger
    # L2 penalty should improve generalization.
    ridges = [0.0, 1e-2, 1e0, 1e2, 1e4]
    best_ridge, best_fid = 0.0, float("inf")
    print("\n== linear map fidelity vs ridge ==")
    for ridge in ridges:
        W, b = maps.fit_linear(X_train, Y_train, ridge=ridge)
        fid = maps.fidelity(maps.apply_linear(X_test, W, b), Y_test)
        print(f"  ridge={ridge:.0e}: test fidelity = {fid:.4f}")
        if fid < best_fid:
            best_fid, best_ridge = fid, ridge

    W, b = maps.fit_linear(X_train, Y_train, ridge=best_ridge)
    print(f"\n== using best ridge = {best_ridge:.0e} (fidelity {best_fid:.4f}) ==")

    big_logits = logits_from_state(big, Xf[te], args.device)
    small_logits = logits_from_state(small, Yf[te], args.device)
    baseline = maps.next_token_agreement(big_logits, small_logits)
    print("\n== next-token agreement (no-map baseline: big vs small) ==")
    print(f"  {baseline:.3f}  ({baseline*len(te):.0f}/{len(te)} prompts)")

    print(f"stitching {len(te)} test prompts (big[..{L_big}] -> small[{L_small}..])...")
    stitch = stitch_logits_all(big, small, small_tok, te_prompts, args.device, L_big, L_small, W, b)

    a_big = maps.next_token_agreement(stitch, big_logits)
    print("\n== stitch vs BIG model (does it transfer big's ideas?) ==")
    print(f"  {a_big:.3f}  ({a_big*len(te):.0f}/{len(te)} prompts)")

    a_small = maps.next_token_agreement(stitch, small_logits)
    print("== stitch vs SMALL model (does it reproduce small?) ==")
    print(f"  {a_small:.3f}  ({a_small*len(te):.0f}/{len(te)} prompts)")


def run_v3(big, big_tok, small, small_tok, prompts, tr, te, te_prompts, args):
    L_big, L_small, k = args.layer_big, args.layer_small, args.clusters
    print(f"collecting full-sequence states at big {L_big}, small {L_small}...")
    Xb = collect_layer_full_list(big, big_tok, prompts, args.device, L_big)
    Ys = collect_layer_full_list(small, small_tok, prompts, args.device, L_small)
    Xf = collect_states(big, big_tok, prompts, args.device)
    Yf = collect_states(small, small_tok, prompts, args.device)
    print(f"  big dim {Xb[0].shape[1]} -> small dim {Ys[0].shape[1]}")

    X_train = np.concatenate([Xb[i] for i in tr], axis=0)
    Y_train = np.concatenate([Ys[i] for i in tr], axis=0)

    print(f"e-means clustering {X_train.shape[0]} train states into {k} clusters...")
    centroids, assign = maps.fit_clusters_emeans(X_train, k, seed=args.seed)
    cluster_maps = fit_piecewise(X_train, Y_train, assign, k)
    print(f"  cluster sizes: {[(assign == c).sum() for c in range(k)]}")

    Wg, bg = maps.fit_linear(X_train, Y_train)  # global map for reference

    big_logits = logits_from_state(big, Xf[te], args.device)
    small_logits = logits_from_state(small, Yf[te], args.device)
    baseline = maps.next_token_agreement(big_logits, small_logits)
    print("\n== next-token agreement (no-map baseline: big vs small) ==")
    print(f"  {baseline:.3f}  ({baseline*len(te):.0f}/{len(te)} prompts)")

    print(f"stitching {len(te)} test prompts (global + piecewise)...")
    stitch_g = stitch_logits_all(big, small, small_tok, te_prompts, args.device, L_big, L_small, Wg, bg)
    stitch_p = stitch_logits_all_piecewise(big, small, small_tok, te_prompts, args.device, L_big, L_small, cluster_maps, centroids)

    print("\n== stitch vs SMALL (global map) ==")
    print(f"  {maps.next_token_agreement(stitch_g, small_logits):.3f}")
    print("== stitch vs SMALL (piecewise map) ==")
    print(f"  {maps.next_token_agreement(stitch_p, small_logits):.3f}")
    print("== stitch vs BIG (piecewise map) ==")
    print(f"  {maps.next_token_agreement(stitch_p, big_logits):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Platonic-representation handoff.")
    ap.add_argument("--big", required=True, help="big model path/HF id")
    ap.add_argument("--small", required=True, help="small model path/HF id")
    ap.add_argument("--prompts", default=None, help="prompts file (one per line)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer-big", type=int, default=None, help="v2: big stitch layer")
    ap.add_argument("--layer-small", type=int, default=None, help="v2: small stitch layer")
    ap.add_argument("--clusters", type=int, default=None, help="v3: number of e-means clusters")
    args = ap.parse_args()

    random.seed(args.seed)
    prompts = (
        [l.strip() for l in open(args.prompts) if l.strip()]
        if args.prompts
        else _DEFAULT_PROMPTS
    )

    big, big_tok = load(args.big, args.device)
    small, small_tok = load(args.small, args.device)

    n = len(prompts)
    idx = list(range(n))
    random.shuffle(idx)
    split = int(0.8 * n)
    tr, te = idx[:split], idx[split:]
    te_prompts = [prompts[i] for i in te]

    if args.clusters is not None:
        run_v3(big, big_tok, small, small_tok, prompts, tr, te, te_prompts, args)
    elif args.layer_big is not None and args.layer_small is not None:
        run_v2(big, big_tok, small, small_tok, prompts, tr, te, te_prompts, args)
    else:
        run_v1(big, big_tok, small, small_tok, prompts, tr, te, args)


if __name__ == "__main__":
    main()
