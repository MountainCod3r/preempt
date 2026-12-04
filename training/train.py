"""Train, evaluate, benchmark, and export the fork/inject classifier.

Single run (one preset):
    python train.py --preset small --data data.jsonl --out runs/small

Size sweep (train all presets, print the latency/accuracy table to pick the
knee):
    python train.py --sweep --data data.jsonl --out runs

The tokenizer is reused from a pretrained model (default `bert-base-uncased`);
the trained tokenizer.json is saved alongside the checkpoint and ONNX model so
the Rust side can load the exact same tokenization.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler

from data import ForkDataset, collate, load_examples
from model import PRESETS, ForkClassifier, build


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #
def load_tokenizer(ident: str):
    from tokenizers import Tokenizer

    if os.path.exists(ident):
        tok = Tokenizer.from_file(ident)
    else:
        tok = Tokenizer.from_pretrained(ident)
    return tok


def vocab_size(tok) -> int:
    return tok.get_vocab_size()


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def split(examples: list[dict], val_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    n_val = max(1, int(len(examples) * val_frac))
    val_idx = set(idx[:n_val])
    train = [e for i, e in enumerate(examples) if i not in val_idx]
    val = [e for i, e in enumerate(examples) if i in val_idx]
    return train, val


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_one(
    model: ForkClassifier,
    train_ds,
    val_ds,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
) -> None:
    torch.manual_seed(seed)
    # Balanced sampling: each batch is ~1/3 per class regardless of the label
    # skew, so the model learns all three classes instead of collapsing to the
    # majority.
    counts = Counter(e["label"] for e in train_ds.examples)
    weights = [1.0 / counts[e["label"]] for e in train_ds.examples]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    train_dl = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate
    )
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, collate_fn=collate)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = len(train_dl) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    use_amp = device.startswith("cuda")

    model.train()
    for epoch in range(epochs):
        running = 0.0
        for ids, mask, target in train_dl:
            ids, mask, target = ids.to(device), mask.to(device), target.to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(ids, mask)
                loss = loss_fn(logits, target)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        print(f"  epoch {epoch+1}/{epochs}  loss={running/len(train_dl):.4f}")
    model.eval()


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model: ForkClassifier, val_ds, device: str) -> dict:
    dl = torch.utils.data.DataLoader(val_ds, batch_size=64, collate_fn=collate)
    model.eval()
    preds, labels = [], []
    for ids, mask, target in dl:
        ids, mask = ids.to(device), mask.to(device)
        logits = model(ids, mask)  # [B, 3]
        preds.append(logits.argmax(dim=-1).cpu())
        labels.append(target.cpu())
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()

    acc = float((preds == labels).mean())
    names = ["fold", "branch", "abandon"]
    per_class = {}
    for c in range(3):
        tp = float(((preds == c) & (labels == c)).sum())
        fp = float(((preds == c) & (labels != c)).sum())
        fn = float(((preds != c) & (labels == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        per_class[names[c]] = {
            "precision": prec,
            "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0,
        }
    return {"acc": acc, "per_class": per_class, "preds": preds, "labels": labels}


# --------------------------------------------------------------------------- #
# latency
# --------------------------------------------------------------------------- #
@torch.no_grad()
def benchmark_latency(model: ForkClassifier, tok, max_len: int, device: str, n: int = 200) -> float:
    text = "Does this interruption warrant a divergent branch? [SEP] the agent is researching"
    enc = tok.encode(text)
    ids = torch.tensor(enc.ids[:max_len], dtype=torch.long).unsqueeze(0).to(device)
    mask = torch.tensor(enc.attention_mask[:max_len], dtype=torch.long).unsqueeze(0).to(device)
    # pad to max_len
    pad = max_len - ids.shape[1]
    if pad > 0:
        ids = torch.cat([ids, torch.zeros(1, pad, dtype=torch.long, device=device)], dim=1)
        mask = torch.cat([mask, torch.zeros(1, pad, dtype=torch.long, device=device)], dim=1)

    model.eval()
    for _ in range(20):  # warmup
        model(ids, mask)
    times = []
    for _ in range(n):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(ids, mask)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def export_onnx(model: ForkClassifier, max_len: int, path: str) -> None:
    model.eval().cpu()
    dummy_ids = torch.zeros((1, max_len), dtype=torch.long)
    dummy_mask = torch.ones((1, max_len), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
    )
    print(f"  exported ONNX -> {path}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def run_preset(preset: str, args, tok, train, val, device) -> dict:
    v = vocab_size(tok)
    model = build(v, preset, max_len=args.max_len)
    print(f"\n== preset '{preset}'  ({model.num_params()/1e6:.2f}M params) ==")
    train_ds = ForkDataset(train, tok, args.max_len)
    val_ds = ForkDataset(val, tok, args.max_len)
    train_one(
        model,
        train_ds,
        val_ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )
    res = evaluate(model, val_ds, device)
    lat = benchmark_latency(model, tok, args.max_len, device)
    out_dir = os.path.join(args.out, preset)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    export_onnx(model, args.max_len, os.path.join(out_dir, "fork.onnx"))
    acc = res["acc"]
    f1s = {k: f"{v['f1']:.3f}" for k, v in res["per_class"].items()}
    print(f"  acc={acc:.3f}  f1={f1s}  latency={lat:.2f}ms")
    return {
        "preset": preset,
        "params": model.num_params(),
        "acc": acc,
        "per_class": res["per_class"],
        "latency_ms": lat,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the fork/inject classifier.")
    ap.add_argument("--data", required=True, help="labeled JSONL (from distill.py).")
    ap.add_argument("--tokenizer", default="bert-base-uncased", help="HF id or local tokenizer.json.")
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--sweep", action="store_true", help="run every preset and print a table.")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    tok = load_tokenizer(args.tokenizer)
    os.makedirs(args.out, exist_ok=True)
    tok.save(os.path.join(args.out, "tokenizer.json"))

    examples = load_examples(args.data)
    train, val = split(examples, args.val_frac, args.seed)
    print(f"{len(train)} train / {len(val)} val examples")

    if args.sweep:
        rows = [run_preset(p, args, tok, train, val, device) for p in PRESETS]
        print("\n== sweep (pick the knee: accuracy plateau vs latency) ==")
        print(f"{'preset':8} {'params':>8} {'acc':>7} {'lat(ms)':>8}")
        for r in rows:
            print(
                f"{r['preset']:8} {r['params']/1e6:7.2f}M {r['acc']:7.3f} {r['latency_ms']:8.2f}"
            )
    else:
        run_preset(args.preset, args, tok, train, val, device)


if __name__ == "__main__":
    main()
