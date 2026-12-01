#!/usr/bin/env python3
"""Re-export the trained classifier to ONNX from a saved `model.pt`.

Uses the fixed forward in `model.py` (explicit slicing instead of `chunk`,
which torch's exporter traces to a `Split` node with an invalid `num_outputs`
attribute that ONNX Runtime rejects).

The weights are unchanged — this only rewrites the exported graph.
"""
import argparse

import torch

from model import build
from train import load_tokenizer, vocab_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="runs_gemma/tokenizer.json")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--ckpt", default="runs_gemma/small/model.pt")
    ap.add_argument("--out", default="runs_gemma/small/fork.onnx")
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    v = vocab_size(tok)
    print(f"vocab={v} preset={args.preset} max_len={args.max_len}")

    model = build(v, args.preset, max_len=args.max_len)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.eval().cpu()
    print(f"loaded {args.ckpt} ({model.num_params()/1e6:.2f}M params)")

    dummy_ids = torch.zeros((1, args.max_len), dtype=torch.long)
    dummy_mask = torch.ones((1, args.max_len), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        args.out,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
    )
    print(f"exported -> {args.out}")

    # Sanity: load it back and confirm no Split nodes with num_outputs remain.
    import onnx

    m = onnx.load(args.out)
    bad = [n for n in m.graph.node if n.op_type == "Split"]
    print(f"Split nodes in export: {len(bad)}")


if __name__ == "__main__":
    main()
