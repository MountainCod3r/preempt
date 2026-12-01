#!/usr/bin/env python3
"""Generate reference logits from HF transformers for the parity check.

Loads google/gemma-3-27b-it in bf16, runs one forward pass over a short prompt,
and writes the token ids plus the last-position logits (f32) to a JSON file that
`examples/gemma_parity.rs` reads back.
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-27b-it")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--out", default="/tmp/parity_ref.json")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = model.to("cuda")
    model.eval()

    enc = tok(args.prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(model.device)
    with torch.no_grad():
        out = model(input_ids=input_ids)

    logits = out.logits[0, -1].float().cpu().tolist()  # vocab-length, last position
    data = {"input_ids": input_ids[0].cpu().tolist(), "logits": logits}
    with open(args.out, "w") as f:
        json.dump(data, f)

    print(f"wrote {args.out}: seq_len={input_ids.shape[1]} vocab={len(logits)}")
    top = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)[:5]
    print("top-5 ids:", top)
    print("decoded top-1:", tok.decode(top[0]))


if __name__ == "__main__":
    main()
