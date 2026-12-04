"""Data schema + loading for the fork/inject classifier.

The labeled example format is one JSON object per line (JSONL):

    {"context": "...", "question": "...", "label": "fold" | "branch" | "abandon",
     "confidence": 0.9, "reason": "optional free-text rationale"}

`question` is the deliberation question (what the gate is asked); `context` is a
text rendering of the agent's state; `label` is the teacher's verdict. `reason`
and `confidence` are metadata.

Three classes:
    0 = "fold"     — incorporate the interruption and continue the current path.
    1 = "branch"   — keep the current path AND explore a divergent branch.
    2 = "abandon"  — the ask is so different the current path should be killed
                     and all effort redirected to the new ask.
"""

from __future__ import annotations

import json

import torch
from torch.utils.data import Dataset

LABELS = {"fold": 0, "branch": 1, "abandon": 2}


def load_examples(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def render(example: dict) -> str:
    """The single text string the classifier encodes.

    question first, then context, separated by a [SEP] marker. For a BERT-style
    tokenizer the literal "[SEP]" is mapped to the special token id.
    """
    return f"{example['question']} [SEP] {example['context']}"


def label_to_target(example: dict) -> int:
    """Class index: 0=fold, 1=branch, 2=abandon."""
    return LABELS[example["label"]]


class ForkDataset(Dataset):
    def __init__(self, examples: list[dict], tokenizer, max_len: int) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len
        # Configure the tokenizer once for fixed-length output.
        self.tokenizer.enable_truncation(max_length=max_len)
        self.tokenizer.enable_padding(length=max_len)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int):
        ex = self.examples[i]
        enc = self.tokenizer.encode(render(ex))
        ids = torch.tensor(enc.ids, dtype=torch.long)
        mask = torch.tensor(enc.attention_mask, dtype=torch.long)
        target = torch.tensor(label_to_target(ex), dtype=torch.long)
        return ids, mask, target


def collate(batch):
    ids = torch.stack([b[0] for b in batch])
    mask = torch.stack([b[1] for b in batch])
    target = torch.stack([b[2] for b in batch])
    return ids, mask, target
