"""The fork/inject classifier: a small BERT-style encoder + binary head.

Size is a sweepable hyperparameter via the `PRESETS` table, so the pipeline can
answer "how light can we go" empirically rather than guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class Config:
    vocab_size: int
    hidden: int
    num_layers: int
    num_heads: int
    max_len: int = 256
    dropout: float = 0.1
    #: MLP expansion factor.
    ffn_mult: int = 4

    def __post_init__(self) -> None:
        assert self.hidden % self.num_heads == 0, "hidden must be divisible by num_heads"

    @property
    def head_dim(self) -> int:
        return self.hidden // self.num_heads


#: Named presets for the size sweep. `encoder` is the attention+FFN stack; the
#: total adds the token embedding (vocab x hidden), which dominates at the small
#: end — hence "micro" and the note in README about a smaller tokenizer vocab.
PRESETS: dict[str, dict[str, int]] = {
    "micro": {"hidden": 128, "num_layers": 3, "num_heads": 4},   # ~4.6M total
    "tiny":  {"hidden": 192, "num_layers": 4, "num_heads": 4},   # ~7.7M
    "small": {"hidden": 384, "num_layers": 6, "num_heads": 6},   # ~22M
    "base":  {"hidden": 512, "num_layers": 8, "num_heads": 8},   # ~41M
}


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.hidden, 3 * cfg.hidden, bias=False)
        self.out = nn.Linear(cfg.hidden, cfg.hidden, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        # Explicit slicing rather than `.chunk(3, dim=-1)`: torch's ONNX
        # exporter traces chunk to a `Split` node with a `num_outputs` attribute
        # that ONNX Runtime rejects.
        qkv = self.qkv(x)
        d = qkv.shape[-1] // 3
        q = qkv[..., :d]
        k = qkv[..., d : 2 * d]
        v = qkv[..., 2 * d :]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        # mask is [B, T] of 0/1; broadcast to [B, 1, 1, T] and null out pads.
        att = att.masked_fill(mask[:, None, None, :] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)


class Block(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden)
        self.attn = MultiHeadAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.ffn_mult * cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.ffn_mult * cfg.hidden, cfg.hidden),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), mask))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class ForkClassifier(nn.Module):
    """Encodes `[question] [SEP] [context]` and outputs three logits: the
    (uncalibrated) scores for `fold`, `branch`, and `abandon`."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.hidden, padding_idx=0)
        self.pos_embed = nn.Embedding(cfg.max_len, cfg.hidden)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.num_layers)])
        self.norm = nn.LayerNorm(cfg.hidden)
        self.head = nn.Linear(cfg.hidden, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        x = self.tok_embed(input_ids) + self.pos_embed(pos)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x, attention_mask)
        x = self.norm(x)
        # Mean pooling over non-padded tokens.
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled)  # [B, 3] logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def probs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(input_ids, attention_mask), dim=-1)


def build(vocab_size: int, preset: str | dict[str, int], max_len: int = 256) -> ForkClassifier:
    """Build a model from a named preset or an explicit dict of encoder dims."""
    hparams = PRESETS[preset] if isinstance(preset, str) else preset
    cfg = Config(vocab_size=vocab_size, max_len=max_len, **hparams)
    return ForkClassifier(cfg)


if __name__ == "__main__":
    for name, hp in PRESETS.items():
        m = build(30522, name)
        print(f"{name:6} encoder={hp}  params={m.num_params()/1e6:.2f}M")
