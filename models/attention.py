import math

import torch
import torch.nn.functional as F
from torch import nn


def rope_cache(t, dk, device, base=10000.0):
    """cos/sin tables (t, dk) for rotary embeddings; pairs (i, i + dk/2) rotate by angle pos * base^(-2i/dk)."""
    inv = base ** (-torch.arange(0, dk, 2, device=device).float() / dk)
    ang = torch.arange(t, device=device).float()[:, None] * inv[None]
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x (B, H, T, dk): rotate each (x1, x2) half-pair by its position angle."""
    x1, x2 = x.chunk(2, -1)
    return x * cos.to(x.dtype) + torch.cat([-x2, x1], -1) * sin.to(x.dtype)


class MultiHeadAttention(nn.Module):
    """Self-attention when kv is None, cross-attention otherwise.

    q: (B, T, d), kv: (B, N, d) -> (B, T, d); weights: (B, H, T, N).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, rope: bool = False):
        super().__init__()
        self.rope = rope
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.p = dropout

    def _split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.h, self.dk).transpose(1, 2)

    def forward(self, q, kv=None, causal=False, need_weights=False):
        kv = q if kv is None else kv
        Q, K, V = self._split(self.wq(q)), self._split(self.wk(kv)), self._split(self.wv(kv))
        if self.rope:  # self-attention only: q and k share the text position axis
            cos, sin = rope_cache(Q.shape[2], self.dk, q.device)
            Q, K = apply_rope(Q, cos, sin), apply_rope(K, cos, sin)
        p = self.p if self.training else 0.0
        if need_weights:
            scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dk)
            if causal:
                t, n = scores.shape[-2:]
                mask = torch.ones(t, n, dtype=torch.bool, device=q.device).triu(1)
                scores = scores.masked_fill(mask, float("-inf"))
            attn = scores.softmax(-1)
            out = F.dropout(attn, p) @ V
        else:
            attn = None
            out = F.scaled_dot_product_attention(Q, K, V, dropout_p=p, is_causal=causal)
        b, _, t, _ = out.shape
        return self.wo(out.transpose(1, 2).reshape(b, t, -1)), attn
