import math

import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadAttention(nn.Module):
    """Self-attention when kv is None, cross-attention otherwise.

    q: (B, T, d), kv: (B, N, d) -> (B, T, d); weights: (B, H, T, N).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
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
