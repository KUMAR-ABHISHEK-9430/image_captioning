import torch
from torch import nn

from models.attention import MultiHeadAttention


class DecoderLayer(nn.Module):
    """Pre-LN block: masked self-attn -> cross-attn over image -> FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout, rope=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, rope=rope)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, need_weights=False):
        h, _ = self.self_attn(self.n1(x), causal=True)
        x = x + self.drop(h)
        h, cross_w = self.cross_attn(self.n2(x), memory, need_weights=need_weights)
        x = x + self.drop(h)
        x = x + self.drop(self.ff(self.n3(x)))
        return x, cross_w


class TransformerDecoder(nn.Module):
    """tokens (B, T) + memory (B, N, d) -> logits (B, T, vocab)."""

    def __init__(self, vocab_size, max_len, d_model=512, n_layers=4, n_heads=8, d_ff=2048,
                 dropout=0.1, pad_id=0, tie_embeddings=False, pos_encoding="learned"):
        super().__init__()
        assert pos_encoding in ("learned", "rope")
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model) if pos_encoding == "learned" else None
        rope = pos_encoding == "rope"
        self.layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout, rope) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.out.weight = self.tok.weight
        self.scale = d_model ** 0.5
        nn.init.normal_(self.tok.weight, std=d_model ** -0.5)  # keeps tied logits O(1)
        with torch.no_grad():
            self.tok.weight[pad_id].zero_()

    def forward(self, tokens, memory, need_weights=False):
        x = self.tok(tokens) * self.scale
        if self.pos is not None:
            x = x + self.pos(torch.arange(tokens.shape[1], device=tokens.device))
        x = self.drop(x)
        weights = []
        for layer in self.layers:
            x, w = layer(x, memory, need_weights)
            weights.append(w)
        logits = self.out(self.norm(x))
        return (logits, weights) if need_weights else logits
