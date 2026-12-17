import torch
from torch import nn


class AdditiveAttention(nn.Module):
    """Bahdanau attention: score_i = w^T tanh(W_h h + W_v v_i). Returns context (B, d), alpha (B, N)."""

    def __init__(self, d_model, d_attn):
        super().__init__()
        self.wh = nn.Linear(d_model, d_attn)
        self.wv = nn.Linear(d_model, d_attn)
        self.w = nn.Linear(d_attn, 1)

    def forward(self, h, memory, memory_proj):
        alpha = self.w(torch.tanh(memory_proj + self.wh(h)[:, None])).squeeze(-1).softmax(-1)
        return (alpha[..., None] * memory).sum(1), alpha


class LSTMDecoder(nn.Module):
    """Show-Attend-Tell style decoder; same interface as TransformerDecoder.

    tokens (B, T) + memory (B, N, d) -> logits (B, T, vocab).
    """

    def __init__(self, vocab_size, d_model=512, dropout=0.3, pad_id=0, d_attn=512):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.attn = AdditiveAttention(d_model, d_attn)
        self.init_h = nn.Linear(d_model, d_model)
        self.init_c = nn.Linear(d_model, d_model)
        self.cell = nn.LSTMCell(2 * d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * d_model, vocab_size)

    def forward(self, tokens, memory, need_weights=False):
        mean = memory.mean(1)
        h, c = torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))
        mem_proj = self.attn.wv(memory)  # computed once, reused every step
        emb = self.drop(self.tok(tokens))
        logits, alphas = [], []
        for t in range(tokens.shape[1]):
            ctx, alpha = self.attn(h, memory, mem_proj)
            h, c = self.cell(torch.cat([emb[:, t], ctx], -1), (h, c))
            logits.append(self.out(self.drop(torch.cat([h, ctx], -1))))
            alphas.append(alpha)
        logits = torch.stack(logits, 1)
        if need_weights:
            return logits, [torch.stack(alphas, 1)[:, None]]  # (B, 1, T, N) like one attention head
        return logits
