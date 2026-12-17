import torch
from torch import nn

from models.lstm_decoder import LSTMDecoder
from models.projection import VisualProjection
from models.transformer_decoder import TransformerDecoder


class CaptionModel(nn.Module):
    """Image (or cached ViT features) -> caption logits.

    encoder=None means inputs are precomputed features (B, N, d_vis).
    """

    def __init__(self, vocab_size, max_len, d_vis=768, encoder=None, d_model=512, n_layers=4,
                 n_heads=8, d_ff=2048, dropout=0.1, pad_id=0, tie_embeddings=False, visual_tokens="all",
                 decoder="transformer", pos_encoding="learned"):
        super().__init__()
        self.encoder = encoder
        self.visual_tokens = visual_tokens
        self.proj = VisualProjection(d_vis, d_model, dropout)
        if decoder == "lstm":
            self.decoder = LSTMDecoder(vocab_size, d_model, dropout, pad_id)
        else:
            self.decoder = TransformerDecoder(vocab_size, max_len, d_model, n_layers, n_heads, d_ff,
                                              dropout, pad_id, tie_embeddings, pos_encoding)

    def encode(self, x, inv=None):
        """(B, 3, H, W) or (B, 197, d_vis) -> visual memory (B, N, d_model).

        inv maps each caption to its image row, so each image is encoded once.
        """
        v = self.encoder(x) if self.encoder is not None else x
        v = v if inv is None else v[inv]
        v = {"all": v, "patches": v[:, 1:], "cls": v[:, :1]}[self.visual_tokens]
        return self.proj(v.float() if v.dtype == torch.float16 else v)

    def forward(self, x, tokens, inv=None, need_weights=False):
        return self.decoder(tokens, self.encode(x, inv), need_weights)

    @torch.no_grad()
    def generate(self, x, start_id, end_id, max_len):
        """Greedy decoding -> (B, <=max_len) token ids, without START."""
        memory = self.encode(x)
        b = memory.shape[0]
        seq = torch.full((b, 1), start_id, dtype=torch.long, device=memory.device)
        done = torch.zeros(b, dtype=torch.bool, device=memory.device)
        for _ in range(max_len):
            nxt = self.decoder(seq, memory)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, end_id)
            seq = torch.cat([seq, nxt[:, None]], 1)
            done |= nxt == end_id
            if done.all():
                break
        return seq[:, 1:]

    @torch.no_grad()
    def beam_search(self, x, start_id, end_id, max_len, beam=3, length_penalty=0.0):
        """Beam search per image -> (B, <=max_len) best sequences without START.

        Score = sum log p / len^length_penalty; finished beams keep their score.
        """
        memory = self.encode(x)
        b, n, d = memory.shape
        mem = memory.repeat_interleave(beam, 0)
        seq = torch.full((b * beam, 1), start_id, dtype=torch.long, device=memory.device)
        score = torch.zeros(b, beam, device=memory.device)
        score[:, 1:] = float("-inf")  # all beams start identical; keep one
        done = torch.zeros(b * beam, dtype=torch.bool, device=memory.device)
        for _ in range(max_len):
            logp = self.decoder(seq, mem)[:, -1].float().log_softmax(-1)
            v = logp.shape[-1]
            logp[done] = float("-inf")
            logp[done, end_id] = 0.0  # finished beams only extend with END at no cost
            cand = (score.view(-1, 1) + logp).view(b, beam * v)
            score, idx = cand.topk(beam, -1)
            src = (idx // v) + torch.arange(b, device=idx.device)[:, None] * beam
            tok = (idx % v).view(-1)
            seq = torch.cat([seq[src.view(-1)], tok[:, None]], 1)
            done = done[src.view(-1)] | (tok == end_id)
            if done.all():
                break
        lengths = ((seq[:, 1:] != end_id).cumsum(1) == torch.arange(1, seq.shape[1], device=seq.device)).sum(1)
        final = score.view(-1) / (lengths.clamp(min=1).float() ** length_penalty)
        best = final.view(b, beam).argmax(-1) + torch.arange(b, device=seq.device) * beam
        return seq[best, 1:]
