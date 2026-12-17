import os

import torch

from data.dataset import load_image
from data.tokenizer import WordTokenizer
from scripts.extract_features import build_encoder
from training import checkpoint
from training.config import load_config
from training.train import build_model

STOPWORDS = set("a an the of on in with and is are to at for by near next its it his her their some two three "
                "while that this there from up down into over under".split())


class Explainer:
    """Frozen-encoder caption model + online encoder, so pixels can be perturbed."""

    def __init__(self, run_dir, device="cuda"):
        self.cfg = load_config(os.path.join(run_dir, "config.yaml"))
        assert self.cfg["encoder"]["freeze"], "explainability tools expect a frozen-encoder run"
        self.tok = WordTokenizer.load(os.path.join(run_dir, "vocab.json"))
        self.enc = build_encoder(self.cfg["encoder"]).to(device).eval()
        d_vis = self.enc.dim
        self.model = build_model(self.cfg, len(self.tok), self.tok.pad_id, d_vis, dropout=0.0).to(device).eval()
        checkpoint.load(os.path.join(run_dir, "best.pt"), self.model)
        self.dev = device
        self.has_cls = self.model.visual_tokens == "all" and not self.cfg["encoder"]["name"].startswith("resnet")

    def image(self, path):
        return load_image(path, self.cfg["encoder"]["image_size"])[None].to(self.dev)

    @torch.no_grad()
    def features(self, pixels, bs=256):
        out = []
        for s in range(0, len(pixels), bs):
            with torch.autocast("cuda", torch.bfloat16):
                out.append(self.enc(pixels[s : s + bs]).float())
        return torch.cat(out)

    @torch.no_grad()
    def caption(self, feats):
        """feats (1, N, d) -> token ids (without START/END) and words."""
        ids = self.model.generate(feats, self.tok.start_id, self.tok.end_id, self.cfg["eval"]["max_gen_len"])[0]
        ids = ids[: (ids == self.tok.end_id).nonzero()[0, 0]] if (ids == self.tok.end_id).any() else ids
        return ids, [self.tok.itos[i] for i in ids]

    def prefix(self, ids):
        return torch.cat([torch.tensor([self.tok.start_id], device=self.dev), ids])[None]

    @torch.no_grad()
    def cross_attention(self, feats, ids):
        """Cross-attention per generated word: (layers, heads, T, N)."""
        _, w = self.model(feats, self.prefix(ids), need_weights=True)
        return torch.stack([x[0] for x in w])

    @torch.no_grad()
    def word_prob(self, feats, ids, t):
        """P(word t | image, words < t) for every image row in feats (B, N, d)."""
        pre = self.prefix(ids[:t]).expand(len(feats), -1)
        logits = self.model(feats, pre)[:, -1].float()
        return logits.softmax(-1)[:, ids[t]]

    def content_positions(self, words):
        return [t for t, w in enumerate(words) if w not in STOPWORDS]

    def patch_map(self, scores):
        """Per-token scores (..., N) -> (..., g, g) over image patches (drops CLS)."""
        if self.has_cls:
            scores = scores[..., 1:]
        g = int(scores.shape[-1] ** 0.5)
        return scores.reshape(*scores.shape[:-1], g, g)
