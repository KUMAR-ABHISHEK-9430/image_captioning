"""Sanity check: the full model must memorize a few images. Loss should approach ~0."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import load_records  # noqa: E402
from data.tokenizer import WordTokenizer  # noqa: E402
from models.caption_model import CaptionModel  # noqa: E402
from scripts.extract_features import cache_paths  # noqa: E402
from training.config import load_config  # noqa: E402
from training.losses import caption_loss  # noqa: E402


def main(cfg, n_images, steps):
    torch.manual_seed(0)
    d = cfg["data"]
    tok = WordTokenizer.load(os.path.join(d["processed_dir"], "vocab.json"))
    recs = [r for r in load_records(d["processed_dir"]) if r["split"] == "train"][:n_images]
    feats = torch.from_numpy(np.load(cache_paths(cfg)[0], mmap_mode="r")[[r["idx"] for r in recs]]).cuda()
    # one caption per image, so memorization is well-defined
    toks = torch.tensor([tok.encode(r["captions"][0], d["max_len"]) + [0] * (d["max_len"] + 2 - len(tok.encode(r["captions"][0], d["max_len"])))
                         for r in recs]).cuda()
    m = CaptionModel(len(tok), d["max_len"] + 2, 768, dropout=0.0, tie_embeddings=cfg["model"]["tie_embeddings"]).cuda()
    opt = torch.optim.AdamW(m.parameters(), 3e-4)
    for s in range(steps):
        with torch.autocast("cuda", torch.bfloat16):
            loss = caption_loss(m(feats, toks[:, :-1]), toks[:, 1:], tok.pad_id)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 50 == 0 or s == steps - 1:
            print(f"step {s} loss {loss.item():.4f}", flush=True)
    m.eval()
    out = m.generate(feats, tok.start_id, tok.end_id, d["max_len"] + 2)
    exact = sum(tok.decode(o) == tok.decode(t[1:]) for o, t in zip(out, toks))
    print(f"exact greedy reproduction: {exact}/{n_images}")
    for o, t in list(zip(out, toks))[:3]:
        print("  ref:", tok.decode(t[1:]), "\n  gen:", tok.decode(o))
    # image dependence: swap images, captions should follow the image
    out_shuf = m.generate(feats.roll(1, 0), tok.start_id, tok.end_id, d["max_len"] + 2)
    follows = sum(tok.decode(a) == tok.decode(b) for a, b in zip(out_shuf, out.roll(1, 0)))
    print(f"captions follow the image after shuffling: {follows}/{n_images}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--n-images", type=int, default=64)
    p.add_argument("--steps", type=int, default=400)
    a = p.parse_args()
    main(load_config(a.config), a.n_images, a.steps)
