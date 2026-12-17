"""python -m training.train --config configs/baseline.yaml [--set train.epochs=1 ...]"""
import argparse
import json
import os
import shutil

import numpy as np
import torch
import yaml

from data.dataset import GPUCaptionBatches, load_records, subset_by_images
from data.tokenizer import WordTokenizer
from models.caption_model import CaptionModel
from models.vision_encoder import ViTEncoder
from scripts.extract_features import cache_paths, pixel_cache_path
from training.config import load_config
from training.trainer import Trainer, seed_everything


def parse_sets(items):
    out = {}
    for it in items or []:
        key, val = it.split("=", 1)
        d = out
        *path, last = key.split(".")
        for k in path:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    return out


def load_features(cfg, device, idxs=None):
    """Cached features -> GPU. With idxs, only those rows (in that order)."""
    path, meta = cache_paths(cfg)
    m = json.load(open(meta))
    assert m["model"] == cfg["encoder"]["name"] and m["layer"] == cfg["encoder"]["layer"], "stale feature cache"
    arr = np.load(path, mmap_mode="r")
    if idxs is not None:
        return torch.from_numpy(arr[np.asarray(idxs)]).to(device)
    feats = torch.empty(arr.shape, dtype=torch.float16, device=device)
    step = 8192
    for s in range(0, len(arr), step):  # chunked host->device copy, avoids a 37 GB host tensor
        feats[s : s + step] = torch.from_numpy(np.ascontiguousarray(arr[s : s + step])).to(device)
    return feats


def load_pixels(cfg, device, idxs=None):
    """Resized uint8 images (N, 3, S, S) -> GPU; used when the encoder is trained."""
    arr = np.load(pixel_cache_path(cfg), mmap_mode="r")
    if idxs is not None:
        return torch.from_numpy(arr[np.asarray(idxs)]).to(device)
    out = torch.empty(arr.shape, dtype=torch.uint8, device=device)
    for s in range(0, len(arr), 8192):
        out[s : s + 8192] = torch.from_numpy(np.ascontiguousarray(arr[s : s + 8192])).to(device)
    return out


def build_model(cfg, vocab_size, pad_id, d_vis=768, dropout=None):
    e, mc = cfg["encoder"], cfg["model"]
    enc = None
    if not e["freeze"]:
        enc = ViTEncoder(e["name"], e["layer"], freeze=True)
        enc.unfreeze_last(e["unfreeze_last"])
    return CaptionModel(vocab_size, cfg["data"]["max_len"] + 2, d_vis, enc, mc["d_model"], mc["n_layers"],
                        mc["n_heads"], mc["d_ff"], mc["dropout"] if dropout is None else dropout, pad_id,
                        mc["tie_embeddings"], mc.get("visual_tokens", "all"), mc.get("decoder", "transformer"),
                        mc.get("pos_encoding", "learned"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--set", nargs="*")
    a = p.parse_args()
    cfg = load_config(a.config, parse_sets(a.set))
    seed_everything(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    d, t = cfg["data"], cfg["train"]
    os.makedirs(t["out_dir"], exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(t["out_dir"], "config.yaml"), "w"))

    tok = WordTokenizer.load(os.path.join(d["processed_dir"], "vocab.json"))
    shutil.copy(os.path.join(d["processed_dir"], "vocab.json"), t["out_dir"])
    records = load_records(d["processed_dir"])
    trains_encoder = not cfg["encoder"]["freeze"]
    source = load_pixels(cfg, dev) if trains_encoder else load_features(cfg, dev)
    train_caps = torch.load(os.path.join(d["processed_dir"], "captions_train.pt"))
    train_caps = subset_by_images(train_caps, t.get("train_fraction", 1.0), cfg["seed"])
    val_caps = torch.load(os.path.join(d["processed_dir"], "captions_val.pt"))
    val_recs = [r for r in records if r["split"] == "val"]
    val_refs = {r["idx"]: r["captions"] for r in val_recs}
    val_src = source[torch.tensor([r["idx"] for r in val_recs], device=dev)]
    print(f"train captions {len(train_caps['tokens'])}, images {train_caps['img_idx'].unique().numel()}, "
          f"vocab {len(tok)}, source {tuple(source.shape)} {source.dtype}", flush=True)

    d_vis = 768 if trains_encoder else source.shape[-1]
    model = build_model(cfg, len(tok), tok.pad_id, d_vis).to(dev)
    print(f"trainable params {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M", flush=True)
    group = t.get("group_by_image", False)
    trainer = Trainer(model, tok, GPUCaptionBatches(source, train_caps, t["batch_size"], True, dev, group),
                      GPUCaptionBatches(source, val_caps, 1000 if trains_encoder else 1024, False, dev, group),
                      val_src, val_refs, cfg)
    trainer.fit()


if __name__ == "__main__":
    main()
