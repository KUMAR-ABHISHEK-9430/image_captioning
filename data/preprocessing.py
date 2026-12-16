"""Karpathy-split COCO -> image index, vocab and padded caption tensors."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import torch

from data.tokenizer import WordTokenizer
from training.config import load_config


def load_karpathy(path):
    with open(path) as f:
        images = json.load(f)["images"]
    out = []
    for im in images:
        split = "train" if im["split"] in ("train", "restval") else im["split"]
        out.append({
            "cocoid": im["cocoid"],
            "path": f"{im['filepath']}/{im['filename']}",
            "split": split,
            "captions": [s["raw"].strip() for s in im["sentences"]],
        })
    out.sort(key=lambda r: (r["split"], r["cocoid"]))
    for i, r in enumerate(out):
        r["idx"] = i
    return out


def drop_cross_split_duplicates(records, root):
    """Remove train images byte-identical to a val/test image (Karpathy split has 2)."""
    def md5(r):
        with open(os.path.join(root, r["path"]), "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    with ThreadPoolExecutor(32) as ex:
        hashes = list(ex.map(md5, records))
    held_out = {h for r, h in zip(records, hashes) if r["split"] != "train"}
    dup = [r["split"] == "train" and h in held_out for r, h in zip(records, hashes)]
    print("dropped train duplicates of val/test:", [r["cocoid"] for r, x in zip(records, dup) if x])
    keep = [r for r, x in zip(records, dup) if not x]
    for i, r in enumerate(keep):
        r["idx"] = i
    return keep


def encode_split(records, tok, max_len):
    img_idx, rows = [], []
    for r in records:
        for c in r["captions"]:
            ids = tok.encode(c, max_len)
            rows.append(ids + [tok.pad_id] * (max_len + 2 - len(ids)))
            img_idx.append(r["idx"])
    return {"img_idx": torch.tensor(img_idx), "tokens": torch.tensor(rows, dtype=torch.int32)}


def main(cfg):
    d = cfg["data"]
    os.makedirs(d["processed_dir"], exist_ok=True)
    records = drop_cross_split_duplicates(load_karpathy(d["karpathy_json"]), d["coco_root"])
    train_caps = [c for r in records if r["split"] == "train" for c in r["captions"]]
    tok = WordTokenizer.build(train_caps, d["min_freq"])
    tok.save(os.path.join(d["processed_dir"], "vocab.json"))
    with open(os.path.join(d["processed_dir"], "images.json"), "w") as f:
        json.dump(records, f)
    for split in ("train", "val", "test"):
        enc = encode_split([r for r in records if r["split"] == split], tok, d["max_len"])
        torch.save(enc, os.path.join(d["processed_dir"], f"captions_{split}.pt"))
        print(split, enc["tokens"].shape)
    print("vocab", len(tok))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    main(load_config(p.parse_args().config))
