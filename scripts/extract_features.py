"""Cache frozen ViT token features (all 197 tokens, fp16) for every image."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import ImageDataset, load_records  # noqa: E402
from models.vision_encoder import VIT_MEAN, VIT_STD, ViTEncoder  # noqa: E402
from training.config import load_config  # noqa: E402


def cache_paths(cfg):
    e = cfg["encoder"]
    tag = f"{e['name'].split('/')[-1]}_L{e['layer']}_{e['image_size']}"
    return os.path.join(e["cache_dir"], tag + ".npy"), os.path.join(e["cache_dir"], tag + ".json")


@torch.no_grad()
def main(cfg, batch_size, workers):
    torch.backends.cuda.matmul.allow_tf32 = True
    e, d = cfg["encoder"], cfg["data"]
    os.makedirs(e["cache_dir"], exist_ok=True)
    feat_path, meta_path = cache_paths(cfg)
    records = load_records(d["processed_dir"])
    enc = ViTEncoder(e["name"], e["layer"]).cuda()
    n_tok = (e["image_size"] // 16) ** 2 + 1
    out = np.lib.format.open_memmap(feat_path, "w+", np.float16, (len(records), n_tok, enc.dim))
    loader = DataLoader(ImageDataset(records, d["coco_root"], e["image_size"]), batch_size=batch_size,
                        num_workers=workers, pin_memory=True, persistent_workers=False, prefetch_factor=4)
    mean = torch.tensor(VIT_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(VIT_STD, device="cuda").view(1, 3, 1, 1)
    t0 = time.time()
    for k, (idx, img) in enumerate(loader):
        x = (img.cuda(non_blocking=True).float() / 255 - mean) / std
        with torch.autocast("cuda", torch.bfloat16):
            f = enc(x)
        out[idx.numpy()] = f.half().cpu().numpy()
        if k % 50 == 0:
            print(f"{(k + 1) * batch_size}/{len(records)}  {time.time() - t0:.0f}s", flush=True)
    out.flush()
    meta = {"model": e["name"], "layer": e["layer"], "image_size": e["image_size"], "resize": "squash_bicubic_draft",
            "normalize": [VIT_MEAN, VIT_STD], "amp": "bf16", "shape": list(out.shape), "n_images": len(records)}
    json.dump(meta, open(meta_path, "w"), indent=1)
    print("done", out.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(load_config(a.config), a.batch_size, a.workers)
