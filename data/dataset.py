import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_image(path, size=224):
    """JPEG -> uint8 (3, size, size). Squash-resize, no crop, so no captioned object is cut off."""
    with Image.open(path) as im:
        im.draft("RGB", (size, size))  # fast DCT downscale, never below `size`
        im = im.convert("RGB").resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


class ImageDataset(Dataset):
    def __init__(self, records, root, size=224):
        self.records, self.root, self.size = records, root, size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        return r["idx"], load_image(os.path.join(self.root, r["path"]), self.size)


def load_records(processed_dir):
    with open(os.path.join(processed_dir, "images.json")) as f:
        return json.load(f)


def subset_by_images(caps, fraction, seed):
    """Keep a random fraction of *images* (with all their captions)."""
    if fraction >= 1.0:
        return caps
    imgs = caps["img_idx"].unique()
    g = torch.Generator().manual_seed(seed)
    keep = imgs[torch.randperm(len(imgs), generator=g)[: int(round(fraction * len(imgs)))]]
    m = torch.isin(caps["img_idx"], keep)
    return {k: v[m] for k, v in caps.items()}


class GPUCaptionBatches:
    """All (feature, caption) pairs resident on GPU; yields shuffled batches with no host I/O.

    feats: (N_img, 197, d) fp16 on device, indexed by global image idx.
    """

    def __init__(self, feats, caps, batch_size, shuffle, device):
        self.feats = feats
        self.img_idx = caps["img_idx"].to(device)
        self.tokens = caps["tokens"].to(device).long()
        self.bs, self.shuffle = batch_size, shuffle

    def __len__(self):
        return (len(self.tokens) + self.bs - 1) // self.bs

    def __iter__(self):
        n = len(self.tokens)
        order = torch.randperm(n, device=self.tokens.device) if self.shuffle else torch.arange(n, device=self.tokens.device)
        for s in range(0, n, self.bs):
            i = order[s : s + self.bs]
            yield self.feats[self.img_idx[i]], self.tokens[i]
