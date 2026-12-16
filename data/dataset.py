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
    """(image source, caption) pairs resident on GPU; yields batches with no host I/O.

    source: (N_img, ...) cached ViT features or uint8 pixels, indexed by global image idx.
    group_by_image: captions of the same image are contiguous, so a batch holds ~bs/5 images
    and yields (unique_images, inv, tokens); otherwise (per-caption images, None, tokens).
    """

    def __init__(self, source, caps, batch_size, shuffle, device, group_by_image=False):
        self.src = source
        self.img_idx = caps["img_idx"].to(device)
        self.tokens = caps["tokens"].to(device).long()
        self.bs, self.shuffle, self.group = batch_size, shuffle, group_by_image

    def __len__(self):
        return (len(self.tokens) + self.bs - 1) // self.bs

    def _order(self):
        n, dev = len(self.tokens), self.tokens.device
        if not self.shuffle:
            return torch.arange(n, device=dev)
        if not self.group:
            return torch.randperm(n, device=dev)
        rank = torch.randperm(int(self.img_idx.max()) + 1, device=dev)[self.img_idx]
        return torch.sort(rank * 8 + torch.randint(0, 8, (n,), device=dev)).indices

    def __iter__(self):
        order = self._order()
        for s in range(0, len(order), self.bs):
            i = order[s : s + self.bs]
            if self.group:
                imgs, inv = torch.unique(self.img_idx[i], return_inverse=True)
                yield self.src[imgs], inv, self.tokens[i]
            else:
                yield self.src[self.img_idx[i]], None, self.tokens[i]
