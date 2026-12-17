"""Deletion test: grey out patches in each method's ranked order; faster probability drop = more faithful.

python -m explainability.faithfulness --run RUN --n 200
"""
import argparse
import json
import os

import numpy as np
import torch

from data.dataset import load_records
from explainability.common import Explainer
from explainability.gradient_attribution import grad_x_input
from explainability.occlusion import patch_occlusion_scores

FRACTIONS = np.linspace(0, 0.5, 11)  # delete up to half of the patches


def delete_curve(ex, pixels, ids, t, order, patch=16, fill=127):
    g = pixels.shape[-1] // patch
    variants = []
    for f in FRACTIONS:
        v = pixels.clone()
        for k in order[: int(round(f * g * g))].tolist():
            y, x = divmod(k, g)
            v[0, :, y * patch : (y + 1) * patch, x * patch : (x + 1) * patch] = fill
        variants.append(v)
    p = ex.word_prob(ex.features(torch.cat(variants)), ids, t)
    return (p / p[0].clamp(min=1e-8)).cpu().numpy()  # relative to the unoccluded probability


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ex = Explainer(a.run)
    g = torch.Generator().manual_seed(a.seed)
    recs = [r for r in load_records(ex.cfg["data"]["processed_dir"]) if r["split"] == "val"][: a.n]
    curves = {m: [] for m in ("attention", "occlusion", "grad_x_input", "random")}
    for i, r in enumerate(recs):
        px = ex.image(os.path.join(ex.cfg["data"]["coco_root"], r["path"]))
        feats = ex.features(px)
        ids, words = ex.caption(feats)
        pos = ex.content_positions(words)
        if not pos:
            continue
        t = pos[0]  # first content word, usually the main object
        att = ex.cross_attention(feats, ids)[-1].mean(0)[t]
        scores = {
            "attention": ex.patch_map(att).flatten(),
            "occlusion": patch_occlusion_scores(ex, px, ids, t),
            "grad_x_input": ex.patch_map(grad_x_input(ex, feats, ids, t)).flatten(),
            "random": torch.rand(196, generator=g).to(px.device),
        }
        for m, s in scores.items():
            curves[m].append(delete_curve(ex, px, ids, t, s.argsort(descending=True)))
        if i % 25 == 0:
            print(i, words[t], {m: round(float(np.mean([c[-1] for c in v])), 3) for m, v in curves.items()}, flush=True)
    res = {m: {"mean_curve": np.mean(v, 0).round(4).tolist(), "auc": float(np.trapezoid(np.mean(v, 0), FRACTIONS)),
               "n": len(v)} for m, v in curves.items()}
    res["fractions"] = FRACTIONS.tolist()
    print(json.dumps({m: (v["auc"] if isinstance(v, dict) else None) for m, v in res.items()}, indent=1))
    json.dump(res, open(os.path.join(a.run, "faithfulness.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
