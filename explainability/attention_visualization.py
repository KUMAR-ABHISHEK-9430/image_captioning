"""python -m explainability.attention_visualization --run RUN --cocoids 1 2 3 --out figs/"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from data.dataset import load_records  # noqa: E402
from explainability.common import Explainer  # noqa: E402
from explainability.gradient_attribution import grad_x_input  # noqa: E402
from explainability.occlusion import occlusion_map  # noqa: E402


def upsample(m, size):
    m = m.float()
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return F.interpolate(m[None, None], size=size, mode="bilinear", align_corners=False)[0, 0].cpu()


def figure(ex, path, out_png, max_words=6):
    px = ex.image(path)
    feats = ex.features(px)
    ids, words = ex.caption(feats)
    att = ex.cross_attention(feats, ids)  # (L, H, T+1, N); query t predicts word t
    att = att.mean(1)  # average heads
    pos = ex.content_positions(words)[:max_words]
    size = px.shape[-2:]
    img = px[0].permute(1, 2, 0).cpu()
    fig, ax = plt.subplots(3, len(pos) + 1, figsize=(2.4 * (len(pos) + 1), 7.4))
    for r, name in enumerate(["attention (last layer)", "occlusion", "grad x input"]):
        ax[r, 0].imshow(img)
        ax[r, 0].set_title(name if r else " ".join(words), fontsize=8)
        ax[r, 0].axis("off")
    info = {"caption": " ".join(words), "words": {}}
    for j, t in enumerate(pos, 1):
        maps = [ex.patch_map(att[-1, t]), occlusion_map(ex, px, ids, t)[0].clamp(min=0),
                ex.patch_map(grad_x_input(ex, feats, ids, t))]
        for r, m in enumerate(maps):
            ax[r, j].imshow(img)
            ax[r, j].imshow(upsample(m, size), cmap="jet", alpha=0.5)
            ax[r, j].set_title(words[t], fontsize=9)
            ax[r, j].axis("off")
        if ex.has_cls:
            info["words"][words[t]] = {"cls_attention_mass": round(att[-1, t, 0].item(), 3)}
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close(fig)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--cocoids", type=int, nargs="*")
    p.add_argument("--n", type=int, default=8, help="first n val images if no cocoids")
    p.add_argument("--out", default="figures/attribution")
    a = p.parse_args()
    ex = Explainer(a.run)
    recs = [r for r in load_records(ex.cfg["data"]["processed_dir"]) if r["split"] == "val"]
    recs = [r for r in recs if r["cocoid"] in set(a.cocoids)] if a.cocoids else recs[: a.n]
    os.makedirs(a.out, exist_ok=True)
    meta = {}
    for r in recs:
        path = os.path.join(ex.cfg["data"]["coco_root"], r["path"])
        meta[r["cocoid"]] = figure(ex, path, os.path.join(a.out, f"{r['cocoid']}.png"))
        meta[r["cocoid"]]["refs"] = r["captions"]
        print(r["cocoid"], meta[r["cocoid"]]["caption"], flush=True)
    json.dump(meta, open(os.path.join(a.out, "captions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
