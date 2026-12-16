"""python -m evaluation.generate --run $WORK_DIR/runs/baseline --split val [--no-spice] [--clip]"""
import argparse
import json
import os

import torch

from data.dataset import load_records
from data.tokenizer import WordTokenizer
from evaluation.metrics import clip_score, coco_metrics
from models.caption_model import CaptionModel
from training import checkpoint
from training.config import load_config
from training.train import load_features


@torch.no_grad()
def generate_split(model, tok, feats, idxs, max_len, bs=1000):
    model.eval()
    out = []
    for s in range(0, len(idxs), bs):
        with torch.autocast("cuda", torch.bfloat16):
            ids = model.generate(feats[idxs[s : s + bs]], tok.start_id, tok.end_id, max_len)
        out += [tok.decode(x) for x in ids]
    return out


def build_model(cfg, vocab_size, d_vis, pad_id):
    mc = cfg["model"]
    return CaptionModel(vocab_size, cfg["data"]["max_len"] + 2, d_vis, None, mc["d_model"], mc["n_layers"],
                        mc["n_heads"], mc["d_ff"], 0.0, pad_id, mc["tie_embeddings"], mc.get("visual_tokens", "all"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--no-spice", action="store_true")
    p.add_argument("--clip", action="store_true")
    a = p.parse_args()
    cfg = load_config(os.path.join(a.run, "config.yaml"))
    tok = WordTokenizer.load(os.path.join(a.run, "vocab.json"))
    recs = [r for r in load_records(cfg["data"]["processed_dir"]) if r["split"] == a.split]
    feats = load_features(cfg, "cuda", [r["idx"] for r in recs])
    model = build_model(cfg, len(tok), feats.shape[-1], tok.pad_id).cuda()
    state = checkpoint.load(os.path.join(a.run, a.ckpt), model)
    idxs = torch.arange(len(recs), device="cuda")
    caps = generate_split(model, tok, feats, idxs, cfg["eval"]["max_gen_len"])
    preds = {r["cocoid"]: c for r, c in zip(recs, caps)}
    refs = {r["cocoid"]: r["captions"] for r in recs}
    res = coco_metrics(preds, refs, spice=not a.no_spice)
    if a.clip:
        del feats
        torch.cuda.empty_cache()
        paths = {r["cocoid"]: os.path.join(cfg["data"]["coco_root"], r["path"]) for r in recs}
        res["CLIPScore"] = clip_score(preds, paths)
    res.update(split=a.split, ckpt=a.ckpt, epoch=state.get("epoch"), n=len(preds),
               vocab_used=len({w for c in caps for w in c.split()}), mean_len=sum(len(c.split()) for c in caps) / len(caps))
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(a.run, f"metrics_{a.split}.json"), "w"), indent=1)
    json.dump({str(k): v for k, v in preds.items()}, open(os.path.join(a.run, f"captions_{a.split}.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
