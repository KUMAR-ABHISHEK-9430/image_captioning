"""Dataset statistics and leakage checks -> JSON report."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import load_records  # noqa: E402
from data.tokenizer import WordTokenizer, normalize  # noqa: E402
from training.config import load_config  # noqa: E402


def pct(a, qs=(50, 90, 95, 99, 100)):
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


def img_info(path):
    with open(path, "rb") as f:
        b = f.read()
    with Image.open(path) as im:
        return hashlib.md5(b).hexdigest(), im.size, im.mode


def main(cfg, out):
    d = cfg["data"]
    recs = load_records(d["processed_dir"])
    tok = WordTokenizer.load(os.path.join(d["processed_dir"], "vocab.json"))
    rep = {"splits": {}}
    for s in ("train", "val", "test"):
        rs = [r for r in recs if r["split"] == s]
        caps = [c for r in rs for c in r["captions"]]
        lens = np.array([len(normalize(c)) for c in caps])
        words = [w for c in caps for w in normalize(c)]
        norm = [" ".join(normalize(c)) for c in caps]
        rep["splits"][s] = {
            "images": len(rs), "captions": len(caps),
            "captions_per_image": dict(Counter(len(r["captions"]) for r in rs)),
            "caption_len": pct(lens), "mean_len": float(lens.mean()),
            "truncated_frac": float((lens > d["max_len"]).mean()),
            "unk_token_rate": float(np.mean([w not in tok.stoi for w in words])),
            "dup_within_image": sum(len(r["captions"]) - len({" ".join(normalize(c)) for c in r["captions"]}) for r in rs),
            "unique_caption_frac": len(set(norm)) / len(norm),
            "top_captions": Counter(norm).most_common(5),
        }
    train_counts = Counter(w for r in recs if r["split"] == "train" for c in r["captions"] for w in normalize(c))
    rep["vocab"] = {"raw_types": len(train_counts), "kept": len(tok), "min_freq": d["min_freq"],
                    "singletons": sum(1 for n in train_counts.values() if n == 1),
                    "token_coverage_train": sum(n for w, n in train_counts.items() if w in tok.stoi) / sum(train_counts.values()),
                    "top20": train_counts.most_common(20)}

    with ThreadPoolExecutor(32) as ex:
        info = list(ex.map(lambda r: img_info(os.path.join(d["coco_root"], r["path"])), recs))
    sizes = np.array([i[1] for i in info])
    rep["images"] = {"width": pct(sizes[:, 0], (0, 50, 100)), "height": pct(sizes[:, 1], (0, 50, 100)),
                     "aspect": pct(sizes[:, 0] / sizes[:, 1], (1, 50, 99)), "modes": dict(Counter(i[2] for i in info))}
    by_split = {s: {} for s in ("train", "val", "test")}
    for r, i in zip(recs, info):
        by_split[r["split"]].setdefault(i[0], []).append(r["cocoid"])
    ids = {s: {r["cocoid"] for r in recs if r["split"] == s} for s in by_split}
    rep["leakage"] = {
        "cocoid_overlap": {f"{a}-{b}": len(ids[a] & ids[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]},
        "identical_file_overlap": {f"{a}-{b}": len(by_split[a].keys() & by_split[b].keys())
                                   for a, b in [("train", "val"), ("train", "test"), ("val", "test")]},
        "identical_files_within_train": sum(len(v) - 1 for v in by_split["train"].values()),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--out", default="docs_local/data_report.json")
    a = p.parse_args()
    main(load_config(a.config), a.out)
