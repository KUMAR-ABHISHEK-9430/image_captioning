"""Structured error analysis: CHAIR hallucination, omissions, repetition, genericity + example dumps.

python -m evaluation.error_analysis --run RUN [--captions captions_val.json] --instances instances_val2014.json
"""
import argparse
import json
import os
from collections import Counter, defaultdict

from data.dataset import load_records
from data.tokenizer import normalize
from evaluation.coco_objects import mentioned_objects
from training.config import load_config

STOP = {"a", "an", "the", "of", "on", "in", "with", "and", "is", "are", "to", "at", "it", "its"}


def load_instances(path):
    with open(path) as f:
        d = json.load(f)
    names = {c["id"]: c["name"] for c in d["categories"]}
    gt = defaultdict(set)
    for a in d["annotations"]:
        gt[a["image_id"]].add(names[a["category_id"]])
    return gt


def analyze(preds, refs, gt, min_ref_votes=3):
    """preds: cocoid -> caption, refs: cocoid -> [captions], gt: cocoid -> set of COCO classes."""
    n_mentions = n_halluc = caps_halluc = n_salient = n_omitted = n_repeat = 0
    examples = defaultdict(list)
    counts = Counter(preds.values())
    for cid, cap in preds.items():
        words = normalize(cap)
        objs = mentioned_objects(words)
        ref_objs = [mentioned_objects(normalize(r)) for r in refs[cid]]
        truth = gt.get(cid, set()) | set().union(*ref_objs)  # annotated or mentioned by a human
        hall = objs - truth
        n_mentions += len(objs)
        n_halluc += len(hall)
        caps_halluc += bool(hall)
        votes = Counter(o for ro in ref_objs for o in ro)
        salient = {o for o, v in votes.items() if v >= min_ref_votes}
        missed = salient - objs
        n_salient += len(salient)
        n_omitted += len(missed)
        content = [w for w in words if w not in STOP]
        rep = len(content) != len(set(content))
        n_repeat += rep
        row = {"cocoid": cid, "caption": cap, "ref": refs[cid][0]}
        if hall:
            examples["hallucinated_object"].append({**row, "objects": sorted(hall), "gt": sorted(gt.get(cid, []))})
        if missed:
            examples["missed_salient_object"].append({**row, "objects": sorted(missed)})
        if rep:
            examples["repetition"].append(row)
        if counts[cap] >= 10:
            examples["generic_caption"].append(row)
    n = len(preds)
    summary = {
        "CHAIR_i": n_halluc / max(1, n_mentions), "CHAIR_s": caps_halluc / n,
        "omission_rate": n_omitted / max(1, n_salient), "repetition_rate": n_repeat / n,
        "unique_caption_frac": len(counts) / n, "captions_shared_by_10plus_images": sum(c for c in counts.values() if c >= 10) / n,
        "top_hallucinated": Counter(o for e in examples["hallucinated_object"] for o in e["objects"]).most_common(10),
        "top_missed": Counter(o for e in examples["missed_salient_object"] for o in e["objects"]).most_common(10),
        "most_common_captions": counts.most_common(5),
    }
    return summary, examples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--captions", default="captions_val.json")
    p.add_argument("--instances", default="$COCO_ROOT/annotations/instances_val2014.json")
    a = p.parse_args()
    cfg = load_config(os.path.join(a.run, "config.yaml"))
    preds = {int(k): v for k, v in json.load(open(os.path.join(a.run, a.captions))).items()}
    recs = {r["cocoid"]: r for r in load_records(cfg["data"]["processed_dir"])}
    refs = {k: recs[k]["captions"] for k in preds}
    summary, examples = analyze(preds, refs, load_instances(os.path.expandvars(a.instances)))
    print(json.dumps(summary, indent=1))
    out = os.path.join(a.run, "error_analysis.json")
    json.dump({"summary": summary, "examples": {k: v[:50] for k, v in examples.items()},
               "counts": {k: len(v) for k, v in examples.items()}}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
