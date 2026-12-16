import os

from data.tokenizer import normalize

# SPICE needs Java <= 14 (Nashorn); scripts/setup_spice.py installs a Java 11 JRE here
SPICE_JAVA_HOME = os.path.expanduser(os.environ.get("SPICE_JAVA_HOME", "~/.cache/spice-jre11"))


def quick_cider(preds: dict, refs: dict) -> float:
    """CIDEr-D with our word normalizer (no Java); for model selection during training only."""
    from pycocoevalcap.cider.cider import Cider

    p = {k: [" ".join(normalize(v))] for k, v in preds.items()}
    r = {k: [" ".join(normalize(c)) for c in refs[k]] for k in preds}
    return Cider().compute_score(r, p)[0]


def coco_metrics(preds: dict, refs: dict, spice=True) -> dict:
    """Standard COCO caption metrics with PTB tokenization. preds: id -> str, refs: id -> [str]."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    tok = PTBTokenizer()
    gts = tok.tokenize({k: [{"caption": c} for c in refs[k]] for k in preds})
    res = tok.tokenize({k: [{"caption": v}] for k, v in preds.items()})
    scorers = [(Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]), (Meteor(), "METEOR"),
               (Rouge(), "ROUGE-L"), (Cider(), "CIDEr")]
    if spice:
        from pycocoevalcap.spice.spice import Spice
        scorers.append((Spice(), "SPICE"))
    out = {}
    for scorer, name in scorers:
        path = os.environ["PATH"]
        if name == "SPICE":
            os.environ["PATH"] = os.path.join(SPICE_JAVA_HOME, "bin") + os.pathsep + path
        try:
            score, _ = scorer.compute_score(gts, res)
        finally:
            os.environ["PATH"] = path
        if isinstance(name, list):
            out.update(dict(zip(name, score)))
        else:
            out[name] = score
    return {k: float(v) for k, v in out.items()}


def clip_score(preds: dict, image_paths: dict, device="cuda", batch_size=256, w=2.5) -> float:
    """CLIPScore (Hessel et al., 2021): w * max(cos(img, text), 0), averaged."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    name = "openai/clip-vit-base-patch32"
    model, proc = CLIPModel.from_pretrained(name).to(device).eval(), CLIPProcessor.from_pretrained(name)
    keys, total = list(preds), 0.0
    with torch.no_grad():
        for s in range(0, len(keys), batch_size):
            ks = keys[s : s + batch_size]
            imgs = [Image.open(image_paths[k]).convert("RGB") for k in ks]
            texts = ["A photo depicts " + preds[k] for k in ks]
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True, truncation=True).to(device)
            o = model(**inp)
            i = torch.nn.functional.normalize(o.image_embeds, dim=-1)
            t = torch.nn.functional.normalize(o.text_embeds, dim=-1)
            total += (w * (i * t).sum(-1).clamp(min=0)).sum().item()
    return total / len(keys)
