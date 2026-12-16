import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import json, os, subprocess, sys
    import marimo as mo
    import pandas as pd
    import altair as alt
    REPO = "/marimo/image-captioning"
    os.environ.setdefault("COCO_ROOT", "/home/marimo/coco")
    os.environ.setdefault("WORK_DIR", "/home/marimo/work")
    sys.path.insert(0, REPO)
    WORK, COCO = os.environ["WORK_DIR"], os.environ["COCO_ROOT"]
    mo.md("# Image captioning: ViT-B/16 + cross-attention Transformer decoder")
    return COCO, REPO, WORK, alt, json, mo, os, pd, subprocess


@app.cell(hide_code=True)
def _(REPO, json, mo, pd):
    _r = json.load(open(f"{REPO}/docs_local/data_report.json"))
    _rows = [{"split": s, "images": v["images"], "captions": v["captions"], "mean_len": round(v["mean_len"], 2),
              "p95_len": v["caption_len"]["p95"], "truncated_%": round(100 * v["truncated_frac"], 2),
              "UNK_%": round(100 * v["unk_token_rate"], 2)} for s, v in _r["splits"].items()]
    mo.vstack([mo.md("## Data (Karpathy split)"), mo.ui.table(pd.DataFrame(_rows), selection=None),
               mo.md(f"Vocab {_r['vocab']['kept']} (min_freq {_r['vocab']['min_freq']}), leakage: {_r['leakage']}")])


@app.cell(hide_code=True)
def _(WORK, mo, os):
    run_dir = mo.ui.dropdown(sorted(os.listdir(f"{WORK}/runs")) if os.path.isdir(f"{WORK}/runs") else [], value="baseline", label="run")
    refresh = mo.ui.refresh(default_interval="30s", label="auto-refresh")
    mo.hstack([run_dir, refresh], justify="start")
    return refresh, run_dir


@app.cell(hide_code=True)
def _(WORK, alt, mo, os, pd, refresh, run_dir, subprocess):
    refresh
    _p = f"{WORK}/runs/{run_dir.value}/metrics.jsonl"
    _df = pd.read_json(_p, lines=True) if os.path.exists(_p) else pd.DataFrame()
    _gpu = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout
    if _df.empty:
        _out = mo.md("no metrics yet")
    else:
        _loss = alt.Chart(_df.melt("epoch", ["train_loss", "val_loss"])).mark_line(point=True).encode(x="epoch:Q", y=alt.Y("value:Q", title="loss"), color="variable:N").properties(width=320, height=220)
        _cid = alt.Chart(_df).mark_line(point=True).encode(x="epoch:Q", y=alt.Y("val_cider_quick:Q", title="val CIDEr (quick)")).properties(width=320, height=220)
        _out = mo.vstack([mo.hstack([_loss, _cid]), mo.ui.table(_df, selection=None)])
    mo.vstack([mo.md(f"## Training — `{run_dir.value}`  \nGPU: {_gpu}"), _out])


@app.cell(hide_code=True)
def _(WORK, json, mo, os, pd, refresh):
    refresh
    _rows = []
    for _r in sorted(os.listdir(f"{WORK}/runs")) if os.path.isdir(f"{WORK}/runs") else []:
        _d = f"{WORK}/runs/{_r}"
        if not os.path.exists(f"{_d}/metrics.jsonl"):
            continue
        _m = pd.read_json(f"{_d}/metrics.jsonl", lines=True)
        _row = {"run": _r, "epochs": len(_m), "best_epoch": int(_m.val_cider_quick.idxmax()) + 1,
                "quick_CIDEr": round(_m.val_cider_quick.max(), 4), "epoch_s": round(_m.epoch_s.iloc[1:].median(), 1)}
        if os.path.exists(f"{_d}/metrics_val.json"):
            _v = json.load(open(f"{_d}/metrics_val.json"))
            _row.update({k: round(_v[k], 4) for k in ["BLEU-4", "METEOR", "CIDEr", "SPICE", "CLIPScore"] if k in _v})
        _rows.append(_row)
    mo.vstack([mo.md("## All runs (val)"), mo.ui.table(pd.DataFrame(_rows), selection=None)])


@app.cell(hide_code=True)
def _(COCO, WORK, json, mo, os, refresh, run_dir):
    refresh
    _s = f"{WORK}/runs/{run_dir.value}/val_samples.json"
    _recs = {r["idx"]: r for r in json.load(open(f"{WORK}/processed/images.json")) if r["split"] == "val"}
    _items = []
    if os.path.exists(_s):
        for _k, _cap in list(json.load(open(_s)).items())[:6]:
            _r = _recs[int(_k)]
            _items.append(mo.vstack([mo.image(f"{COCO}/{_r['path']}", width=260),
                                     mo.md(f"**gen:** {_cap}  \n*ref:* {_r['captions'][0]}")]))
    mo.vstack([mo.md("## Val samples (best checkpoint)"), mo.hstack(_items[:3]), mo.hstack(_items[3:])])


if __name__ == "__main__":
    app.run()
