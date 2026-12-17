# Image Caption Generation using Vision Transformers and Cross-Attention

Image → ViT-B/16 patch tokens → linear projection → Transformer decoder with cross-attention → caption.

## Architecture

| Stage | Output shape |
|---|---|
| Image (resized 224×224, no crop) | (B, 3, 224, 224) |
| ViT-B/16 (`google/vit-base-patch16-224-in21k`) | (B, 197, 768) — CLS + 14×14 patches |
| Projection `V W_p + b_p` | (B, 197, 512) |
| Token + position embedding | (B, T, 512) |
| 4 × [masked self-attn → cross-attn(Q=text, K/V=image) → FFN], Pre-LN | (B, T, 512) |
| Vocabulary projection | (B, T, 10080) |

Cross-attention weights per layer: (B, heads, T, 197).

## Setup

```bash
pip install -r requirements.txt
export COCO_ROOT=/path/to/coco        # train2014/, val2014/, dataset_coco.json (Karpathy split)
export WORK_DIR=/path/to/work         # processed data, feature cache, runs
```

## Pipeline

```bash
bash scripts/bootstrap.sh                          # fresh machine: download COCO, preprocess, build caches
python -m data.preprocessing                       # vocab + caption tensors (drops train/test duplicate images)
python scripts/inspect_data.py                     # dataset statistics and leakage report
python scripts/extract_features.py                 # frozen ViT features -> fp16 cache
python scripts/overfit_test.py                     # sanity check: memorize 64 captions
python -m training.train --config configs/baseline.yaml
python scripts/setup_spice.py                      # one-time: SPICE jars from Maven Central
python -m evaluation.generate --run $WORK_DIR/runs/baseline --split val --clip
python -m pytest tests
```

Override any config value: `python -m training.train --set train.epochs=5 model.visual_tokens=cls`.

## Design notes

- **Karpathy split** (113k/5k/5k): COCO test2014 captions are not public.
- Vocabulary built from training captions only (word-level, min count 5).
- With a frozen encoder all features (~37 GB fp16) are cached and kept on the GPU, so training does no image I/O.
- Checkpoints are selected by validation CIDEr, not validation loss. The test split is used only for final numbers.

## Results

_To be filled after experiments._
