# Image Caption Generation using Vision Transformers and Cross-Attention

Image → ViT-B/16 patch tokens → linear projection → Transformer decoder with cross-attention → caption.

The project is built around controlled experiments: what the visual encoder, decoder, positional encoding,
fine-tuning, decoding strategy and training-set size each contribute, and how faithful attention maps are
as explanations.

## Architecture

| Stage | Output shape |
|---|---|
| Image (resized 224×224, no crop) | (B, 3, 224, 224) |
| ViT-B/16 (`google/vit-base-patch16-224-in21k`) | (B, 197, 768): CLS + 14×14 patches |
| Projection `V W_p + b_p` | (B, 197, 512) |
| Token embedding (+ learned positions, or RoPE in self-attention) | (B, T, 512) |
| 4 × [masked self-attn → cross-attn (Q = text, K/V = image) → FFN], Pre-LN | (B, T, 512) |
| Vocabulary projection | (B, T, 10080) |

Cross-attention weights per layer: (B, heads, T, 197).

Also implemented for comparison: a ResNet-50 encoder (7×7×2048 grid) and an LSTM decoder with additive
(Bahdanau) attention, which together form the classic CNN + LSTM + attention baseline.

## Setup

```bash
pip install -r requirements.txt
export COCO_ROOT=/path/to/coco        # train2014/, val2014/, dataset_coco.json (Karpathy split)
export WORK_DIR=/path/to/work         # processed data, feature cache, runs
```

## Pipeline

```bash
bash scripts/bootstrap.sh                          # fresh machine: download COCO, preprocess, build caches
python scripts/inspect_data.py                     # dataset statistics and leakage report
python scripts/overfit_test.py                     # sanity check: memorize 64 captions
python -m training.train --config configs/baseline.yaml
python -m evaluation.generate --run $WORK_DIR/runs/baseline --split val --clip [--beam 3]
python -m evaluation.error_analysis --run $WORK_DIR/runs/baseline
python -m explainability.attention_visualization --run $WORK_DIR/runs/baseline --n 12
python -m explainability.faithfulness --run $WORK_DIR/runs/baseline --n 300
python -m pytest tests
```

Experiments are YAML files in `experiments/` that inherit from `configs/baseline.yaml`.
Any value can be overridden: `python -m training.train --set seed=1 model.pos_encoding=rope`.

## Design notes

- **Karpathy split** (113,287 / 5,000 / 5,000): COCO test2014 captions are not public.
  Two training images that are byte-identical to a test image are removed.
- Word-level vocabulary built from training captions only (min count 5, 10,080 tokens, ~0.5% UNK on val).
- Frozen encoder: features for all images (~37 GB fp16) are computed once and kept on the GPU, so training
  does no image I/O (~24 s per epoch on one RTX PRO 6000).
- Encoder fine-tuning: images are cached once as 224×224 uint8 tensors on the GPU, and each image's captions
  share a batch, so ViT runs once per image rather than once per caption.
- Untied input/output embeddings: with tied embeddings the initial loss was 15.0 instead of ln(V) ≈ 9.2.
  The residual stream carries the input token's own embedding, so the untrained model predicts "repeat the input word".
- Checkpoints are chosen by validation CIDEr, not validation loss. Validation loss bottoms out around epoch 5,
  while CIDEr keeps improving until about epoch 9.

## Results

All numbers are on the **Karpathy validation split** (5,000 images). Decoding is greedy unless stated otherwise.
Where seeds are given, results are mean ± std. Test-split numbers will be reported once, for the final models.

### Main results

| Model | BLEU-4 | METEOR | CIDEr | SPICE | CLIPScore |
|---|---|---|---|---|---|
| ViT frozen + Transformer (3 seeds) | 0.306 | 0.261 | 1.008 ± 0.001 | 0.193 | 0.744 |
| ViT last 2 blocks fine-tuned (3 seeds) | 0.314 | 0.265 | 1.038 ± 0.002 | 0.197 | 0.750 |
| ViT frozen, beam 3 | 0.329 | 0.265 | 1.038 | 0.197 | — |
| ViT last 2 blocks fine-tuned, beam 3 | **0.335** | **0.270** | **1.062** | **0.200** | — |

### Encoder × decoder (frozen encoders, same tokenizer, trainer and evaluation)

| Encoder \ Decoder | LSTM + additive attention | Transformer |
|---|---|---|
| ResNet-50 | 0.932 CIDEr / 0.179 SPICE | 0.927 / 0.183 |
| ViT-B/16 | 0.996 / 0.189 | **1.011 / 0.193** |

The encoder accounts for most of the difference: ViT beats ResNet by 0.074 CIDEr on average, while the
Transformer beats the LSTM by 0.005. Comparing only CNN+LSTM against ViT+Transformer would have credited the
decoder for a gain that comes almost entirely from the encoder.

### Visual representation

| Visual memory | CIDEr | SPICE |
|---|---|---|
| CLS token only (1 token) | 0.949 | 0.183 |
| Patch tokens only (196, 3 seeds) | 1.013 ± 0.003 | 0.193 |
| CLS + patches (197, 3 seeds) | 1.008 ± 0.001 | 0.193 |
| ViT block 4 of 12 | 0.870 | 0.170 |
| ViT block 8 of 12 | 1.003 | 0.192 |

Spatial patch tokens matter: a single global vector loses 0.06 CIDEr. The decoder gives the CLS token almost
no cross-attention (under 1% of the attention mass), so adding it to the patches changes nothing.

### Positional encoding

| Decoder positions | CIDEr | SPICE |
|---|---|---|
| Learned absolute (3 seeds) | 1.008 ± 0.001 | 0.193 |
| RoPE in self-attention (2 seeds) | 1.007 ± 0.004 | 0.191 |

No measurable difference. Captions are at most 22 tokens, too short for RoPE's main benefits
(relative-distance generalization and length extrapolation) to matter.

### Decoding

| Model | Greedy | Beam 3 | Beam 5 |
|---|---|---|---|
| Frozen | 1.011 | 1.038 | 1.026 |
| Fine-tuned | 1.038 | 1.062 | 1.053 |

Beam 5 is worse than beam 3. Wider beams favor shorter, more generic captions: the number of distinct words
used drops from 1,326 (greedy) to 1,170 (beam 5).

### Training-set size

| Training images | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| CIDEr | 0.908 | 0.952 | 0.980 | 1.011 |

Each doubling of the training images adds about 0.05 CIDEr, and the curve is still rising at 100%.
The training-set fraction is sampled by image, so a 25% run sees 25% of the images rather than
nearly every image with fewer captions each.

### Hallucination and errors (CHAIR)

| Model | CHAIR-i ↓ | CHAIR-s ↓ | Missed salient objects ↓ | Repetition ↓ |
|---|---|---|---|---|
| ViT + Transformer | **10.2%** | **14.8%** | **16.2%** | **8.1%** |
| ResNet + Transformer | 12.8% | 18.1% | 19.7% | 10.0% |

- **CHAIR-i:** share of object mentions that are neither annotated in the image nor mentioned in any reference.
- **CHAIR-s:** share of captions with at least one such object.
- **Missed salient objects:** objects mentioned by ≥3 of the 5 references but not by the model.

"Table" is the most frequently hallucinated object. About 7% of generated captions are templates shared by
10 or more images.

### Visual attribution: are attention maps faithful?

Deletion test on 300 validation images: the top-ranked image patches are greyed out and the probability of the
generated word is tracked. Lower AUC means a faster drop, i.e. a more faithful attribution.

| Attribution | AUC ↓ | P(word) left after deleting 10% of patches |
|---|---|---|
| Occlusion* | 0.198 | 40% |
| Gradient × input | 0.316 | 66% |
| Cross-attention (last layer) | 0.321 | 67% |
| Random | 0.451 | 94% |

\*Occlusion ranks patches with the same grey-out the test uses, so it is an optimistic upper bound.

Cross-attention is better than random but clearly less faithful than occlusion, so it should not be read as
an explanation on its own. In some cases occlusion shows that a word is inferred from context: the word
"surfboard" depends partly on the person standing in the sea, not only on the board.

## Limitations

- Single model size (ViT-B/16, 4-layer decoder) and cross-entropy training only; no CIDEr optimization (SCST).
- Most comparisons use a single seed. The fine-tuning, patch-token and RoPE comparisons use 2–3 seeds.
- CHAIR uses a hand-written synonym list for the 80 COCO classes. Words such as "table" can be counted as
  hallucinations even when a non-dining table is present.
- The model only captions images. It is not a general vision-language model.
