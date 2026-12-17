#!/bin/bash
# Round 5: data efficiency (Exp 4) and intermediate ViT layers (Exp 3b).
set -u
W=${WORK_DIR:?}
until grep -q QUEUE_DONE /home/marimo/logs/queue4.log 2>/dev/null; do sleep 30; done
for f in 25 50 75; do
  python -m training.train --config experiments/data_${f}pct.yaml && python -m evaluation.generate --run $W/runs/data_${f}pct --split val
done
for L in 4 8; do
  python scripts/extract_features.py --config experiments/vit_layer$L.yaml \
    && python -m training.train --config experiments/vit_layer$L.yaml \
    && python -m evaluation.generate --run $W/runs/vit_layer$L --split val
  rm -f $W/cache/*_L${L}_224.npy  # 37 GB each
done
echo QUEUE_DONE
