#!/bin/bash
# Fresh machine -> data, caches and eval deps ready. Needs COCO_ROOT and WORK_DIR.
set -euo pipefail
: "${COCO_ROOT:?}" "${WORK_DIR:?}"
PY=${PYTHON:-python}
mkdir -p "$COCO_ROOT" "$WORK_DIR"
dl() { [ -e "$COCO_ROOT/$2" ] || { curl -sSL --retry 5 -o "$COCO_ROOT/$2.part" "$1" && mv "$COCO_ROOT/$2.part" "$COCO_ROOT/$2"; }; }
dl https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip caption_datasets.zip &
dl http://images.cocodataset.org/zips/val2014.zip val2014.zip &
dl http://images.cocodataset.org/annotations/annotations_trainval2014.zip annotations_trainval2014.zip &
dl http://images.cocodataset.org/zips/train2014.zip train2014.zip &
wait
for f in caption_datasets annotations_trainval2014 val2014 train2014; do
  [ -e "$COCO_ROOT/.$f.unzipped" ] || { unzip -q -o "$COCO_ROOT/$f.zip" -d "$COCO_ROOT" && rm "$COCO_ROOT/$f.zip" && touch "$COCO_ROOT/.$f.unzipped"; } &
done
wait
$PY -m data.preprocessing
$PY scripts/extract_features.py
$PY scripts/extract_features.py --pixels --workers 12
$PY scripts/setup_spice.py
echo BOOTSTRAP_DONE
