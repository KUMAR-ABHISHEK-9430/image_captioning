#!/bin/bash
# Sequential experiment queue: one GPU job at a time, full val metrics after each run.
set -u
W=${WORK_DIR:?}
run() {  # name, config, extra --set args
  local name=$1 cfg=$2; shift 2
  python -m training.train --config "$cfg" --set train.out_dir=$W/runs/$name "$@" \
    && python -m evaluation.generate --run "$W/runs/$name" --split val --clip
}
while pgrep -f "training.train" >/dev/null; do sleep 30; done
python -m evaluation.generate --run "$W/runs/exp1_finetune_last2" --split val --clip
run exp1_frozen experiments/frozen_encoder.yaml
run baseline_seed2 configs/baseline.yaml seed=2
run visual_tokens_patches_seed1 experiments/visual_tokens_patches.yaml seed=1
run visual_tokens_patches_seed2 experiments/visual_tokens_patches.yaml seed=2
for r in baseline_seed1 visual_tokens_cls visual_tokens_patches; do
  python -m evaluation.generate --run "$W/runs/$r" --split val --clip
done
echo QUEUE_DONE
