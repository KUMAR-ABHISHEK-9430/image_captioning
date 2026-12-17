#!/bin/bash
# Round 3: positional encoding ablation (learned vs RoPE), 3 seeds each side share configs.
set -u
W=${WORK_DIR:?}
until grep -q QUEUE_DONE /home/marimo/logs/queue2.log 2>/dev/null; do sleep 30; done
for s in 42 1; do
  n=rope; [ $s != 42 ] && n=rope_seed$s
  python -m training.train --config experiments/rope.yaml --set seed=$s train.out_dir=$W/runs/$n \
    && python -m evaluation.generate --run $W/runs/$n --split val --clip
done
echo QUEUE_DONE
