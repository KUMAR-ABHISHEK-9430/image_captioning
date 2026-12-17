#!/bin/bash
# Round 4: beam search on the frozen baseline and the fine-tuned model.
set -u
W=${WORK_DIR:?}
until grep -q QUEUE_DONE /home/marimo/logs/queue3.log 2>/dev/null; do sleep 30; done
for k in 3 5; do
  python -m evaluation.generate --run $W/runs/baseline --split val --beam $k
  python -m evaluation.generate --run $W/runs/exp1_finetune_last2_seed1 --split val --beam $k
done
echo QUEUE_DONE
