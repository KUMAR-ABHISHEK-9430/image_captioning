#!/bin/bash
# Round 2: explainability on the frozen baseline, Exp 2 grid, Exp 1 extra seeds.
set -u
W=${WORK_DIR:?}
run() {  # name, config, extra --set args
  local name=$1 cfg=$2; shift 2
  python -m training.train --config "$cfg" --set train.out_dir=$W/runs/$name "$@" \
    && python -m evaluation.generate --run "$W/runs/$name" --split val --clip
}
until grep -q BOOTSTRAP_DONE /home/marimo/logs/bootstrap.log 2>/dev/null; do sleep 20; done
run baseline configs/baseline.yaml
python -m explainability.attention_visualization --run $W/runs/baseline --n 12 --out $W/figures/attribution
python -m explainability.faithfulness --run $W/runs/baseline --n 300
python scripts/extract_features.py --config experiments/grid_cnn_transformer.yaml
run grid_cnn_transformer experiments/grid_cnn_transformer.yaml
run grid_cnn_lstm experiments/grid_cnn_lstm.yaml
run grid_vit_lstm experiments/grid_vit_lstm.yaml
run exp1_finetune_last2_seed1 experiments/finetuned_encoder.yaml seed=1
run exp1_finetune_last2_seed2 experiments/finetuned_encoder.yaml seed=2
echo QUEUE_DONE
