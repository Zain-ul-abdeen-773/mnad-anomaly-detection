#!/usr/bin/env bash
# Retraining ablations and extensions of brief Sections 9-10, run one after another
# on the single GPU. Each step is skipped when its output already exists, so the
# script can be restarted after an interruption.
#
#   A2  memory size M = 5, 20, 50            A3  lambda_c = lambda_s = 0, 0.01, 1.0
#   A6  read temperature tau = 0.5, 0.1      reconstruction at learning rate 2e-4
#   E13 robust training (brightness + noise)  E4  full corruption grid
#   A10 one 60-epoch run per memory setting, evaluated at epochs 1-60
set -euo pipefail
mkdir -p logs
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/extra_experiments.log; }

train_eval() {  # config run_name dataset
  local config=$1 name=$2 dataset=$3
  if [[ ! -f "results/$name/metrics.json" ]]; then
    log "train $name"
    python -m src.train --config "$config" --run_name "$name" --keep_epochs 1,2 >> "logs/$name.log" 2>&1
    log "evaluate $name"
    python -m src.evaluate --checkpoint "checkpoints/$name/last.pt" --dataset-root dataset \
      --labels "data/frame_labels_${dataset}.npy" >> "logs/$name.log" 2>&1
  fi
  log "done $name: $(python -c "import json;print(round(100*json.load(open('results/$name/metrics.json'))['auc'],2))")"
}

for spec in m5 m20 m50 lam0 lam001 lam1 tau05 tau01 aug; do
  train_eval "configs/ablations/ped2_pred_mem_${spec}.yaml" "ped2_pred_mem_${spec}_s2020" ped2
done
train_eval configs/ablations/ped2_recon_mem_lr2e4.yaml ped2_recon_mem_lr2e4_s2020 ped2
train_eval configs/ablations/ped2_recon_nomem_lr2e4.yaml ped2_recon_nomem_lr2e4_s2020 ped2

log "E4 corruption grid"
python -m scripts.robustness_eval --checkpoints \
  checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt checkpoints/ped2_pred_nomem_e20_s2020/epoch_20.pt \
  checkpoints/ped2_pred_mem_e2_s2020/last.pt checkpoints/ped2_pred_nomem_e2_s2020/last.pt \
  checkpoints/ped2_pred_mem_aug_s2020/last.pt >> logs/e4_grid.log 2>&1
log "E4 done"

for memory in mem nomem; do
  name="ped2_pred_${memory}_e60_s2020"
  if [[ ! -f "checkpoints/$name/epoch_60.pt" ]]; then
    log "train $name (60 epochs)"
    python -m src.train --config "configs/ped2_pred_${memory}.yaml" --run_name "$name" --epochs 60 \
      --keep_epochs 1,2,3,5,10,15,20,25,30,40,50,60 >> "logs/$name.log" 2>&1
  fi
  if [[ ! -f "results/$name/metrics.json" ]]; then
    python -m src.evaluate --checkpoint "checkpoints/$name/epoch_60.pt" --dataset-root dataset \
      --labels data/frame_labels_ped2.npy >> "logs/$name.log" 2>&1
  fi
  if [[ ! -f "results/ablations/A10/$name/auc_vs_epoch.csv" ]]; then
    log "evaluate epochs of $name"
    python -m scripts.eval_checkpoints --checkpoint-dir "checkpoints/$name" \
      --labels data/frame_labels_ped2.npy --output "results/ablations/A10/$name/auc_vs_epoch.csv" >> "logs/$name.log" 2>&1
  fi
  log "done $name"
done
log "all extra experiments finished"
