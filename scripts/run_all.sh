#!/usr/bin/env bash
set -euo pipefail

runs=(
  "configs/ped2_pred_mem.yaml:ped2_pred_mem_e2_s2020:ped2"
  "configs/ped2_pred_nomem.yaml:ped2_pred_nomem_e2_s2020:ped2"
  "configs/ped2_recon_mem.yaml:ped2_recon_mem_e2_s2020:ped2"
  "configs/ped2_recon_nomem.yaml:ped2_recon_nomem_e2_s2020:ped2"
  "configs/avenue_pred_mem.yaml:avenue_pred_mem_e2_s2020:avenue"
  "configs/avenue_pred_nomem.yaml:avenue_pred_nomem_e2_s2020:avenue"
  "configs/avenue_recon_mem.yaml:avenue_recon_mem_e2_s2020:avenue"
  "configs/avenue_recon_nomem.yaml:avenue_recon_nomem_e2_s2020:avenue"
)

for run in "${runs[@]}"; do
  IFS=: read -r config name dataset <<< "$run"
  python -m src.train --config "$config" --run_name "$name" --keep_epochs 1,2
  python -m src.evaluate --checkpoint "checkpoints/$name/last.pt" \
    --dataset-root dataset --labels "data/frame_labels_${dataset}.npy"
done
