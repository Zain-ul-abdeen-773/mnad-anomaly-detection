$ErrorActionPreference = "Stop"

$runs = @(
    @{ Config = "configs/ped2_pred_mem.yaml"; Name = "ped2_pred_mem_e2_s2020"; Dataset = "ped2" },
    @{ Config = "configs/ped2_pred_nomem.yaml"; Name = "ped2_pred_nomem_e2_s2020"; Dataset = "ped2" },
    @{ Config = "configs/ped2_recon_mem.yaml"; Name = "ped2_recon_mem_e2_s2020"; Dataset = "ped2" },
    @{ Config = "configs/ped2_recon_nomem.yaml"; Name = "ped2_recon_nomem_e2_s2020"; Dataset = "ped2" },
    @{ Config = "configs/avenue_pred_mem.yaml"; Name = "avenue_pred_mem_e2_s2020"; Dataset = "avenue" },
    @{ Config = "configs/avenue_pred_nomem.yaml"; Name = "avenue_pred_nomem_e2_s2020"; Dataset = "avenue" },
    @{ Config = "configs/avenue_recon_mem.yaml"; Name = "avenue_recon_mem_e2_s2020"; Dataset = "avenue" },
    @{ Config = "configs/avenue_recon_nomem.yaml"; Name = "avenue_recon_nomem_e2_s2020"; Dataset = "avenue" }
)

foreach ($run in $runs) {
    python -m src.train --config $run.Config --run_name $run.Name --keep_epochs "1,2"
    if ($LASTEXITCODE -ne 0) {
        throw "Training failed for $($run.Name) with exit code $LASTEXITCODE"
    }
    python -m src.evaluate --checkpoint "checkpoints/$($run.Name)/last.pt" `
        --dataset-root dataset --labels "data/frame_labels_$($run.Dataset).npy"
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed for $($run.Name) with exit code $LASTEXITCODE"
    }
}
