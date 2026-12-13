"""Reproducible MNAD training entry point."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import WindowDataset
from src.ext.augment import augment_windows
from src.models.mnad import MNAD
from src.utils.io import git_revision, load_checkpoint, load_config
from src.utils.seed import seed_worker, set_seed


def _checkpoint_state(
    model: MNAD,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    data_generator: torch.Generator,
    epoch: int,
    config: dict[str, Any],
    best_loss: float,
) -> dict[str, Any]:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_loss": best_loss,
        "config": config,
        "seed": config["seed"],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
        "data_loader_generator_state": data_generator.get_state(),
    }
    if model.use_memory and "memory.items" not in state["model"]:
        raise RuntimeError("Memory items are missing from the model checkpoint.")
    return state


def train(
    config_path: str | Path,
    run_name: str,
    dataset_root: str | Path = "dataset",
    epochs: int | None = None,
    resume: str | Path | None = None,
    max_iters: int | None = None,
    keep_epochs: set[int] | None = None,
) -> Path:
    """Train one configured run and return its result directory."""
    config = load_config(config_path)
    if epochs is not None:
        if epochs < 1:
            raise ValueError("epochs must be positive.")
        config["epochs"] = epochs
    if max_iters is not None and max_iters < 1:
        raise ValueError("max_iters must be positive.")
    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path("checkpoints") / run_name
    result_dir = Path("results") / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    train_dir = Path(dataset_root) / config["dataset"] / "training" / "frames"
    dataset = WindowDataset(train_dir, config["t_length"], config["img_size"])
    generator = torch.Generator()
    generator.manual_seed(int(config["seed"]))
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=int(config.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
    )
    if len(loader) == 0:
        raise ValueError("Training data has fewer windows than one full batch.")

    model = MNAD.from_config(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["lr"]),
        betas=tuple(config.get("betas", [0.9, 0.999])),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["epochs"])
    )
    start_epoch = 0
    best_loss = float("inf")
    if resume is not None:
        saved = load_checkpoint(resume, device)
        model.load_state_dict(saved["model"])
        if "optimizer" not in saved or "scheduler" not in saved:
            raise ValueError("Resume requires a full checkpoint with optimizer and scheduler.")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"])
        best_loss = float(saved.get("best_loss", best_loss))
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"].cpu())
        if torch.cuda.is_available() and saved.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in saved["cuda_rng_state"]]
            )
        if "data_loader_generator_state" in saved:
            generator.set_state(saved["data_loader_generator_state"].cpu())

    augment = config.get("augment")
    augment_generator = torch.Generator().manual_seed(int(config["seed"]) + 1)
    use_amp = bool(config.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    variant_is_prediction = config["variant"] == "pred"
    maximum_iterations = max_iters
    total_iterations = 0
    started_at = datetime.now(timezone.utc).isoformat()
    start_time = time.perf_counter()
    last_epoch_loss: float | None = None
    log_path = result_dir / "train_log.csv"
    log_needs_header = not log_path.exists() or log_path.stat().st_size == 0
    fields = [
        "epoch",
        "iteration",
        "loss",
        "reconstruction",
        "compactness",
        "separateness",
        "learning_rate",
        "seconds",
        "max_item_share",
    ]

    with log_path.open("a", newline="", encoding="utf-8") as handle:
        logger = csv.DictWriter(handle, fieldnames=fields)
        if log_needs_header:
            logger.writeheader()
            handle.flush()
        for epoch_index in range(start_epoch, int(config["epochs"])):
            model.train()
            epoch_start = time.perf_counter()
            loss_sum = 0.0
            batch_count = 0
            progress = tqdm(loader, desc=f"{run_name} epoch {epoch_index + 1}")
            for iteration, windows in enumerate(progress):
                windows = windows.to(device, non_blocking=True)
                if augment:
                    windows = augment_windows(
                        windows,
                        augment_generator,
                        tuple(augment.get("brightness", (0.7, 1.3))),
                        float(augment.get("max_noise_sigma", 0.05)),
                    )
                inputs, target = (
                    (windows[:, :12], windows[:, 12:])
                    if variant_is_prediction
                    else (windows, windows)
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    output = model(inputs)
                    reconstruction = F.mse_loss(output["out"], target)
                    loss = (
                        reconstruction
                        + float(config.get("lam_c", 0.0)) * output["compact"]
                        + float(config.get("lam_s", 0.0)) * output["separate"]
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                value = float(loss.detach())
                loss_sum += value
                batch_count += 1
                total_iterations += 1
                if iteration % 50 == 0:
                    item_share = 0.0
                    if model.use_memory:
                        with torch.no_grad():
                            assignments = (
                                output["qf"] @ model.memory.items.t()
                            ).argmax(dim=1)
                            shares = torch.bincount(
                                assignments,
                                minlength=int(config["num_items"]),
                            ).float()
                            item_share = float(shares.max() / shares.sum())
                    logger.writerow(
                        {
                            "epoch": epoch_index + 1,
                            "iteration": iteration,
                            "loss": value,
                            "reconstruction": float(reconstruction.detach()),
                            "compactness": float(output["compact"].detach()),
                            "separateness": float(output["separate"].detach()),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "seconds": round(time.perf_counter() - epoch_start, 2),
                            "max_item_share": item_share,
                        }
                    )
                    handle.flush()
                progress.set_postfix(loss=f"{value:.5f}")
                if maximum_iterations is not None and total_iterations >= maximum_iterations:
                    break

            if batch_count == 0:
                raise RuntimeError("No training batches were processed.")
            scheduler.step()
            last_epoch_loss = loss_sum / batch_count
            completed_epoch = epoch_index + 1
            improved = last_epoch_loss < best_loss
            if improved:
                best_loss = last_epoch_loss
            state = _checkpoint_state(
                model,
                optimizer,
                scheduler,
                generator,
                completed_epoch,
                config,
                best_loss,
            )
            torch.save(state, checkpoint_dir / "last.pt")
            if improved:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": completed_epoch,
                        "best_loss": best_loss,
                        "config": config,
                        "seed": config["seed"],
                    },
                    checkpoint_dir / "best.pt",
                )
            logger.writerow(
                {
                    "epoch": completed_epoch,
                    "iteration": "epoch_end",
                    "loss": last_epoch_loss,
                    "reconstruction": "",
                    "compactness": "",
                    "separateness": "",
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "seconds": round(time.perf_counter() - epoch_start, 2),
                    "max_item_share": "",
                }
            )
            handle.flush()
            if keep_epochs and completed_epoch in keep_epochs:
                torch.save(
                    {"model": model.state_dict(), "epoch": completed_epoch, "config": config},
                    checkpoint_dir / f"epoch_{completed_epoch:02d}.pt",
                )
            if maximum_iterations is not None and total_iterations >= maximum_iterations:
                break

    ended_at = datetime.now(timezone.utc).isoformat()
    run_info = {
        "run_name": run_name,
        "config": config,
        "seed": config["seed"],
        "git_commit": git_revision(),
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "start_time": started_at,
        "end_time": ended_at,
        "epochs_done": completed_epoch if last_epoch_loss is not None else start_epoch,
        "final_loss": last_epoch_loss,
        "train_seconds": round(time.perf_counter() - start_time, 2),
        "max_iters": max_iters,
    }
    (result_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--dataset_root", default="dataset")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--keep_epochs", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    keep_epochs = {int(value) for value in args.keep_epochs.split(",") if value}
    result_dir = train(
        args.config,
        args.run_name,
        args.dataset_root,
        args.epochs,
        args.resume,
        args.max_iters,
        keep_epochs,
    )
    print(f"Training finished. Run metadata: {result_dir / 'run_info.json'}")


if __name__ == "__main__":
    main()
