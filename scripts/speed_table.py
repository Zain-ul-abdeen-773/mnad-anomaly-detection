"""E9 deployment speed table (brief 11.5), one machine, batch size 1.

Rows: PyTorch fp32 / fp16 autocast / channels_last on the GPU, PyTorch fp32 on
the CPU (the demo's fallback path), ONNX Runtime on the CPU, and the end-to-end
streaming pipeline (decode, resize, window, model, calibrated score, EMA,
persistence, localization, drawing and encoding) on one Ped2 test video.

Model-only rows reuse ``scripts.benchmark_speed.benchmark`` (synchronised
CUDA timing after warm-up). Results go to results/analysis/speed_table.csv.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from scripts.benchmark_speed import benchmark
from scripts.run_on_video import process_video
from src.models.mnad import load_model

OUTPUT = Path("results/analysis/speed_table.csv")


def _row(setting, run, use_memory, result, device_name, precision, note=""):
    return {
        "setting": setting,
        "run_name": run,
        "use_memory": use_memory,
        "precision": precision,
        "device_name": device_name,
        "ms_per_frame": result["ms_per_frame"],
        "fps": result["fps"],
        "note": note,
    }


def onnx_cpu(path: Path, channels: int, warmup: int, iterations: int) -> dict[str, float]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(-1, 1, (1, channels, 256, 256)).astype(np.float32)
    for _ in range(warmup):
        session.run(None, {"x": x})
    started = time.perf_counter()
    for _ in range(iterations):
        session.run(None, {"x": x})
    ms = (time.perf_counter() - started) * 1000 / iterations
    return {"ms_per_frame": ms, "fps": 1000 / ms}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--cpu-iterations", type=int, default=20)
    parser.add_argument("--onnx", type=Path, default=Path("results/onnx/ped2_pred_mem_e20.onnx"))
    parser.add_argument("--video", type=Path, default=Path("dataset/ped2/testing/frames/04"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("The speed table is defined on the project GPU; CUDA is not available.")
    gpu = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(gpu)
    cpu_name = platform.processor() or "CPU"
    torch.backends.cudnn.benchmark = True
    rows = []
    runs = [("ped2_pred_mem_e20_s2020", "epoch_20.pt", True),
            ("ped2_pred_nomem_e20_s2020", "epoch_20.pt", False)]
    for run, file, memory in runs:
        model, _ = load_model(Path("checkpoints") / run / file, gpu)
        tag = "memory" if memory else "no memory"
        rows.append(_row(f"PyTorch fp32, {tag}", run, memory,
                         benchmark(model, gpu, 12, args.warmup, args.iterations), gpu_name, "fp32"))
        rows.append(_row(f"PyTorch fp16 autocast, {tag}", run, memory,
                         benchmark(model, gpu, 12, args.warmup, args.iterations, amp=True),
                         gpu_name, "fp16 autocast", "memory maths kept in fp32"))
        model = model.to(memory_format=torch.channels_last)
        rows.append(_row(f"PyTorch fp16 + channels_last, {tag}", run, memory,
                         benchmark(model, gpu, 12, args.warmup, args.iterations, amp=True),
                         gpu_name, "fp16 autocast"))
        del model
        torch.cuda.empty_cache()

    cpu_model, _ = load_model(Path("checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt"), torch.device("cpu"))
    rows.append(_row("PyTorch fp32 CPU (demo fallback), memory", "ped2_pred_mem_e20_s2020", True,
                     benchmark(cpu_model, torch.device("cpu"), 12, 3, args.cpu_iterations),
                     cpu_name, "fp32"))
    if args.onnx.is_file():
        rows.append(_row("ONNX Runtime CPU, memory", "ped2_pred_mem_e20_s2020", True,
                         onnx_cpu(args.onnx, 12, 3, args.cpu_iterations), cpu_name, "fp32",
                         "opset 17, memory read inside the graph"))
    result = process_video(args.video, "checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt",
                           "results/calibration_ped2_e20.json",
                           output_dir="results/analysis/end_to_end_run")
    fps = float(result["fps"])
    rows.append(_row("End-to-end streaming pipeline, memory", "ped2_pred_mem_e20_s2020", True,
                     {"fps": fps, "ms_per_frame": 1000 / fps}, gpu_name, "fp32",
                     f"Ped2 test video {args.video.name}: decode to annotated MP4 and crops"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['setting']:<48} {row['fps']:8.1f} fps  {row['ms_per_frame']:8.2f} ms  [{row['device_name']}]")


if __name__ == "__main__":
    main()
