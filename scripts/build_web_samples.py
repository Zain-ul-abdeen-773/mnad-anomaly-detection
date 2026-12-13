"""Write the in-browser demo samples and their reference scores.

    python -m scripts.build_web_samples

For each production model this writes, under ``web/public/samples/<dataset>/``:

- ``frames_<n>.png``: the test frames of one short window, already resized to the model's
  256 x 256 input with OpenCV exactly as ``src.data.dataset.load_frame`` does, packed into
  lossless PNG sprites (10 frames per row, 50 frames per sprite);
- ``sample.json``: the window, its ground truth, the calibration, and the reference result of
  every frame computed here with ONNX Runtime from the same pixels: PSNR, memory distance,
  calibrated score and causal EMA score.

The site's in-browser engine decodes the same sprites, runs the same ONNX graph and must
reproduce the reference numbers; the page shows the largest difference, and ``npm test``
checks it in Node. The ONNX files themselves are not written here: they come from
``scripts.export_onnx`` and are published with the model releases.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.eval.scores import psnr_from_mse

OUT = Path("web/public/samples")
SIZE = 256
PER_ROW, PER_SPRITE = 10, 50
EMA = 0.3
WINDOW = 4

SAMPLES = {
    "ped2": {"video": "04", "start": 0, "frames": 90, "onnx": "results/onnx/ped2_pred_mem_e20.onnx",
             "calibration": "results/calibration_ped2_e20.json", "model": "mnad-ped2-pred-mem", "fps": 15.0,
             "why": "The cart enters at frame 30; the window covers six seconds."},
    "avenue": {"video": "06", "start": 520, "frames": 100, "onnx": "results/onnx/avenue_pred_mem_e2.onnx",
               "calibration": "results/calibration_avenue_e2.json", "model": "mnad-avenue-pred-mem", "fps": 25.0,
               "why": "One of the few Avenue events the streaming alert catches; the event is already under way "
                      "at the first frame. Most Avenue events are missed (see the analysis)."},
}


def video_frames(dataset: str, video: str) -> list[Path]:
    folder = Path("dataset") / dataset / "testing" / "frames" / video
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def video_labels(dataset: str, video: str) -> np.ndarray:
    labels = np.load(f"data/frame_labels_{dataset}.npy").ravel()
    root = Path("dataset") / dataset / "testing" / "frames"
    offset = 0
    for name in sorted(p.name for p in root.iterdir() if p.is_dir()):
        count = len(video_frames(dataset, name))
        if name == video:
            return labels[offset: offset + count]
        offset += count
    raise KeyError(video)


def resized_rgb(path: Path) -> np.ndarray:
    """uint8 RGB, 256 x 256, the pixels load_frame normalises (resize happens before the float cast)."""
    image = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def fused(psnr: float, dist: float, cal: dict) -> float:
    def scale(value: float, low: float, high: float) -> float:
        return float(np.clip((value - low) / (high - low), 0.0, 1.0)) if high > low else 0.0
    lam = float(cal.get("score_lambda", 0.6))
    return lam * (1.0 - scale(psnr, cal["psnr_low"], cal["psnr_high"])) + \
        (1.0 - lam) * scale(dist, cal["distance_low"], cal["distance_high"])


def build(dataset: str, spec: dict) -> dict:
    folder = OUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frames_*.png"):
        old.unlink()
    paths = video_frames(dataset, spec["video"])[spec["start"]: spec["start"] + spec["frames"]]
    pixels = [resized_rgb(p) for p in paths]
    sprites = []
    for first in range(0, len(pixels), PER_SPRITE):
        chunk = pixels[first: first + PER_SPRITE]
        rows = (len(chunk) + PER_ROW - 1) // PER_ROW
        sheet = np.zeros((rows * SIZE, PER_ROW * SIZE, 3), np.uint8)
        for i, frame in enumerate(chunk):
            r, c = divmod(i, PER_ROW)
            sheet[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = frame
        name = f"frames_{first // PER_SPRITE}.png"
        cv2.imwrite(str(folder / name), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        sprites.append({"file": f"samples/{dataset}/{name}", "frames": len(chunk)})

    cal = json.loads(Path(spec["calibration"]).read_text(encoding="utf-8"))
    session = ort.InferenceSession(spec["onnx"], providers=["CPUExecutionProvider"])
    tensors = [(f.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1) for f in pixels]
    reference, previous = [], None
    for t in range(WINDOW, len(tensors)):
        inputs = np.concatenate(tensors[t - WINDOW: t])[None]
        out, dist_map = session.run(["out", "dist_map"], {"x": inputs})
        mse = float(np.mean((((out[0] + 1) / 2) - ((tensors[t] + 1) / 2)) ** 2, dtype=np.float64))
        psnr = float(psnr_from_mse(mse))
        dist = float(dist_map.mean(dtype=np.float64))
        raw = fused(psnr, dist, cal)
        previous = raw if previous is None else EMA * raw + (1 - EMA) * previous
        reference.append({"frame": t, "psnr": round(psnr, 6), "dist": dist, "raw": round(raw, 6),
                          "score": round(previous, 6)})
    labels = video_labels(dataset, spec["video"])[spec["start"]: spec["start"] + len(paths)]
    return {
        "dataset": dataset, "video": spec["video"], "first_frame": spec["start"], "frames": len(paths),
        "fps": spec["fps"], "model": spec["model"], "onnx": Path(spec["onnx"]).name, "why": spec["why"],
        "size": SIZE, "per_row": PER_ROW, "per_sprite": PER_SPRITE, "window": WINDOW, "ema": EMA,
        "sprites": sprites, "labels": [int(v) for v in labels],
        "calibration": {k: cal[k] for k in ("psnr_low", "psnr_high", "distance_low", "distance_high")}
        | {"lambda": float(cal.get("score_lambda", 0.6)), "percentiles": cal["score_percentiles"],
           "threshold": cal["threshold"]},
        "reference": reference,
    }


def main() -> None:
    for dataset, spec in SAMPLES.items():
        sample = build(dataset, spec)
        path = OUT / dataset / "sample.json"
        path.write_text(json.dumps(sample, separators=(",", ":")), encoding="utf-8")
        size = sum((OUT / dataset / Path(s["file"]).name).stat().st_size for s in sample["sprites"])
        print(f"{dataset}: {sample['frames']} frames, {len(sample['sprites'])} sprites, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
