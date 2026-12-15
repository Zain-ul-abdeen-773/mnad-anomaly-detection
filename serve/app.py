"""MNAD-SA scoring API.

    uvicorn serve.app:app --host 0.0.0.0 --port 7860

POST a short clip to /api/score; the reply names a job. GET /api/jobs/<job> until its status is
"done": the result holds the causal score of every frame, the alerts with their boxes, and
links to the annotated video, the score curve and the alert crops.

Scoring is scripts/run_on_video.process_video: the same code as the command line, the console
and the report's streaming numbers. The service only adds upload limits, a queue and
housekeeping. Uploads are decoded once to lossless PNG frames: re-encoding a clip changes its
PSNR, and the PSNR band the calibration learnt from normal footage is only about 2 dB wide.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from scripts.run_on_video import process_video
from serve.models import ServedModel, http_download, resolve

MAX_UPLOAD_MB = float(os.environ.get("MNAD_MAX_UPLOAD_MB", "40"))
MAX_FRAMES = int(os.environ.get("MNAD_MAX_FRAMES", "150"))
MAX_SIDE = int(os.environ.get("MNAD_MAX_SIDE", "640"))
MAX_QUEUE = int(os.environ.get("MNAD_MAX_QUEUE", "3"))
JOB_TTL = float(os.environ.get("MNAD_JOB_TTL_SECONDS", "3600"))
JOBS = Path(os.environ.get("MNAD_JOBS", Path(tempfile.gettempdir()) / "mnad-jobs"))
ORIGINS = os.environ.get("MNAD_CORS", "https://zain-ul-abdeen-773.github.io,http://localhost:5173,"
                                      "http://127.0.0.1:5173,http://localhost:4173").split(",")
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
JOB_FILES = {"annotated.mp4", "score_curve.png", "alerts.jsonl"}
CROP = re.compile(r"^alert_\d{3}\.jpg$")

state: dict[str, Any] = {"models": {}, "error": None, "started": time.time(), "scored": 0}
jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Resolve the production models; MNAD_OFFLINE=1 forbids downloads (tests, air-gapped hosts)."""
    state["worker"] = ThreadPoolExecutor(max_workers=1)   # one clip at a time: a small CPU box cannot do two well
    try:
        state["models"] = resolve(download=None if os.environ.get("MNAD_OFFLINE") else http_download)
    except Exception as error:             # keep serving /health so the failure is visible
        state["error"] = f"{type(error).__name__}: {error}"
    yield
    state["worker"].shutdown(wait=False, cancel_futures=True)


torch.set_num_threads(max(1, os.cpu_count() or 1))
app = FastAPI(lifespan=lifespan, title="MNAD-SA anomaly API", version="1.1.0",
              description="Memory-guided video anomaly detection (Park et al., CVPR 2020) with streaming alerts.")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in ORIGINS if o.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def served(name: str) -> ServedModel:
    models: dict[str, ServedModel] = state["models"]
    if name not in models:
        raise HTTPException(404, f"unknown model {name!r}; available: {sorted(models)}")
    return models[name]


def pending() -> int:
    with jobs_lock:
        return sum(job["status"] in {"queued", "running"} for job in jobs.values())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok" if state["models"] and not state["error"] else "degraded",
            "models": sorted(state["models"]), "error": state["error"], "queue": pending(),
            "device": "cuda" if torch.cuda.is_available() else "cpu", "threads": torch.get_num_threads(),
            "uptime_seconds": round(time.time() - state["started"]), "clips_scored": state["scored"]}


@app.get("/api/models")
def models() -> list[dict[str, Any]]:
    return [m.describe() for m in state["models"].values()]


@app.get("/api/limits")
def limits() -> dict[str, Any]:
    return {"max_upload_mb": MAX_UPLOAD_MB, "max_frames": MAX_FRAMES, "max_side": MAX_SIDE,
            "max_queue": MAX_QUEUE, "video_types": sorted(VIDEO_TYPES), "job_ttl_seconds": JOB_TTL}


def sweep_old_jobs() -> None:
    cutoff = time.time() - JOB_TTL
    with jobs_lock:
        for job_id in [j for j, job in jobs.items() if job["status"] in {"done", "error"} and job["ended"] < cutoff]:
            jobs.pop(job_id)
            shutil.rmtree(JOBS / job_id, ignore_errors=True)


async def save_upload(upload: UploadFile, destination: Path) -> None:
    limit, written = int(MAX_UPLOAD_MB * 1024 * 1024), 0
    with destination.open("wb") as handle:
        while block := await upload.read(1 << 20):
            written += len(block)
            if written > limit:
                raise HTTPException(413, f"the clip is larger than {MAX_UPLOAD_MB:g} MB")
            handle.write(block)
    if written == 0:
        raise HTTPException(400, "the upload is empty")


def decode_clip(source: Path, frames_dir: Path) -> dict[str, Any]:
    """The first MAX_FRAMES frames as lossless PNGs, long side at most MAX_SIDE, and the clip's fps."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise HTTPException(415, "the upload is not a video OpenCV can decode")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = fps if 1.0 <= fps <= 120.0 else 25.0
    frames_dir.mkdir(parents=True, exist_ok=True)
    count, truncated = 0, False
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if count == MAX_FRAMES:
                truncated = True
                break
            height, width = frame.shape[:2]
            scale = min(1.0, MAX_SIDE / max(height, width))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2),
                                   interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(frames_dir / f"{count:04d}.png"), frame)
            count += 1
    finally:
        capture.release()
    if count < 6:
        raise HTTPException(422, f"the clip has {count} decodable frames; at least 6 are needed")
    return {"frames": count, "truncated": truncated, "fps": fps}


def is_h264(video: Path) -> bool:
    """True when the file's video stream is H.264, which every current browser plays."""
    capture = cv2.VideoCapture(str(video))
    code = int(capture.get(cv2.CAP_PROP_FOURCC))
    capture.release()
    return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).lower() in {"h264", "avc1"}


def browser_playable(video: Path) -> bool:
    """Keep OpenCV's H.264 output as it is; re-encode with ffmpeg when OpenCV could only write MPEG-4 Part 2."""
    if is_h264(video):
        return True
    if shutil.which("ffmpeg") is None:
        return False
    target = video.with_name("h264.mp4")
    done = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
                          capture_output=True, timeout=300)
    if done.returncode == 0 and target.is_file():
        target.replace(video)
        return True
    return False


def public(result: dict[str, Any], job_id: str, clip: dict[str, Any], model: ServedModel) -> dict[str, Any]:
    base = f"/api/jobs/{job_id}/files"
    alerts = [{**{k: v for k, v in row.items() if k != "crop"}, "crop_url": f"{base}/crops/{Path(row['crop']).name}"}
              for row in result["alerts"]]
    return {"model": model.describe(), "threshold": result["threshold"],
            "persistence_frames": result["persistence_frames"], "fps_source": result["source_fps"],
            "fps_processing": result["fps"], "frames": result["frames"], "truncated": clip["truncated"],
            "frame_offset": result["frame_offset"], "scores": result["scores"], "alerts": alerts,
            "video_url": f"{base}/annotated.mp4", "curve_url": f"{base}/score_curve.png",
            "alerts_url": f"{base}/alerts.jsonl"}


def update(job_id: str, **fields: Any) -> None:
    with jobs_lock:
        jobs[job_id].update(fields)


def run_job(job_id: str, upload: Path, model: ServedModel, percentile: float, persistence: float) -> None:
    workdir = upload.parent
    try:
        update(job_id, status="running", stage="decoding", started=time.time())
        clip = decode_clip(upload, workdir / "frames")
        upload.unlink()

        def progress(stage: str, done: int, total: int | None) -> None:
            update(job_id, stage=stage, done=done, total=total)

        result = process_video(workdir / "frames", model.checkpoint, model.calibration, percentile, persistence,
                               False, workdir, frame_fps=clip["fps"], progress=progress)
        shutil.rmtree(workdir / "frames", ignore_errors=True)
        output = Path(result["annotated_video"]).parent
        update(job_id, stage="encoding")
        h264 = browser_playable(output / "annotated.mp4")
        for item in output.iterdir():                 # flatten: JOBS/<job>/<file>
            item.replace(workdir / item.name)
        output.rmdir()
        update(job_id, status="done", stage="done", ended=time.time(),
               result={**public(result, job_id, clip, model), "video_h264": h264})
        state["scored"] += 1
    except HTTPException as error:
        update(job_id, status="error", ended=time.time(), error=error.detail, code=error.status_code)
    except Exception as error:                         # reported to the client, kept off the logs' floor
        update(job_id, status="error", ended=time.time(), error=f"{type(error).__name__}: {error}", code=500)


@app.post("/api/score", status_code=202)
async def score(file: UploadFile = File(...), model: str = Form("mnad-ped2-pred-mem"),
                percentile: float = Form(99.5), persistence: float = Form(0.5)) -> JSONResponse:
    chosen = served(model)
    if not 90.0 <= percentile <= 99.99:
        raise HTTPException(422, "percentile must be between 90 and 99.99")
    if not 0.04 <= persistence <= 5.0:
        raise HTTPException(422, "persistence must be between 0.04 and 5 seconds")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise HTTPException(415, f"send a video file ({', '.join(sorted(VIDEO_TYPES))})")
    sweep_old_jobs()
    if pending() >= MAX_QUEUE:
        raise HTTPException(429, "the queue is full; try again in a minute", headers={"Retry-After": "60"})
    job_id = uuid.uuid4().hex
    workdir = JOBS / job_id
    workdir.mkdir(parents=True)
    try:
        await save_upload(file, workdir / f"upload{suffix}")
    except HTTPException:
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    with jobs_lock:
        jobs[job_id] = {"status": "queued", "stage": "queued", "done": 0, "total": None, "model": chosen.name,
                        "created": time.time(), "ended": None}
    state["worker"].submit(run_job, job_id, workdir / f"upload{suffix}", chosen, percentile, persistence)
    return JSONResponse({"job": job_id, "status_url": f"/api/jobs/{job_id}"}, status_code=202)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    with jobs_lock:
        job = jobs.get(job_id) if JOB_ID.match(job_id) else None
        if job is None:
            raise HTTPException(404, "no such job (jobs expire an hour after they finish)")
        queued_ahead = sum(j["status"] == "queued" and j["created"] < job["created"] for j in jobs.values())
        return {"job": job_id, **job, "queued_ahead": queued_ahead}


@app.api_route("/api/jobs/{job_id}/files/{name}", methods=["GET", "HEAD"])
def job_file(job_id: str, name: str) -> FileResponse:
    if name not in JOB_FILES:
        raise HTTPException(404, "no such file")
    return job_asset(job_id, name)


@app.api_route("/api/jobs/{job_id}/files/crops/{name}", methods=["GET", "HEAD"])
def job_crop(job_id: str, name: str) -> FileResponse:
    if not CROP.match(name):
        raise HTTPException(404, "no such crop")
    return job_asset(job_id, f"crops/{name}")


def job_asset(job_id: str, name: str) -> FileResponse:
    with jobs_lock:
        known = JOB_ID.match(job_id) is not None and jobs.get(job_id, {}).get("status") == "done"
    path = JOBS / job_id / name
    if not known or not path.is_file():
        raise HTTPException(404, "the job has expired or the file does not exist")
    return FileResponse(path)


@app.get("/")
def root() -> dict[str, Any]:
    return {"service": app.title, "version": app.version, "docs": "/docs", "health": "/health",
            "models": "/api/models", "score": "POST /api/score (multipart: file, model, percentile, persistence)",
            "job": "GET /api/jobs/<job>"}
