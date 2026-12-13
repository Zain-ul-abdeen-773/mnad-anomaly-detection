"""The scoring API: verified model resolution, the job flow, upload limits and file access."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from serve import app as api
from serve import models as served_models
from src.models.mnad import MNAD

CONFIG = {"dataset": "ped2", "variant": "pred", "use_memory": True, "num_items": 3, "fdim": 8, "tau": 1.0,
          "t_length": 5, "img_size": 32, "score_lambda": 0.6, "gamma": 0.01}
CALIBRATION = {"score_lambda": 0.6, "psnr_low": 5.0, "psnr_high": 40.0, "distance_low": 0.0,
               "distance_high": 1.0, "score_percentiles": {"99.5": 0.5}, "threshold": 0.5}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def registry(tmp_path):
    torch.manual_seed(0)
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"model": MNAD.from_config(CONFIG).state_dict(), "config": CONFIG}, checkpoint)
    calibration = tmp_path / "calibration_tiny.json"
    calibration.write_text(json.dumps(CALIBRATION), encoding="utf-8")
    entry = {"name": "mnad-tiny", "version": "1.0.0", "stage": "production", "dataset": "ped2",
             "checkpoint": {"path": str(checkpoint), "sha256": digest(checkpoint)},
             "calibration": {"path": str(calibration), "sha256": digest(calibration)},
             "metrics": {"auc": 0.9, "macro_auc": 0.95, "scored_frames": 10}}
    archived = {**entry, "name": "mnad-old", "stage": "archived"}
    return {"models": [entry, archived]}


def clip(path: Path, frames: int = 14, size: tuple[int, int] = (64, 48), fps: float = 15.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    rng = np.random.default_rng(0)
    for _ in range(frames):
        writer.write(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    writer.release()
    return path


# Model resolution --------------------------------------------------------------------------------
def test_only_production_models_are_served_and_local_files_are_verified(registry, tmp_path):
    served = served_models.resolve(registry, cache=tmp_path / "cache", download=None)
    assert list(served) == ["mnad-tiny"]
    assert served["mnad-tiny"].checkpoint == Path(registry["models"][0]["checkpoint"]["path"])


def test_a_changed_file_is_downloaded_again_and_a_bad_download_is_refused(registry, tmp_path):
    entry = registry["models"][0]
    good = Path(entry["checkpoint"]["path"]).read_bytes()
    Path(entry["checkpoint"]["path"]).write_bytes(b"tampered")
    urls = []

    def fake_download(url: str, destination: Path) -> None:
        urls.append(url)
        destination.write_bytes(good if url.endswith("model.pt") else b"wrong")

    with pytest.raises(ValueError, match="does not match the registry"):
        Path(entry["calibration"]["path"]).write_bytes(b"also tampered")
        served_models.resolve(registry, cache=tmp_path / "cache", download=fake_download)
    assert urls[0].endswith("/releases/download/model-mnad-tiny-v1.0.0/model.pt")
    assert (tmp_path / "cache/mnad-tiny/1.0.0/model.pt").read_bytes() == good      # verified, kept
    assert not list((tmp_path / "cache").rglob("*.part"))                           # the bad one is gone


def test_without_downloads_a_missing_model_is_an_error(registry, tmp_path):
    Path(registry["models"][0]["checkpoint"]["path"]).unlink()
    with pytest.raises(FileNotFoundError, match="downloads are off"):
        served_models.resolve(registry, cache=tmp_path / "cache", download=None)


# The service -------------------------------------------------------------------------------------
@pytest.fixture()
def client(registry, tmp_path, monkeypatch):
    served = served_models.resolve(registry, cache=tmp_path / "cache", download=None)
    monkeypatch.setattr(api, "resolve", lambda **_: served)
    monkeypatch.setattr(api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    api.jobs.clear()
    with TestClient(api.app) as test_client:
        yield test_client


def wait(client: TestClient, job: str, seconds: float = 120.0) -> dict:
    deadline = time.time() + seconds
    while time.time() < deadline:
        status = client.get(f"/api/jobs/{job}").json()
        if status["status"] in {"done", "error"}:
            return status
        time.sleep(0.2)
    raise AssertionError(f"job {job} did not finish")


def test_health_lists_the_production_models(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["models"] == ["mnad-tiny"] and health["device"] == "cpu"
    assert [m["name"] for m in client.get("/api/models").json()] == ["mnad-tiny"]


def test_a_clip_is_scored_as_a_job_with_one_score_per_predicted_frame(client, tmp_path):
    video = clip(tmp_path / "walk.avi", frames=14)
    reply = client.post("/api/score", files={"file": ("walk.avi", video.read_bytes(), "video/x-msvideo")},
                        data={"model": "mnad-tiny", "persistence": "0.2"})
    assert reply.status_code == 202
    status = wait(client, reply.json()["job"])
    assert status["status"] == "done", status.get("error")
    result = status["result"]
    assert result["frames"] == 14 and result["frame_offset"] == 4
    assert len(result["scores"]) == 10                       # 4 context frames, then one score each
    assert result["fps_source"] == pytest.approx(15.0)
    assert result["persistence_frames"] == 3                  # round(0.2 s * 15 fps)
    assert all(0.0 <= s <= 1.0 for s in result["scores"])
    for url in (result["video_url"], result["curve_url"], result["alerts_url"]):
        assert client.get(url).status_code == 200
        assert client.head(url).status_code == 200          # video players probe with HEAD
    for alert in result["alerts"]:
        assert client.get(alert["crop_url"]).status_code == 200
    assert not (api.JOBS / reply.json()["job"] / "frames").exists()     # decoded frames are cleaned up


def test_long_clips_are_cut_to_the_frame_cap(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_FRAMES", 8)
    video = clip(tmp_path / "long.avi", frames=20)
    job = client.post("/api/score", files={"file": ("long.avi", video.read_bytes(), "video/x-msvideo")},
                      data={"model": "mnad-tiny"}).json()["job"]
    result = wait(client, job)["result"]
    assert result["frames"] == 8 and result["truncated"] is True


@pytest.mark.parametrize("name, body, data, code", [
    ("notes.txt", b"hello", {"model": "mnad-tiny"}, 415),
    ("clip.mp4", b"hello", {"model": "nope"}, 404),
    ("clip.mp4", b"hello", {"model": "mnad-old"}, 404),            # archived models are not served
    ("clip.mp4", b"hello", {"model": "mnad-tiny", "percentile": "50"}, 422),
    ("clip.mp4", b"hello", {"model": "mnad-tiny", "persistence": "0"}, 422),
    ("clip.mp4", b"", {"model": "mnad-tiny"}, 400),
])
def test_bad_requests_are_refused_before_any_work(client, name, body, data, code):
    assert client.post("/api/score", files={"file": (name, body, "application/octet-stream")}, data=data).status_code == code
    assert not api.jobs


def test_an_undecodable_upload_fails_its_job_with_a_reason(client):
    job = client.post("/api/score", files={"file": ("clip.mp4", b"not a video", "video/mp4")},
                      data={"model": "mnad-tiny"}).json()["job"]
    status = wait(client, job)
    assert status["status"] == "error" and status["code"] == 415


def test_uploads_over_the_size_limit_are_refused(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0.001)
    reply = client.post("/api/score", files={"file": ("clip.mp4", b"x" * 4096, "video/mp4")},
                        data={"model": "mnad-tiny"})
    assert reply.status_code == 413 and not list(api.JOBS.iterdir())


def test_a_full_queue_says_when_to_retry(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_QUEUE", 0)
    reply = client.post("/api/score", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"model": "mnad-tiny"})
    assert reply.status_code == 429 and reply.headers["retry-after"] == "60"


@pytest.mark.parametrize("path", ["/api/jobs/not-a-job", "/api/jobs/" + "0" * 32,
                                  "/api/jobs/" + "0" * 32 + "/files/annotated.mp4",
                                  "/api/jobs/" + "0" * 32 + "/files/secret.txt",
                                  "/api/jobs/" + "0" * 32 + "/files/crops/..%2F..%2Fsecret"])
def test_unknown_jobs_and_files_are_not_found(client, path):
    assert client.get(path).status_code == 404
