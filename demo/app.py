"""Gradio front end for the shared causal streaming pipeline."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from scripts.run_on_video import process_video


def _sample_choices() -> list[tuple[str, str]]:
    choices = []
    for dataset_name in ("ped2", "avenue"):
        root = Path("dataset") / dataset_name / "testing" / "frames"
        if root.is_dir():
            videos = sorted(path for path in root.iterdir() if path.is_dir())
            if videos:
                choices.append((f"{dataset_name.upper()} test video {videos[0].name}", str(videos[0])))
    return choices


def run_demo(
    sample_source: str | None,
    uploaded_video: str | None,
    checkpoint: str,
    calibration: str,
    threshold_percentile: float,
    persistence_seconds: float,
    local_score: bool,
):
    source = uploaded_video or sample_source
    if not source:
        raise gr.Error("Choose an available test video or upload a video file.")
    if not Path(checkpoint).is_file():
        raise gr.Error(f"Checkpoint not found: {checkpoint}")
    if not Path(calibration).is_file():
        raise gr.Error(f"Normal-only calibration file not found: {calibration}")
    result = process_video(
        source,
        checkpoint,
        calibration,
        threshold_percentile,
        persistence_seconds,
        local_score,
    )
    gallery = [(path, Path(path).name) for path in result["crop_paths"]]
    status = (
        f"Measured throughput: {result['fps']:.2f} frames/s; "
        f"alerts: {result['alert_count']}; threshold: {result['threshold']:.4f}."
    )
    return result["annotated_video"], result["score_curve"], gallery, status


def build_app() -> gr.Blocks:
    samples = _sample_choices()
    with gr.Blocks(title="MNAD-SA video anomaly detection") as app:
        gr.Markdown(
            "# MNAD-SA video anomaly detection\n"
            "Uses calibrated causal scores and the shared `run_on_video.py` "
            "inference path. The default score threshold must come from "
            "normal-only calibration footage."
        )
        with gr.Row():
            with gr.Column():
                sample = gr.Dropdown(
                    choices=samples,
                    label="Benchmark sample clip",
                    value=samples[0][1] if samples else None,
                    allow_custom_value=False,
                )
                upload = gr.Video(label="Or upload a clip")
                checkpoint = gr.Textbox(
                    value="checkpoints/ped2_pred_mem_e2_s2020/last.pt",
                    label="Checkpoint",
                )
                calibration = gr.Textbox(
                    value="results/calibration.json",
                    label="Normal-only calibration JSON",
                )
                threshold = gr.Slider(
                    minimum=90.0,
                    maximum=99.99,
                    value=99.5,
                    step=0.01,
                    label="Normal-score threshold percentile",
                )
                persistence = gr.Slider(
                    minimum=0.3,
                    maximum=1.0,
                    value=0.5,
                    step=0.1,
                    label="Persistence (seconds)",
                )
                local = gr.Checkbox(label="Use calibrated E1 local score")
                run = gr.Button("Analyze video", variant="primary")
            with gr.Column():
                annotated = gr.Video(label="Annotated output")
                curve = gr.Image(label="Causal score curve")
                crops = gr.Gallery(label="Saved alert crops", columns=3)
                status = gr.Textbox(label="Run summary")
        run.click(
            run_demo,
            inputs=[sample, upload, checkpoint, calibration, threshold, persistence, local],
            outputs=[annotated, curve, crops, status],
        )
    return app


if __name__ == "__main__":
    build_app().launch()
