"""MNAD-SA operations console.

A sober monitoring console, not a chat assistant: an operator selects footage,
the shared causal pipeline (``scripts/run_on_video.process_video``) scores it
against a threshold calibrated on normal training footage only, and the
console reports alerts, evidence and the measured operating envelope.

The console contains no scoring logic of its own. Live analysis calls the
same function as the command-line tool; every other panel reads files that
the experiment scripts wrote (see ``demo/console_data.py``).

Run with ``python -m demo.app`` from the repository root.
"""

from __future__ import annotations

import html
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr
import torch

from demo import console_data as data
from scripts.run_on_video import process_video

ACCENT = "#257de0"
CSS = """
:root { --ink:#16202c; --ink-2:#5b6675; --line:#d8dee6; --panel:#ffffff; --page:#f3f5f8;
        --navy:#0f1b2d; --accent:#257de0; --alert:#b3261e; --ok:#1d7a46; }
.gradio-container { background: var(--page) !important; max-width: 1360px !important; }
.mono, .mono * { font-family: "Cascadia Mono", Consolas, "SFMono-Regular", monospace !important; }
#console-head { background: var(--navy); color: #e8edf3; border-radius: 6px; padding: 18px 22px 14px; }
#console-head h1 { color: #ffffff; font-size: 21px; font-weight: 600; letter-spacing: .2px; margin: 0; }
#console-head .sub { color: #9fb0c4; font-size: 13px; margin-top: 3px; }
#console-head .strip { display: flex; flex-wrap: wrap; gap: 8px 26px; margin-top: 14px; padding-top: 11px;
                       border-top: 1px solid #24364f; font-size: 12px; }
#console-head .strip b { color: #7f93ab; font-weight: 500; margin-right: 6px; letter-spacing: .6px; }
#console-head .strip span { color: #e8edf3; }
.section-label { font-size: 11px; letter-spacing: 1.2px; text-transform: uppercase; color: var(--ink-2);
                 font-weight: 600; margin: 4px 0 2px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.tile { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 11px 14px; }
.tile .k { font-size: 11px; letter-spacing: .9px; text-transform: uppercase; color: var(--ink-2); }
.tile .v { font-size: 24px; font-weight: 600; color: var(--ink); margin-top: 2px;
           font-family: "Cascadia Mono", Consolas, monospace; }
.tile .n { font-size: 12px; color: var(--ink-2); margin-top: 1px; }
.banner { border: 1px solid var(--line); border-left: 6px solid var(--ink-2); background: var(--panel);
          border-radius: 6px; padding: 12px 16px; }
.banner .state { font-weight: 700; letter-spacing: 1.4px; font-size: 13px; }
.banner .detail { color: var(--ink-2); font-size: 13px; margin-top: 3px; }
.banner.alert { border-left-color: var(--alert); } .banner.alert .state { color: var(--alert); }
.banner.ok { border-left-color: var(--ok); } .banner.ok .state { color: var(--ok); }
.banner.idle .state { color: var(--ink-2); }
.caption { color: var(--ink-2); font-size: 13px; margin: 2px 0 12px; }
.record { border-collapse: collapse; border: none !important; width: 100%; table-layout: fixed; }
.record tr, .record td { border: none !important; background: transparent !important; }
.record td { word-break: break-all; padding: 3px 14px 3px 0; font-size: 13px; vertical-align: top; }
.record td:first-child { color: var(--ink-2); white-space: nowrap; width: 92px; word-break: normal; }
footer { display: none !important; }
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    # The first entry must be a Font object: Gradio compares it with built-in themes.
    font=[gr.themes.Font("Segoe UI"), "Inter", "system-ui", "sans-serif"],
    font_mono=[gr.themes.Font("Cascadia Mono"), "Consolas", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    button_primary_background_fill=ACCENT,
    button_primary_background_fill_hover="#1d68bd",
    block_border_width="1px",
    block_title_text_weight="600",
)


# ------------------------------------------------------------------ HTML parts
def _e(value: Any) -> str:
    return html.escape(str(value))


def _tiles(items: list[tuple[str, str, str]]) -> str:
    cells = "".join(
        f'<div class="tile"><div class="k">{_e(k)}</div><div class="v">{_e(v)}</div>'
        f'<div class="n">{_e(n)}</div></div>'
        for k, v, n in items
    )
    return f'<div class="tiles">{cells}</div>'


def _banner(kind: str, state: str, detail: str) -> str:
    icon = {"alert": "&#9650;", "ok": "&#9679;", "idle": "&#9675;"}[kind]
    return (f'<div class="banner {kind}"><div class="state">{icon}&nbsp; {_e(state)}</div>'
            f'<div class="detail">{_e(detail)}</div></div>')


def _record(rows: list[tuple[str, str]]) -> str:
    body = "".join(f"<tr><td>{_e(k)}</td><td class='mono'>{_e(v)}</td></tr>" for k, v in rows)
    return f'<table class="record">{body}</table>'


def _device_label() -> str:
    if torch.cuda.is_available():
        return f"CUDA · {torch.cuda.get_device_name(0).replace('NVIDIA GeForce ', '')}"
    return "CPU · about 1 frame/s, expect slow analysis"


def _header() -> str:
    strip = [
        ("MODEL", "MNAD prediction · 10 × 512 memory"),
        ("SCORING", "causal EMA · normal-only calibration"),
        ("DEVICE", _device_label()),
        ("SESSION", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
    ]
    cells = "".join(f"<div><b>{k}</b><span>{_e(v)}</span></div>" for k, v in strip)
    return (
        '<div id="console-head"><h1>MNAD-SA &nbsp;·&nbsp; Video Anomaly Surveillance Console</h1>'
        '<div class="sub">Memory-guided normality (Park et al., CVPR 2020), re-implemented and '
        'extended for streaming deployment. Every figure on this console is read from logged results.</div>'
        f'<div class="strip mono">{cells}</div></div>'
    )


IDLE_BANNER = _banner("idle", "STANDBY", "Select footage and press Analyse. Nothing has been scored yet.")


# ------------------------------------------------------------- live analysis
def run_analysis(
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
        raise gr.Error("Select a benchmark clip or upload a video file.")
    if not Path(checkpoint).is_file():
        raise gr.Error(f"Checkpoint not found: {checkpoint}")
    if not Path(calibration).is_file():
        raise gr.Error(f"Normal-only calibration file not found: {calibration}")
    run_id = uuid.uuid4().hex[:8].upper()
    started = datetime.now(timezone.utc)
    result = process_video(source, checkpoint, calibration, threshold_percentile,
                           persistence_seconds, local_score)
    alerts = result["alerts"]
    if alerts:
        banner = _banner(
            "alert", f"ALERT  ·  {len(alerts)} PERSISTENT ANOMAL{'Y' if len(alerts) == 1 else 'IES'}",
            f"First alert raised at frame {alerts[0]['raised_at_frame']}. "
            "Review the alert log and crops below before acting.")
    else:
        banner = _banner("ok", "NOMINAL  ·  NO PERSISTENT ANOMALY",
                         "The calibrated score never stayed above the threshold for the persistence window.")
    fps = result["fps"]
    tiles = _tiles([
        ("Alerts raised", str(len(alerts)), f"persistence {persistence_seconds:g} s"),
        ("Threshold", f"{result['threshold']:.3f}", f"P{threshold_percentile:g} of normal training scores"),
        ("Throughput", f"{fps:.1f}" if fps else "n/a", "frames/s, decode to annotated MP4"),
        ("Score mode", "local E1" if local_score else "global", "calibrated, causal"),
    ])
    record = _record([
        ("Run ID", run_id),
        ("Started", started.strftime("%Y-%m-%d %H:%M:%S UTC")),
        ("Source", Path(source).name if uploaded_video else source),
        ("Checkpoint", checkpoint),
        ("Calibration", calibration),
        ("Alert log", result["alerts_path"]),
    ])
    gallery = [(path, f"alert {Path(path).stem.split('_')[-1]}") for path in result["crop_paths"]]
    return (banner, tiles, result["annotated_video"], result["score_curve"],
            data.alert_table(alerts), gallery, record)


def model_for_source(source: str | None) -> tuple[str, str]:
    return data.DEFAULT_MODELS[data.dataset_of(source)]


# ----------------------------------------------------------- operating point
def describe_operating_point(dataset: str, percentile: str, persistence: str):
    rows = data.operating_rows()
    point = data.operating_point(rows, dataset, percentile, persistence) if rows else None
    if point is None:
        return _banner("idle", "NOT MEASURED", data.missing_note(
            data.RESULTS / "analysis" / "operating_curve.csv",
            "python -m scripts.run_offline_analyses --only online")), ""
    seconds = point["normal_seconds"]
    tiles = _tiles([
        ("Event recall", f"{point['events_detected']} / {point['events']}",
         f"{100 * point['event_recall']:.0f} % of ground-truth events alerted"),
        ("False alarms", str(point["false_alarms"]), f"over {seconds:.0f} s of normal test footage"),
        ("False alarms / hour", f"{point['false_alarms_per_hour']:.0f}",
         "proxy: extrapolated from the footage above"),
        ("Mean alert latency", f"{point['latency_s']:.2f} s" if point["latency_s"] is not None else "n/a",
         f"{point['persistence_frames']} frames at {point['fps']:g} fps"),
    ])
    caveat = (
        f"Threshold {point['threshold']:.3f} is the P{float(percentile):g} score of normal "
        f"training footage. The false-alarm rate is extrapolated from only {seconds:.0f} s "
        "of normal test footage, so read the count, not the hourly rate."
    )
    return tiles, f'<div class="caption">{_e(caveat)}</div>'


def _pick(options: list[str], preferred: float) -> str | None:
    """The option equal to ``preferred`` if present, else the first option."""
    return next((o for o in options if float(o) == preferred), options[0] if options else None)


def _labelled(values: list[str], kind: str) -> list[tuple[str, str]]:
    """Radio choices with operator labels: ("P99.5", "99.5") or ("0.5 s", "0.5")."""
    if kind == "percentile":
        return [(f"P{float(v):g}", v) for v in values]
    return [(f"{float(v):g} s", v) for v in values]


def operating_choices(dataset: str):
    percentiles, persistence = data.operating_options(data.operating_rows(), dataset)
    return (gr.update(choices=_labelled(percentiles, "percentile"), value=_pick(percentiles, 99.5)),
            gr.update(choices=_labelled(persistence, "seconds"), value=_pick(persistence, 0.5)))


# -------------------------------------------------------------------- layout
def _figure_panel(figure: data.Figure) -> None:
    if figure.path.is_file():
        gr.HTML(f'<div class="section-label">{_e(figure.title)}</div>')
        gr.Image(str(figure.path), show_label=False, interactive=False, buttons=["download", "fullscreen"])
        gr.HTML(f'<div class="caption">{_e(figure.caption)}</div>')
    else:
        gr.Markdown(data.missing_note(figure.path, "python -m scripts.make_figures"))


def show_evidence(title: str):
    figure = next(f for f in data.EVIDENCE_FIGURES if f.title == title)
    if not figure.path.is_file():
        return None, data.missing_note(figure.path, "python -m scripts.make_figures")
    return str(figure.path), f'<div class="caption">{_e(figure.caption)}</div>'


def build_app() -> gr.Blocks:
    samples = data.sample_sources()
    first_source = samples[0][1] if samples else None
    default_ckpt, default_cal = model_for_source(first_source)

    with gr.Blocks(title="MNAD-SA Surveillance Console") as app:
        gr.HTML(_header())
        with gr.Tabs():
            # ---------------------------------------------------- 01 live
            with gr.Tab("01  Live analysis"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=320):
                        gr.HTML('<div class="section-label">Footage</div>')
                        sample = gr.Dropdown(choices=samples, value=first_source,
                                             label="Benchmark test clip", allow_custom_value=False)
                        upload = gr.Video(label="Or upload a clip (overrides the selection)",
                                          sources=["upload"], height=180)
                        gr.HTML('<div class="section-label">Operating point</div>')
                        threshold = gr.Slider(90.0, 99.99, value=99.5, step=0.01,
                                              label="Threshold: percentile of normal training scores")
                        persistence = gr.Slider(0.3, 1.0, value=0.5, step=0.1,
                                                label="Persistence before an alert (seconds)")
                        local = gr.Checkbox(label="Use calibrated local score (E1, worst patch)")
                        with gr.Accordion("Model and calibration files", open=False):
                            checkpoint = gr.Textbox(value=default_ckpt, label="Checkpoint", elem_classes="mono")
                            calibration = gr.Textbox(value=default_cal, label="Normal-only calibration",
                                                     elem_classes="mono")
                        run = gr.Button("Analyse footage", variant="primary", size="lg")
                    with gr.Column(scale=8):
                        banner = gr.HTML(IDLE_BANNER)
                        tiles = gr.HTML()
                        annotated = gr.Video(label="Annotated output", interactive=False, height=330)
                        gr.HTML('<div class="section-label">Causal anomaly score</div>')
                        curve = gr.Image(show_label=False, interactive=False, buttons=["download", "fullscreen"])
                gr.HTML('<div class="section-label">Alert log</div>')
                alert_log = gr.Dataframe(headers=data.ALERT_HEADERS, value=[], interactive=False,
                                         wrap=True, elem_classes="mono")
                with gr.Row():
                    with gr.Column(scale=7):
                        crops = gr.Gallery(label="Localised alert crops", columns=6, height=200, object_fit="contain")
                    with gr.Column(scale=5):
                        record = gr.HTML(label="Run record")

                sample.input(model_for_source, inputs=sample, outputs=[checkpoint, calibration])
                run.click(
                    run_analysis,
                    inputs=[sample, upload, checkpoint, calibration, threshold, persistence, local],
                    outputs=[banner, tiles, annotated, curve, alert_log, crops, record],
                )

            # ---------------------------------------------- 02 operating point
            with gr.Tab("02  Operating point"):
                gr.Markdown(
                    "Choose a threshold and persistence window and read the **measured** event recall and "
                    "false-alarm count on the benchmark test footage. Values are looked up from "
                    "`results/analysis/operating_curve.csv`; nothing is recomputed here."
                )
                percentiles, persistences = data.operating_options(data.operating_rows(), "avenue")
                first_p, first_s = _pick(percentiles, 99.5), _pick(persistences, 0.5)
                first_tiles, first_caveat = describe_operating_point("avenue", first_p, first_s)
                with gr.Row():
                    op_dataset = gr.Radio([("UCSD Ped2", "ped2"), ("CUHK Avenue", "avenue")],
                                          value="avenue", label="Benchmark")
                    op_percentile = gr.Radio(_labelled(percentiles, "percentile"), value=first_p,
                                             label="Threshold: percentile of normal training scores")
                    op_persistence = gr.Radio(_labelled(persistences, "seconds"), value=first_s,
                                              label="Persistence before an alert")
                op_tiles = gr.HTML(first_tiles)
                op_caveat = gr.HTML(first_caveat)
                _figure_panel(next(f for f in data.EVIDENCE_FIGURES if f.name == "operating_curve"))
                op_inputs = [op_dataset, op_percentile, op_persistence]
                # `.input` fires only on user interaction. `.change` also fires on programmatic
                # updates, and chaining it here froze the browser when the tab first rendered.
                op_dataset.input(operating_choices, inputs=op_dataset, outputs=[op_percentile, op_persistence]
                                 ).then(describe_operating_point, inputs=op_inputs, outputs=[op_tiles, op_caveat])
                for control in (op_percentile, op_persistence):
                    control.input(describe_operating_point, inputs=op_inputs, outputs=[op_tiles, op_caveat])

            # ------------------------------------------------------ 03 evidence
            with gr.Tab("03  Evidence"):
                gr.HTML('<div class="section-label">Headline frame-level AUC, seed 2020</div>')
                headline = data.headline_rows()
                if headline:
                    gr.Dataframe(headers=data.HEADLINE_HEADERS, value=headline, interactive=False)
                    gr.HTML('<div class="caption">"paper" = Park et al. CVPR 2020, Table 1, trained far longer. '
                            "Ped2 and Avenue AUC use per-video min-max normalisation, as in the paper.</div>")
                else:
                    gr.Markdown(data.missing_note(data.RESULTS / "summary.csv", "python -m scripts.make_tables"))
                gr.HTML('<div class="section-label">Figures</div>')
                titles = [f.title for f in data.EVIDENCE_FIGURES]
                picker = gr.Radio(titles, value=titles[0], label="Figure", elem_classes="mono")
                first_path, first_caption = show_evidence(titles[0])
                evidence_image = gr.Image(first_path, interactive=False, show_label=False,
                                          buttons=["download", "fullscreen"])
                evidence_caption = gr.HTML(first_caption)
                picker.input(show_evidence, inputs=picker, outputs=[evidence_image, evidence_caption])

            # -------------------------------------------------------- 04 memory
            with gr.Tab("04  Memory and localisation"):
                gr.Markdown(
                    "What the memory module actually stores, and where the score fires. "
                    "Examples are chosen by fixed rules (highest score, largest miss), never by hand."
                )
                for figure in data.MEMORY_FIGURES:
                    _figure_panel(figure)

            # -------------------------------------------------- 05 system record
            with gr.Tab("05  System record"):
                gr.HTML('<div class="section-label">Measured throughput</div>')
                speed = data.speed_rows()
                if speed:
                    gr.Dataframe(headers=data.SPEED_HEADERS, value=speed, interactive=False, wrap=True)
                else:
                    gr.Markdown(data.missing_note(data.RESULTS / "analysis" / "speed_table.csv",
                                                  "python -m scripts.speed_table"))
                gr.HTML('<div class="section-label">Not run, and why</div>')
                gr.Dataframe(headers=["Item", "Status"], value=[list(r) for r in data.NOT_RUN],
                             interactive=False)
                gr.HTML('<div class="section-label">Rules this console follows</div>')
                gr.Markdown(
                    "- The alert threshold comes from **normal training footage only**; test labels are "
                    "never used to set it.\n"
                    "- Scores are **causal**: each frame is scored from past frames only, then smoothed "
                    "with an exponential moving average.\n"
                    "- An alert needs the score to stay above threshold for the whole persistence window.\n"
                    "- Paper numbers are always labelled *paper*; every other number is read from `results/`.\n"
                    "- Command-line equivalent of live analysis: "
                    "`python -m scripts.run_on_video --source <video> --checkpoint <ckpt> "
                    "--calibration <json>`."
                )
    return app


def main() -> None:
    build_app().launch(theme=THEME, css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
