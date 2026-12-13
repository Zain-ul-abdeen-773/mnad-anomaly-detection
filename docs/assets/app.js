/* MNAD-SA results console.
 *
 * The streaming functions below mirror, line for line, the Python that produced
 * the logged results:
 *   scale/fusedScore  -> src/ext/online_score.py   ScoreCalibration.score
 *   ema               -> src/ext/persistence.py     smooth_ema
 *   persistenceAlerts -> src/ext/persistence.py     persistence_alerts (release = 0.8 x threshold)
 *   alertMetrics      -> src/ext/adaptive_threshold.py alert_metrics
 *   framesFor         -> scripts/run_offline_analyses.py  k = max(1, round(seconds * fps))
 * On load the page recomputes every logged operating point and reports whether
 * it reproduces results/analysis/operating_curve.csv.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const COLOR = { memory: "#257de0", raw: "#a9c3e6", offline: "#8b95a3", gt: "#f47230", alert: "#b3261e",
                ink2: "#5b6675", navy: "#0f1b2d" };
const SPEEDS = [1, 4, 16];

const state = {
  site: null, streams: {}, ds: "ped2", video: "03", pct: "99.5", thr: null, pers: 0.5,
  speed: 4, t: 0, tf: 0, playing: false, showOffline: false, replay: null,
};

/* ------------------------------------------------------------------ pipeline */
function scale(value, low, high) { return Math.min(1, Math.max(0, (value - low) / (high - low))); }

function fusedScore(psnr, dist, cal) {
  return cal.lambda * (1 - scale(psnr, cal.psnr_low, cal.psnr_high))
    + (1 - cal.lambda) * scale(dist, cal.distance_low, cal.distance_high);
}

function ema(values, alpha) {
  const out = new Array(values.length);
  let previous = values[0];
  for (let i = 0; i < values.length; i++) {
    previous = alpha * values[i] + (1 - alpha) * previous;
    out[i] = previous;
  }
  return out;
}

function persistenceAlerts(scores, threshold, k) {
  const release = 0.8 * threshold;
  const alerts = [];
  let consecutive = 0, active = false, start = 0, raised = 0;
  for (let i = 0; i < scores.length; i++) {
    if (!active) {
      consecutive = scores[i] >= threshold ? consecutive + 1 : 0;
      if (consecutive >= k) { active = true; start = i - k + 1; raised = i; }
    } else if (scores[i] < release) {
      alerts.push([start, raised, i - 1]);
      active = false;
      consecutive = 0;
    }
  }
  if (active) alerts.push([start, raised, scores.length - 1]);
  return alerts;
}

function abnormalRuns(labels) {
  const runs = [];
  let start = 0;
  for (let i = 1; i <= labels.length; i++) {
    if (i === labels.length || labels[i] !== labels[start]) {
      if (labels[start] === 1) runs.push([start, i - 1]);
      start = i;
    }
  }
  return runs;
}

const overlaps = (a0, a1, b0, b1) => a0 <= b1 && b0 <= a1;

function alertMetrics(alerts, labels, fps) {
  const events = abnormalRuns(labels);
  const falseAlarms = alerts.filter((a) => !events.some(([s, e]) => overlaps(a[0], a[2], s, e))).length;
  const detected = events.filter(([s, e]) => alerts.some((a) => overlaps(a[0], a[2], s, e))).length;
  const normalFrames = labels.reduce((n, v) => n + (v === 0 ? 1 : 0), 0);
  return { false_alarms: falseAlarms, events: events.length, events_detected: detected,
           normal_seconds: normalFrames / fps };
}

function roundHalfEven(x) {               // Python's round()
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}
const framesFor = (seconds, fps) => Math.max(1, roundHalfEven(seconds * fps));

function prepareStream(stream) {
  for (const video of Object.values(stream.videos)) {
    video.online = video.psnr.map((p, i) => fusedScore(p, video.dist[i], stream.calibration));
    video.smooth = ema(video.online, stream.ema_alpha);
  }
}

function runVideo(stream, name, threshold, k) {
  const video = stream.videos[name];
  const alerts = persistenceAlerts(video.smooth, threshold, k);
  const shifted = alerts.map(([a, b, c]) => [a + stream.offset, b + stream.offset, c + stream.offset]);
  return { alerts, shifted, metrics: alertMetrics(shifted, video.labels, stream.fps) };
}

function runDataset(stream, threshold, k) {
  const total = { alerts: 0, false_alarms: 0, events: 0, events_detected: 0, normal_seconds: 0 };
  for (const name of Object.keys(stream.videos)) {
    const { alerts, metrics } = runVideo(stream, name, threshold, k);
    total.alerts += alerts.length;
    for (const key of ["false_alarms", "events", "events_detected", "normal_seconds"]) total[key] += metrics[key];
  }
  return total;
}

/* ------------------------------------------------------------------ helpers */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value;
    else node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}
function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
const fmt = (v, d = 2) => Number(v).toFixed(d);
const pctLabel = (p) => "P" + String(Number(p));
const stream = () => state.streams[state.ds];
const currentK = () => framesFor(state.pers, stream().fps);

function segmented(container, options, current, onPick) {
  container.replaceChildren();
  for (const { value, label } of options) {
    const button = el("button", { type: "button", "aria-pressed": String(value === current), text: label });
    button.addEventListener("click", () => {
      for (const b of container.children) b.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
      onPick(value);
    });
    container.append(button);
  }
}

function tile(label, value, sub) {
  return el("div", { class: "tile" }, [
    el("div", { class: "tile-label", text: label }),
    el("div", { class: "tile-value", text: value }),
    sub ? el("div", { class: "tile-sub", text: sub }) : null,
  ]);
}

/* ------------------------------------------------------------------ static sections */
function renderHero() {
  const N = state.site.numbers;
  const kpis = [
    [N.aucPedPredMemTwo, "frame AUC (%), Ped2 prediction with memory, 2 epochs", `paper: ${N.paperPedPredMem}`],
    [N.seedGainMean, `mean memory gain (AUC pts) over ${N.seedCount} seeds`, "inside seed noise"],
    [N.onlinePedPrice, "AUC points paid to score Ped2 live, frame by frame", `Avenue: ${N.onlineAvenuePrice}`],
    [N.fpsEndToEnd, "frames/s end to end on a laptop GPU, video in, alerts out", "real time for both datasets"],
  ];
  $("kpis").replaceChildren(...kpis.map(([v, l, n]) => el("div", { class: "kpi" }, [
    el("div", { class: "kpi-value", text: v }), el("div", { class: "kpi-label", text: l }),
    el("div", { class: "kpi-note", text: n })])));
  $("build-id").textContent = `built ${state.site.generated}`;
  $("provenance").textContent = `Data built ${state.site.generated} by scripts/build_site.py from results/ and the report's `
    + "generated numbers; the PDFs and this page share one source of numbers.";
  for (const d of state.site.downloads) {
    const id = d.file.includes("viva") ? "size-viva" : "size-report";
    $(id).textContent = `${(d.bytes / 1048576).toFixed(1)} MB`;
  }
}

function renderFindings() {
  const N = state.site.numbers;
  const cards = [
    ["", "Memory wins at two epochs", `${N.memGainMin} to ${N.memGainMax}`,
      "AUC points in all four matched memory/no-memory pairs, seed 2020."],
    ["warn", "…but not beyond seed noise", N.seedGainMean,
      `mean gain over ${N.seedCount} seeds (memory ${N.seedMemMean} ± ${N.seedMemSd}, none ${N.seedNomemMean} ± ${N.seedNomemSd}). `
      + `At 20 epochs the order flips: ${N.aucPedPredMemTwenty} vs ${N.aucPedPredNomemTwenty}.`],
    ["warn", "The memory learned layout", `${N.memItemsUsed} / ${N.memItemsTotal}`,
      `items used, in identical proportions for normal and abnormal frames; distance alone scores ${N.lambdaZeroAuc} on Ped2.`],
    ["", "PSNR carries the score", N.lambdaOneAuc,
      `AUC from prediction PSNR alone on Ped2, against ${N.lambdaDefaultAuc} fused (test-set observation; the paper's λ is kept).`],
    ["deploy", "Going live has a price", N.onlinePedPrice,
      `AUC points on Ped2 and ${N.onlineAvenuePrice} on Avenue when per-video min-max is replaced by fixed calibration.`],
    ["deploy", "Real time on a laptop GPU", `${N.fpsEndToEnd} fps`,
      `end to end, video in and alerts out; the model alone runs at ${N.fpsMemFp} (fp32) and ${N.fpsMemHalf} (fp16) frames/s.`],
  ];
  $("findings").replaceChildren(...cards.map(([kind, title, big, text]) => el("div", { class: `finding ${kind}` }, [
    el("h4", { text: title }), el("div", { class: "big", text: big }), el("p", { text: text })])));
}

function renderTable(table, headers, rows, numeric) {
  const head = el("tr", {}, headers.map((h, i) => el("th", { class: numeric.has(i) ? "num" : "", text: h })));
  const body = rows.map((row) => el("tr", {}, row.map((cell, i) => {
    let text = cell === null || cell === undefined ? "–" : String(cell);
    let cls = numeric.has(i) ? "num" : "";
    if (headers[i].includes("paper") && typeof cell === "number") text = cell.toFixed(1);
    if (headers[i].startsWith("Gap") && typeof cell === "number") {
      text = (cell > 0 ? "+" : cell < 0 ? "−" : "") + Math.abs(cell).toFixed(2);
      cls += cell < 0 ? " neg" : " pos";
    }
    return el("td", { class: cls, text });
  })));
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, body));
}

function renderStatic() {
  const s = state.site;
  renderTable($("headline"), s.headline.headers, s.headline.rows, new Set([3, 4, 5, 6]));
  renderTable($("speed"), s.speed.headers, s.speed.rows, new Set([2, 3]));
  $("notrun").replaceChildren(...s.not_run.map(([item, why]) => el("li", {}, [el("b", { text: item }), el("span", { text: ` · ${why}` })])));
  const groups = [{ value: "all", label: "All" }, { value: "evidence", label: "Experiments" },
                  { value: "memory", label: "Memory and localisation" }];
  segmented($("fig-filter"), groups, "all", renderGallery);
  renderGallery("all");
}

function renderGallery(group) {
  const figures = state.site.figures.filter((f) => group === "all" || f.group === group);
  $("gallery").replaceChildren(...figures.map((f) => {
    const button = el("button", { class: "fig", type: "button", "aria-label": `Enlarge: ${f.title}` }, [
      el("img", { src: f.file, alt: f.title, loading: "lazy" }),
      el("span", { class: "fig-title", text: f.title }), el("span", { class: "fig-cap", text: f.caption })]);
    button.addEventListener("click", () => openLightbox(f));
    return button;
  }));
}

function openLightbox(figure) {
  $("lb-img").src = figure.file;
  $("lb-img").alt = figure.title;
  $("lb-cap").textContent = `${figure.title}. ${figure.caption}`;
  $("lightbox").hidden = false;
  $("lb-close").focus();
}

/* ------------------------------------------------------------------ replay controls */
function percentileKeys() {
  return Object.keys(stream().calibration.percentiles).sort((a, b) => Number(a) - Number(b));
}

function setupControls() {
  segmented($("ds-seg"), [{ value: "ped2", label: "UCSD Ped2" }, { value: "avenue", label: "CUHK Avenue" }],
    state.ds, (ds) => { state.ds = ds; state.video = Object.keys(stream().videos)[0]; state.pct = "99.5"; syncControls(); });
  segmented($("speed-seg"), SPEEDS.map((s) => ({ value: s, label: `${s}×` })), state.speed, (s) => { state.speed = s; });
  $("video").addEventListener("change", (e) => { state.video = e.target.value; resetReplay(); });
  $("pct").addEventListener("change", (e) => {
    state.pct = e.target.value;
    if (state.pct !== "custom") state.thr = Number(stream().calibration.percentiles[state.pct]);
    onSettingsChanged();
  });
  $("thr").addEventListener("input", (e) => {
    state.thr = Number(e.target.value);
    state.pct = "custom";
    $("pct").value = "custom";
    onSettingsChanged();
  });
  $("play").addEventListener("click", togglePlay);
  $("restart").addEventListener("click", () => { resetReplay(); play(); });
  $("toend").addEventListener("click", () => { pause(); state.t = state.replay.n - 1; state.tf = state.t; updateReplay(); });
  $("show-offline").addEventListener("change", (e) => { state.showOffline = e.target.checked; drawChart(); });
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !["INPUT", "SELECT", "BUTTON", "TEXTAREA"].includes(document.activeElement.tagName)) {
      e.preventDefault(); togglePlay();
    }
    if (e.key === "Escape") $("lightbox").hidden = true;
  });
  $("lb-close").addEventListener("click", () => { $("lightbox").hidden = true; });
  $("lightbox").addEventListener("click", (e) => { if (e.target.id === "lightbox") $("lightbox").hidden = true; });
  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawChart, 120); });
}

function syncControls() {
  const st = stream();
  $("video").replaceChildren(...Object.entries(st.videos).map(([name, v]) => {
    const abnormal = v.labels.filter((x) => x === 1).length;
    const kind = abnormal === 0 ? "all normal" : abnormal === v.labels.length ? "all abnormal" : "normal + abnormal";
    return el("option", { value: name, text: `Video ${name} · ${kind}` });
  }));
  $("video").value = state.video;
  $("pct").replaceChildren(...percentileKeys().map((p) => el("option", { value: p,
    text: `${pctLabel(p)} of normal scores${p === st.calibration.default_percentile ? " (default)" : ""}` })),
    el("option", { value: "custom", text: "Custom (slider)" }));
  if (state.pct !== "custom") state.thr = Number(st.calibration.percentiles[state.pct]);
  $("pct").value = state.pct;
  segmented($("pers-seg"), st.persistence_seconds.map((s) => ({ value: s,
    label: `${s} s · ${framesFor(s, st.fps)} fr` })), state.pers, (s) => { state.pers = s; onSettingsChanged(); });
  renderSteps();
  onSettingsChanged();
}

function onSettingsChanged() {
  $("thr").value = state.thr;
  $("thr-val").textContent = fmt(state.thr, 3);
  renderOperating();
  resetReplay(true);
}

function renderSteps() {
  const st = stream(), c = st.calibration;
  const steps = [
    `PSNR of the predicted frame, scaled to [0, 1] with bounds <span class="mono">${fmt(c.psnr_low)}–${fmt(c.psnr_high)} dB</span>
     measured on normal training videos ${c.source_videos.join(" and ")}, then clipped.`,
    `Mean query-to-nearest-memory-item distance, scaled with <span class="mono">${c.distance_low.toExponential(2)}–${c.distance_high.toExponential(2)}</span>.`,
    `Fused: <span class="mono">S = λ(1 − PSNR′) + (1 − λ)·D′</span>, λ = ${c.lambda}.`,
    `Causal EMA, α = ${st.ema_alpha}: each value uses the current and past frames only.`,
    `Alert when the smoothed score stays ≥ threshold for the persistence window (${st.fps} fps; ${st.dataset === "ped2"
      ? "Ped2 ships as frames, so 15 fps is assumed" : "Avenue's recorded rate"}); it ends below 0.8 × threshold.`,
    `The benchmark's offline protocol instead min-max normalises each whole video, which a live detector cannot do.`,
  ];
  $("steps").replaceChildren(...steps.map((s) => el("li", { html: s })));
}

/* ------------------------------------------------------------------ replay */
function resetReplay(keepPlaying = false) {
  const st = stream(), video = st.videos[state.video];
  const { alerts, shifted } = runVideo(st, state.video, state.thr, currentK());
  const events = abnormalRuns(video.labels);
  state.replay = {
    n: video.smooth.length, alerts,
    verdicts: shifted.map((a) => (events.some(([s, e]) => overlaps(a[0], a[2], s, e)) ? "event" : "false alarm")),
    events, detectedBy: events.map(([s, e]) => shifted.find((a) => overlaps(a[0], a[2], s, e))),
  };
  state.t = 0; state.tf = 0;
  if (!keepPlaying) pause();
  drawChart();
}

function togglePlay() { (state.playing ? pause : play)(); }
function play() {
  if (state.t >= state.replay.n - 1) { state.t = 0; state.tf = 0; }
  state.playing = true;
  $("play").textContent = "❚❚ Pause";
  $("play").setAttribute("aria-pressed", "true");
  let last = null;
  const step = (ts) => {
    if (!state.playing) return;
    if (last !== null) {
      state.tf += ((ts - last) / 1000) * stream().fps * state.speed;
      const t = Math.min(state.replay.n - 1, Math.floor(state.tf));
      if (t !== state.t) { state.t = t; updateReplay(); }
      if (t >= state.replay.n - 1) { pause(); return; }
    }
    last = ts;
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function pause() {
  state.playing = false;
  $("play").textContent = "▶ Play";
  $("play").setAttribute("aria-pressed", "false");
}

let chart = null;

function drawChart() {
  const host = $("chart");
  const st = stream(), video = st.videos[state.video], n = video.smooth.length;
  const W = Math.max(320, host.clientWidth), H = host.clientHeight || 300;
  const m = { l: 42, r: 16, t: 22, b: 30 };
  const x = (i) => m.l + (n <= 1 ? 0 : (i / (n - 1)) * (W - m.l - m.r));
  const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Anomaly score of ${st.label} test video ${state.video}` });

  const grid = svg("g", { class: "grid" });
  const axis = svg("g", { class: "axis" });
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    grid.append(svg("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
    const label = svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" });
    label.textContent = v.toFixed(2);
    axis.append(label);
  }
  const frames = n + st.offset;
  const stepOptions = [10, 25, 50, 100, 200, 250, 500];
  const tickStep = stepOptions.find((s) => frames / s <= Math.max(4, Math.floor(W / 90))) || 1000;
  for (let f = 0; f <= frames; f += tickStep) {
    const i = f - st.offset;
    if (i < 0) continue;
    axis.append(svg("line", { x1: x(i), x2: x(i), y1: H - m.b, y2: H - m.b + 4 }));
    const label = svg("text", { x: x(i), y: H - m.b + 16, "text-anchor": "middle" });
    label.textContent = f;
    axis.append(label);
  }
  const xTitle = svg("text", { x: 2, y: H - m.b + 16, "text-anchor": "start" });
  xTitle.textContent = "frame";
  const yTitle = svg("text", { x: 2, y: 11, "text-anchor": "start" });
  yTitle.textContent = "anomaly score";
  axis.append(xTitle, yTitle, svg("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
  root.append(grid);

  // ground-truth abnormal spans (score-index space)
  const aligned = video.labels.slice(st.offset);
  for (const [s, e] of abnormalRuns(aligned)) {
    root.append(svg("rect", { x: x(s - 0.5), y: m.t, width: Math.max(1, x(e + 0.5) - x(s - 0.5)),
      height: H - m.t - m.b, fill: COLOR.gt, "fill-opacity": 0.14 }));
  }
  root.append(axis);

  if (state.showOffline) {
    root.append(svg("path", { d: linePath(video.offline, n, x, y), fill: "none", stroke: COLOR.offline,
      "stroke-width": 1.3, "stroke-dasharray": "4 3" }));
  }
  // threshold
  const ty = y(Math.min(1, state.thr));
  root.append(svg("line", { x1: m.l, x2: W - m.r, y1: ty, y2: ty, stroke: COLOR.ink2, "stroke-width": 1.2,
    "stroke-dasharray": "6 4" }));
  const tLabel = svg("text", { x: W - m.r - 2, y: ty - 5, "text-anchor": "end", fill: COLOR.ink2,
    style: "font: 11px var(--sans)" });
  tLabel.textContent = `threshold ${fmt(state.thr, 3)}`;
  root.append(tLabel);

  const alertLayer = svg("g");
  const raw = svg("path", { fill: "none", stroke: COLOR.raw, "stroke-width": 1 });
  const smooth = svg("path", { fill: "none", stroke: COLOR.memory, "stroke-width": 2, "stroke-linejoin": "round" });
  const head = svg("line", { y1: m.t - 6, y2: H - m.b, stroke: COLOR.navy, "stroke-width": 1.2 });
  const headDot = svg("circle", { r: 4.5, fill: COLOR.memory, stroke: "#fff", "stroke-width": 2 });
  const hover = svg("line", { y1: m.t, y2: H - m.b, stroke: COLOR.ink2, "stroke-width": 1, "stroke-opacity": 0, "pointer-events": "none" });
  const capture = svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  root.append(alertLayer, raw, smooth, head, headDot, hover, capture);
  host.replaceChildren(root);

  capture.addEventListener("mousemove", (e) => {
    const box = root.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / (W - m.l - m.r)) * (n - 1))));
    hover.setAttribute("x1", x(i)); hover.setAttribute("x2", x(i)); hover.setAttribute("stroke-opacity", 0.6);
    const tip = $("tooltip");
    tip.hidden = false;
    tip.innerHTML = `<b>frame ${i + st.offset}</b> · ${fmt((i + st.offset) / st.fps, 1)} s<br>`
      + `smoothed score ${fmt(video.smooth[i], 3)}<br>raw calibrated ${fmt(video.online[i], 3)}<br>`
      + `offline min-max ${fmt(video.offline[i], 3)}<br>ground truth: ${aligned[i] ? "abnormal" : "normal"}`;
    tip.style.left = `${Math.min(window.innerWidth - 200, e.clientX + 14)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  capture.addEventListener("mouseleave", () => { $("tooltip").hidden = true; hover.setAttribute("stroke-opacity", 0); });

  chart = { x, y, m, H, W, raw, smooth, head, headDot, alertLayer, video, n };
  renderLegend();
  updateReplay();
}

function linePath(values, upto, x, y) {
  let d = "";
  for (let i = 0; i < upto; i++) d += `${i ? "L" : "M"}${x(i).toFixed(1)},${y(values[i]).toFixed(1)}`;
  return d;
}

function renderLegend() {
  const items = [
    [`<span class="swatch line" style="background:${COLOR.memory}"></span>smoothed score (EMA)`],
    [`<span class="swatch line" style="background:${COLOR.raw}"></span>raw calibrated score`],
    [`<span class="swatch dash"></span>alert threshold`],
    [`<span class="swatch" style="background:${COLOR.gt};opacity:.3"></span>ground truth: abnormal`],
    [`<span class="swatch" style="background:${COLOR.alert}"></span>alert active`],
  ];
  if (state.showOffline) items.push([`<span class="swatch dash" style="border-top-color:${COLOR.offline}"></span>offline min-max score`]);
  $("legend").replaceChildren(...items.map(([h]) => el("li", { html: h })));
}

function updateReplay() {
  if (!chart) return;
  const { x, y, m, H, raw, smooth, head, headDot, alertLayer, video } = chart;
  const t = state.t, st = stream(), r = state.replay;
  raw.setAttribute("d", linePath(video.online, t + 1, x, y));
  smooth.setAttribute("d", linePath(video.smooth, t + 1, x, y));
  head.setAttribute("x1", x(t)); head.setAttribute("x2", x(t));
  headDot.setAttribute("cx", x(t)); headDot.setAttribute("cy", y(video.smooth[t]));

  alertLayer.replaceChildren();
  const visible = r.alerts.map((a, i) => ({ a, i })).filter(({ a }) => a[1] <= t);
  for (const { a } of visible) {
    const end = Math.min(a[2], t);
    alertLayer.append(svg("rect", { x: x(a[0] - 0.5), y: m.t - 14, width: Math.max(2, x(end + 0.5) - x(a[0] - 0.5)),
      height: 8, rx: 2, fill: COLOR.alert }));
    alertLayer.append(svg("rect", { x: x(a[0] - 0.5), y: m.t, width: Math.max(1, x(end + 0.5) - x(a[0] - 0.5)),
      height: H - m.t - m.b, fill: COLOR.alert, "fill-opacity": 0.07 }));
    alertLayer.append(svg("line", { x1: x(a[1]), x2: x(a[1]), y1: m.t - 14, y2: H - m.b, stroke: COLOR.alert,
      "stroke-width": 1, "stroke-dasharray": "2 2" }));
  }

  // banner
  const active = visible.find(({ a }) => t <= a[2]);
  const done = t >= r.n - 1;
  const banner = $("banner");
  if (active) {
    banner.className = "banner alert";
    $("banner-text").textContent = `ALERT · persistent anomaly since frame ${active.a[0] + st.offset}`;
  } else if (done) {
    banner.className = "banner done";
    $("banner-text").textContent = `REPLAY COMPLETE · ${r.alerts.length} alert${r.alerts.length === 1 ? "" : "s"}`;
  } else if (t === 0 && !state.playing) {
    banner.className = "banner idle";
    $("banner-text").textContent = "READY · press Play";
  } else {
    banner.className = "banner ok";
    $("banner-text").textContent = "NOMINAL · monitoring";
  }

  // live tiles
  const frame = t + st.offset, total = video.labels.length;
  const detected = r.detectedBy.filter((a) => a && a[1] - st.offset <= t).length;
  $("live-tiles").replaceChildren(
    tile("Frame", `${frame} / ${total - 1}`, `${fmt(frame / st.fps, 1)} s at ${st.fps} fps`),
    tile("Smoothed score", fmt(video.smooth[t], 3), `threshold ${fmt(state.thr, 3)}`),
    tile("Alerts raised", String(visible.length), `of ${r.alerts.length} in this video`),
    tile("Events detected", `${detected} / ${r.events.length}`, r.events.length ? "ground-truth intervals" : "no abnormal interval"),
  );
  renderAlertLog(visible, done);
}

let lastLogCount = 0;
function renderAlertLog(visible, done) {
  const st = stream(), r = state.replay, t = state.t;
  const headers = ["#", "Start", "Raised", "End", "Duration", "Verdict"];
  const rows = visible.map(({ a, i }) => {
    const ended = t >= a[2];
    const verdict = !ended ? el("span", { class: "tag active", text: "ACTIVE" })
      : el("span", { class: `tag ${r.verdicts[i] === "event" ? "hit" : "fa"}`, text: r.verdicts[i] === "event" ? "EVENT" : "FALSE ALARM" });
    const tr = el("tr", {}, [
      el("td", { text: String(i + 1) }),
      el("td", { class: "num", text: String(a[0] + st.offset) }),
      el("td", { class: "num", text: String(a[1] + st.offset) }),
      el("td", { class: "num", text: ended ? String(a[2] + st.offset) : "…" }),
      el("td", { class: "num", text: `${fmt((Math.min(a[2], t) - a[0] + 1) / st.fps, 1)} s` }),
      el("td", {}, verdict),
    ]);
    if (i >= lastLogCount) tr.className = "fresh";
    return tr;
  });
  lastLogCount = visible.length;
  $("alert-log").replaceChildren(
    el("thead", {}, el("tr", {}, headers.map((h, i) => el("th", { class: i && i < 5 ? "num" : "", text: h })))),
    el("tbody", {}, rows.length ? rows : el("tr", {}, el("td", { colspan: 6, text: done
      ? "No alert in this video at this setting." : "No alert yet." }))));
  $("alert-note").textContent = `Frames are video frame indices; the first ${st.offset} frames of each video cannot be `
    + "scored by the prediction model. An alert is an EVENT if it overlaps a ground-truth abnormal interval.";
}

/* ------------------------------------------------------------------ operating point */
function loggedRow(ds, pct, pers) {
  return state.site.operating_logged.find((r) => r.dataset === ds && Number(r.threshold_percentile) === Number(pct)
    && Number(r.persistence_seconds) === Number(pers));
}

function renderOperating() {
  const st = stream(), k = currentK();
  const total = runDataset(st, state.thr, k);
  const hours = total.normal_seconds / 3600;
  $("op-tiles").replaceChildren(
    tile("Events detected", `${total.events_detected} / ${total.events}`, `${fmt(100 * total.events_detected / total.events, 0)} % recall`),
    tile("False alarms", String(total.false_alarms), "alerts overlapping no event"),
    tile("Normal footage", `${fmt(total.normal_seconds, 0)} s`, "all normal test frames"),
    tile("False alarms / hour", fmt(hours ? total.false_alarms / hours : 0, 0), "proxy: little normal footage"),
    tile("Alerts", String(total.alerts), `${st.label}, ${Object.keys(st.videos).length} videos`),
  );
  const logged = state.pct === "custom" ? null : loggedRow(state.ds, state.pct, state.pers);
  if (logged) {
    const same = Number(logged.events_detected) === total.events_detected && Number(logged.false_alarms) === total.false_alarms
      && Number(logged.alerts) === total.alerts;
    $("op-logged").innerHTML = `${same ? "✓ Matches" : "✗ Differs from"} the logged row in <span class="mono">results/analysis/operating_curve.csv</span>: `
      + `${logged.events_detected}/${logged.events} events, ${logged.false_alarms} false alarms, ${logged.alerts} alerts.`;
  } else {
    $("op-logged").textContent = "Custom threshold: computed live in the browser; there is no logged row for it.";
  }

  // matrix
  const pers = st.persistence_seconds;
  $("matrix-title").textContent = `${st.label}: events detected · false alarms, by threshold and persistence`;
  const head = el("tr", {}, [el("th", { text: "Threshold" }), ...pers.map((s) => el("th", { text: `${s} s (${framesFor(s, st.fps)} frames)` }))]);
  const rows = percentileKeys().map((p) => el("tr", {}, [
    el("th", { text: `${pctLabel(p)}${p === st.calibration.default_percentile ? " · default" : ""}` }),
    ...pers.map((s) => {
      const res = matrixCell(st, p, s);
      const cell = el("td", { class: state.pct === p && state.pers === s ? "sel" : "", tabindex: "0",
        "aria-label": `${pctLabel(p)}, ${s} s: ${res.events_detected} of ${res.events} events, ${res.false_alarms} false alarms` }, [
        el("span", { class: "ev", text: `${res.events_detected}/${res.events}` }),
        el("span", { class: `fa ${res.false_alarms ? "some" : ""}`, text: `${res.false_alarms} FA` })]);
      const pick = () => { state.pct = p; state.pers = s; syncControls(); };
      cell.addEventListener("click", pick);
      cell.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
      return cell;
    })]));
  $("matrix").replaceChildren(el("thead", {}, head), el("tbody", {}, rows));
}

const matrixCache = {};
function matrixCell(st, p, s) {   // independent of the slider, so computed once per cell
  const key = `${st.dataset}|${p}|${s}`;
  if (!(key in matrixCache)) matrixCache[key] = runDataset(st, Number(st.calibration.percentiles[p]), framesFor(s, st.fps));
  return matrixCache[key];
}

function selfCheck() {
  let ok = 0;
  const failures = [];
  for (const row of state.site.operating_logged) {
    const st = state.streams[row.dataset];
    const k = framesFor(Number(row.persistence_seconds), st.fps);
    const res = runDataset(st, Number(row.threshold), k);
    const same = k === Number(row.persistence_frames) && res.alerts === Number(row.alerts)
      && res.false_alarms === Number(row.false_alarms) && res.events === Number(row.events)
      && res.events_detected === Number(row.events_detected);
    if (same) ok += 1; else failures.push(`${row.dataset} P${Number(row.threshold_percentile)} ${row.persistence_seconds} s`);
  }
  const total = state.site.operating_logged.length;
  const box = $("selfcheck");
  box.className = `selfcheck ${ok === total ? "ok" : "bad"}`;
  box.innerHTML = ok === total
    ? `✓ Self-check passed: this page's JavaScript re-implementation of the pipeline reproduces all ${total} logged operating points `
      + `in <span class="mono">results/analysis/operating_curve.csv</span> exactly (alerts, events detected, false alarms, persistence frames).`
    : `✗ Self-check: ${ok} of ${total} logged operating points reproduced. Differences: ${failures.join(", ")}.`;
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  try {
    const [site, ped2, avenue] = await Promise.all(
      ["data/site.json", "data/stream_ped2.json", "data/stream_avenue.json"].map((u) => fetch(u).then((r) => {
        if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`);
        return r.json();
      })));
    state.site = site;
    state.streams = { ped2, avenue };
    prepareStream(ped2);
    prepareStream(avenue);
    renderHero();
    renderFindings();
    renderStatic();
    setupControls();
    syncControls();
    selfCheck();
  } catch (error) {
    $("banner-text").textContent = "DATA UNAVAILABLE";
    $("selfcheck").className = "selfcheck bad";
    $("selfcheck").textContent = `Could not load the result data (${error.message}). If you opened the file directly, `
      + "serve the folder over HTTP, for example: python -m http.server -d docs";
  }
}
boot();
