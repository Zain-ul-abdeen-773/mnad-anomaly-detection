/* MNAD-SA streaming pipeline, shared by the web app (browser) and the test
 * suite (Node: tests/unit/test_web_app_parity.py). Each function mirrors the
 * Python that produced the logged results:
 *   scale/fusedScore  -> src/ext/online_score.py       ScoreCalibration.score
 *   ema               -> src/ext/persistence.py         smooth_ema
 *   persistenceAlerts -> src/ext/persistence.py         persistence_alerts (release = 0.8 x threshold)
 *   alertMetrics      -> src/ext/adaptive_threshold.py  alert_metrics
 *   framesFor         -> scripts/run_offline_analyses.py k = max(1, round(seconds * fps))
 */
"use strict";
(function (root) {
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


  const api = { scale, fusedScore, ema, persistenceAlerts, abnormalRuns, overlaps, alertMetrics,
                roundHalfEven, framesFor };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.MNADPipeline = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
