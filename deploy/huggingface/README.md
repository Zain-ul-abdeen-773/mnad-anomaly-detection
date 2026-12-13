---
title: MNAD-SA anomaly API
emoji: 🎥
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Memory-guided video anomaly detection with streaming alerts
---

# MNAD-SA scoring API

A re-implementation of MNAD (Park et al., CVPR 2020) with a streaming alert layer, served on CPU.
This Space is deployed automatically from the project's GitHub repository by the `API image`
workflow; do not edit it here.

* `GET /health`: status and the models loaded
* `GET /api/models`: the production models, their versions and benchmark AUCs
* `POST /api/score` (multipart: `file`, `model`, `percentile`, `persistence`): starts a job
* `GET /api/jobs/<job>`: progress, then the per-frame scores, the alerts and links to the
  annotated video, the score curve and the alert crops
* `GET /docs`: interactive API documentation

Each model is trained on one fixed camera (UCSD Ped2 or CUHK Avenue). Footage from any other
camera is out of distribution and its scores are not meaningful without retraining and
recalibration. Clips are cut to their first 150 frames; on this hardware a clip of that length
takes about two minutes to score.
