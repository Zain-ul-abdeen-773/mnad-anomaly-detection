# Viva notes

The full guide is **[`viva_prep_guidebook.pdf`](viva_prep_guidebook.pdf)**: the 60-second pitch, a page of
numbers, five equations to write on a board, 45 question cards with evidence, and the trap questions.
Its source is `latex/viva_guidebook.tex`. It reads its numbers from the same generated file as the
report, so the two cannot disagree. This page is the short version.

## The pitch (60 seconds)

Video anomaly detection has to learn from normal footage only. We re-implemented MNAD, which adds a memory
of ten normal prototypes to a frame-prediction network, and trained all eight memory/no-memory models on
Ped2 and Avenue. At two epochs the memory wins all four pairs (+1.45 to +3.60 AUC), 0.5–4.6 points below
the paper. But across three seeds the memory is 1.05 points behind on average, at 20 epochs it loses
(90.76 vs 94.84), and only 3 of 10 memory items are used, identically for normal and abnormal frames: it
learned scene layout. For the FYP we built MNAD-SA, a causal calibrated streaming detector with persistence
alerts and crops. Going live costs 7.74 AUC points on Ped2 and gains 1.63 on Avenue. It runs at 32.2
frames/s end to end on a laptop GPU.

## The brief's questions, short answers

| Question | Answer, with evidence |
|---|---|
| Why unsupervised, not a classifier? | Anomalies are rare and open-ended; the model learns normal only (report §1). |
| Weakness of a plain autoencoder? | It generalises to anomalies too, so the error gap shrinks; MNAD adds normal prototypes (§1–2). |
| Role of the memory? | Ten L2-normalised prototypes; each query reads a softmax-weighted mix, concatenated with the query (Eq. 1). |
| How is it updated, why no backprop? | Weighted average of the queries assigned to each item, renormalised; keeps items as normal features and allows label-free test-time updates (Eq. 2). |
| Why two losses? | Compactness pulls queries onto items; separateness (triplet, margin 1) keeps items distinct (Eq. 3). |
| Why M = 10? | The paper's value; A2 not run. Only 3 of 10 are used on Ped2 (E3). |
| Two parts of the score? | PSNR and query-to-item distance, per-video min-max, λ = 0.6 (pred) / 0.7 (recon) (Eq. 4). |
| Why per-video min-max? | Benchmark protocol; impossible live, and it costs 0.8–3.3 AUC on Ped2 (Table 8). |
| What does γ do? | Test-time update only when the regular score ≤ 0.01; freezing costs 1.69 AUC (A5). |
| Reconstruction vs prediction? | Prediction (4 frames, U-Net skips) models motion and scores higher; reconstruction has no skips so it cannot copy the input. |
| Frame-level AUC? | Threshold-free ranking of all test frames; robust to Ped2's 82 % abnormal frames. |
| Why does your AUC differ from the paper? | 2 epochs vs 60, seed noise ≈ 2.5 points, code-vs-paper details (Table 1). |
| Training-free extensions? | E1, E2, E3, E4, E12, A4, A5, A7, A9, fp16, online price and the operating curve all use the existing checkpoints. |
| No test leakage? | Training reads only `training/`; last-epoch checkpoints; calibration on training videos 01–02; defaults fixed before any test sweep. |
| Weaknesses? | Short budget, mostly single seed, false-alarm rates rest on 24 s / 458 s of normal footage. |
| Cosine annealing? | LR follows a half cosine to zero over T_max epochs; with T_max = 2 it halves in epoch 2, which flatters the 2-epoch memory run (A10). |
| Real-time claim? | 67.4 fps fp32, 105.7 fp16, 32.2 fps end to end on an RTX 4050 laptop; CPU 0.9 fps; Jetson not run. |
