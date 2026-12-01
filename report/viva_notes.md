# Viva preparation

These are method-level answers. Any question about experimental results must be
answered from a generated `results/` file. No experiment has been run yet, so
results are **not run**.

### Why is this unsupervised, and why not train a classifier?

Anomalies are rare and varied, and labels for every possible abnormal event are
not available. MNAD learns the distribution of normal footage and treats
unfamiliar or poorly predicted observations as suspicious.

### What is wrong with a plain autoencoder?

A high-capacity autoencoder may reconstruct abnormal frames well too, making
reconstruction error a weak anomaly signal. MNAD restricts the latent normal
patterns available to the decoder with a small memory.

### What does the memory do?

It stores ten normalized prototype vectors. Each latent query retrieves a
similarity-weighted combination of memory items; the decoder receives both the
query and retrieved pattern.

### Explain memory read and update.

Read uses a softmax over item similarities and computes a weighted sum. Update
assigns each query to its most similar item, weights queries per item, adds the
weighted updates, then renormalizes each item.

### Why are there two extra losses?

Compactness pulls each query toward its nearest memory item. Separateness uses a
triplet margin so the nearest item is closer than the second nearest; this
discourages memory items from collapsing together.

### Why is the memory small?

A small set of prototypes represents common normal patterns without giving the
decoder an unrestricted lookup table that could reproduce unusual observations.

### Why is memory not trained by backpropagation?

Memory items are registered buffers rather than optimizer parameters. They move
only through the explicit update rule; retrieved read weights are detached.

### What are the two parts of the anomaly score?

The score combines inverse PSNR (poor reconstruction or prediction) and
feature-space distance to the nearest memory item. Both are normalized per
video in the benchmark evaluator.

### Why normalize per video?

The score ranges can differ between camera sequences. Per-video min-max
normalization matches the specified benchmark protocol before concatenating
frame scores for AUC.

### Why update test-time memory only below gamma?

An abnormal frame should not be incorporated into the normality memory. The
regular reconstruction/prediction error is used as a gate; only sufficiently
normal-looking frames may update it.

### Reconstruction versus prediction?

Reconstruction takes one frame and reproduces it without skip connections.
Prediction takes four context frames and predicts the fifth with skip
connections. Prediction can exploit temporal context, but its results must be
measured rather than assumed.

### What is frame-level AUC?

Area under the ROC curve across score thresholds, using one normal/abnormal
label per scored frame.

### Why might our AUC differ from the paper?

Possible measured causes include the shorter training schedule, implementation
details, data preparation and seed. **Our AUC is not run yet**; compare only
values from this project's result files.

### What did the extension add, and why is it training-free?

MNAD-SA adds spatial local scoring, causal temporal smoothing, calibration,
persistence alerts and localization around the existing model outputs. These
post-processing components do not change model weights; their effect remains
**not run** until the same checkpoint is evaluated with and without them.

### How do you know there is no test leakage?

Training and normal-only calibration paths point to `training/`; benchmark
labels and `testing/` frames are used by evaluation only. Any sweep that uses
test AUC for comparison is explicitly labelled as a test-set sweep.

### What are the weaknesses?

The method is scene-specific, can react to lighting/noise shifts, may flag rare
but harmless activity, and benchmark false-alarms-per-hour estimates are noisy.
No project-specific failure analysis has been run yet.

### What is the real-time claim?

Report measured end-to-end FPS and latency on the named hardware. Until those
measurements exist, real-time performance is **not run** and no target-platform
claim is made.
