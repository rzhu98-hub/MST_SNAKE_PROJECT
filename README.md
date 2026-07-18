# MST density-snake detection

This repository detects rotating density-snake candidates in the 11-chord
far-infrared (FIR) interferometer on Madison Symmetric Torus **tokamak**
discharges. Version 3 is the supported research path. It follows the
radial-contour observable in Schmall et al. (2025) and keeps weak labels separate
from expert evidence. The supervised benchmark uses shot-disjoint splits;
all-shot discovery is exploratory, and the current splits are not
campaign-disjoint.

The original v1/v2 pipeline remains in the repository for provenance. Its reported
scores are not scientific accuracy estimates and its regression outputs should not
be used. See [`V3_FINDINGS.md`](V3_FINDINGS.md) for the paper and code audit.

## What the detector measures

The published FIR diagnostic uses vertical, line-integrated density chords over a
major-radius span of 1.18 to 1.93 m. The local HDF5 files omit the hardware
geometry, so the current implementation assigns nominal, evenly spaced radii over
that span. A snake appears as a density maximum whose inboard and outboard
85%-of-peak contours oscillate in radius. The paper-aligned weak teacher fits those
two contour trajectories in sliding 1 ms windows, checks nominal-coordinate
amplitude, frequency, offset, uncertainty, fit quality, and mutual
phase/frequency agreement, then joins continuous qualifying fits into events.
Radial amplitudes and widths remain provisional until the lab supplies the exact
channel geometry and calibration.

FIR motion is useful evidence, but FIR alone cannot prove the full helical
\(m/n=1/1\) identity. Magnetic and other diagnostics are needed for that stronger
claim.

## V3 pipeline

```text
paper_detector.py       Schmall-style 85% radial-contour weak teacher
v3_pipeline.py          hashed label cache, window rebuild, split, train, report
cnn_v3.py               compact detection-only, two-scale CNN
training_v3.py          grouped train/calibration/test and frozen evaluation
annotations.py          strict expert-event schema; unknown is not negative
annotations/events.csv  publication-derived and expert-reviewed evidence intervals
visualize_v3.py         canonical-shot candidate-score and FIR diagnostic plot
ground_truth_workflow.py blinded two-reviewer queue, validation, adjudication
event_characterization.py interpretable event dynamics and uncertainty
discovery_v3.py          all-shot candidate catalog, clusters, and outliers
self_supervised_v3.py    label-free masked FIR representation learning
synthetic_benchmark.py   controlled failure-mode stress tests (not real truth)
tests/                  physics, data, model, metric, and provenance tests
mark2/                  legacy v2 implementation retained for comparison
```

Important design choices:

- Pre-plasma baselines are removed per chord, followed by one robust scale for the
  whole shot; relative chord amplitudes are preserved.
- CNN windows are 6 ms with a central 2 ms branch and a 0.25 ms stride.
- The task is event detection only. Unreliable frequency, phase, width, amplitude,
  and coherence regression heads were removed.
- Ambiguous weak-label boundaries are discarded during training. Easy off-plasma
  negatives are thinned deterministically.
- Splits are by shot: 37 training, 7 calibration, and 9 test shots. Early stopping,
  score calibration, and threshold selection use calibration only. Within one
  training run, test is first consumed after those choices are frozen; the
  repository cannot make a repeatedly inspected development split prospectively
  untouched.
- The publication shot `fir_1201103019` is held out from CNN fitting, early
  stopping, and threshold selection. It is not a blind case: its published event
  informed the paper-detector validation and project design.

## Install

Python 3.11 is the tested environment. From this directory:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
# Install the appropriate CPU or CUDA PyTorch wheel first when needed.
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The 53 HDF5 files remain local in `../fir_snakes/`. Their current schema contains
only `data` and `time`; it does not contain units, channel coordinates, magnetic
diagnostics, equilibrium, sawtooth times, or expert labels. See
[`LITERATURE_AND_DATA.md`](LITERATURE_AND_DATA.md) for verified data-access routes
and the exact lab-side metadata/diagnostic request.

## Reproduce

From this directory in PowerShell:

```powershell
# Run the paper detector on the publication shot
.venv\Scripts\python.exe paper_detector.py ..\fir_snakes\fir_1201103019.hdf5 --json

# Rebuild all paper-aligned weak events with data fingerprints
.venv\Scripts\python.exe v3_pipeline.py label

# Inspect the weak-teacher corpus
.venv\Scripts\python.exe v3_pipeline.py summarize

# Rebuild CNN windows from verified shots, train, freeze threshold, test once
.venv\Scripts\python.exe v3_pipeline.py train

# Apply the exact frozen checkpoint/report pair to one or more unseen FIR files
.venv\Scripts\python.exe v3_pipeline.py predict `
  ..\fir_snakes\fir_1201103019.hdf5 `
  --output results\v3\prediction_example.json `
  --probabilities results\v3\prediction_example_probabilities.npz

# Plot the frozen publication-shot diagnostic
.venv\Scripts\python.exe visualize_v3.py

# Build the blinded 53-shot expert-review package (first build only)
.venv\Scripts\python.exe ground_truth_workflow.py build --quiet

# Characterize all contour events and cluster continuous CNN candidates
.venv\Scripts\python.exe discovery_v3.py

# Learn label-free FIR embeddings; final local run used 100 epochs
.venv\Scripts\python.exe self_supervised_v3.py --epochs 100 --patience 12 --batch-size 256

# Run controlled positive and nuisance surrogates through the frozen detector
.venv\Scripts\python.exe synthetic_benchmark.py --repeats 8

# Run the complete software test suite
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The default training outputs are:

- `checkpoints/v3_best_model.pt`
- `results/v3/weak_teacher_events.json`
- `results/v3/training_report.json`
- `results/v3/canonical_shot_diagnostic.png` after running the visualizer
- `results/v3/expert_review/` for blinded queues, reviewer files, and raw-FIR figures
- `results/v3/discovery/` for event/candidate tables and the discovery report
- `checkpoints/v3_ssl_autoencoder.pt` and
  `results/v3/self_supervised_embeddings.npz` for the label-free representation

The JSON cache records the detector configuration and SHA-256 numerical fingerprint
of every HDF5 shot. Training rebuilds windows and verifies those hashes rather than
trusting an opaque positional pickle. The checkpoint/report also record hashes of
the executable V3 sources, git commit/dirty state, model constructor settings, and
Python/NumPy/PyTorch/CUDA/device versions. Frozen prediction verifies the
checkpoint/report byte binding, model-state hash, metadata contract, and every
inference-source hash before reading a shot. It does not read weak-label caches,
annotations, or publication intervals, and it refuses threshold/window/duration
overrides. Its outputs are weak-teacher-calibrated candidate scores, not calibrated
probabilities that an event is an expert-confirmed physical snake.

### Precision-oriented operating point

The default threshold maximizes F1 on calibration shots. A second model/report can
be frozen at a higher *calibration weak-teacher-agreement* precision constraint,
when such a threshold exists, without touching the default artifacts:

```powershell
.venv\Scripts\python.exe v3_pipeline.py train --minimum-precision 0.99 `
  --checkpoint checkpoints/v3_precision99.pt `
  --report results/v3/training_report_precision99.json
```

This is an operating point fitted on the same calibration weak labels, not a
guarantee of 99% precision on held-out weak labels and not a claim of 99%
scientific precision. Completed expert `no_snake` intervals are necessary for
identifying false positives, but they are not sufficient: precision requires a
representative, prospectively frozen expert-labeled evaluation set in which every model prediction
is assessed, with positive/negative denominators, uncertainty, and ambiguous or
excluded cases reported.

## Frozen V3 result (stale values pending artifact regeneration)

The values in this subsection came from legacy schema-v1 artifacts and are retained
only as a regeneration checkpoint. They must not be cited as results of the current
schema-v2 code. Calibration values are score-calibration/threshold-selection
diagnostics on the same shots, not an independent performance estimate.

The prior deterministic seed-42 CUDA run selected epoch 15 and a
weak-teacher-calibrated candidate-score threshold of 0.222928 using calibration
shots only.

| Evaluation | Precision | Recall | F1 | AUPRC | AUROC |
|---|---:|---:|---:|---:|---:|
| Calibration vs weak teacher (7 shots, 1,434 windows) | 0.977 | 0.792 | 0.875 | 0.913 | 0.984 |
| Continuous held-out test vs weak teacher (9 shots, 2,934 windows) | 0.845 | 0.835 | 0.840 | 0.903 | 0.975 |

The continuous test pass evaluates every valid 0.25 ms stride position, without
training-time boundary exclusion or off-plasma thinning. At event level, 8 of 11
weak-teacher intervals matched 9 CNN intervals (precision 0.889, recall 0.727,
F1 0.800; duration IoU 0.720; mean matched IoU 0.721).
For the one publication-derived positive interval, 14.000--17.375 ms, every in-event
CNN centre exceeded the frozen threshold. The best predicted interval was
13.377--17.627 ms (temporal IoU 0.794 and onset error 0.623 ms).

These numbers measure held-out agreement with the weak teacher plus timing coverage
of one published positive. They do **not** establish scientific sensitivity,
specificity, prevalence, or false-positive rate: no independently adjudicated
expert-negative intervals exist yet. The split is shot-disjoint but not
campaign-disjoint—adjacent March 2024 discharges occur in all three partitions—so
even weak-teacher agreement may be optimistic under a new campaign shift.

## Weak-teacher corpus

The current detector finds 66 event intervals in 45 of the 53 supplied shots. The
median interval lasts 3.150 ms and has mean fitted frequency 1.711 kHz. These are
algorithm outputs, not 66 confirmed physical snakes, and this preselected directory
cannot estimate population prevalence.

On `fir_1201103019`, the weak teacher returns 13.990--17.290 ms at
\(1324\pm176\) Hz, compared with the paper's 14.000--17.375 ms and approximately
1.5 kHz.

## Scientist-facing event and latent-feature catalog (stale counts pending regeneration)

`discovery_v3.py` analyzes all 53 shots and writes three CSV tables plus a
provenance-rich JSON report. The legacy frozen artifact yielded 49 continuous CNN
candidates: 46 have temporal IoU at least 0.5 with a paper-contour event and three
partially overlap one. Conversely, 46 of the 66 contour events have strong CNN
overlap, 14 have partial overlap, and six are missed. Because the CNN learned from
that detector, agreement is correlated triage evidence, not independent precision.

Every contour event receives interpretable detector-fit descriptors for
onset/duration, cycle count, frequency and chirp, nominal radial amplitudes and
asymmetry, nominal contour width, and fit quality. Events with enough valid fitted
windows also receive correlation-aware block-bootstrap intervals; shorter or poorly
fitted events retain missing interval fields. These intervals are conditional on the
selected fit windows and do not include detector, geometry, or campaign uncertainty.
The canonical event, for example, has a detector-fit frequency drift of -234.6
Hz/ms with a bootstrap interval of approximately -285 to -179 Hz/ms.

Abrupt FIR density changes are kept as `density_crash_proxy`; they are never called
sawteeth without synchronized magnetic or temperature evidence. A conservative
50%-density floor and 4 ms in-plasma edge guard reduce the current catalog to 79
proxies; 11 of 66 contour events contain one. For seven, qualifying fits assigned to
the same contour event occur on both sides of a proxy timestamp. This does not show
continuous survival through a crash. These are explicitly heuristic, censored FIR
measurements—not validated resilience labels.

The legacy label-free masked-autoencoder representation supported the one-cluster
null model under the post-hoc BIC/size/stability guard recorded in that run report,
despite tempting multi-cluster silhouette scores. This analysis was not registered
externally before data inspection, so the guard must not be described as
preregistered. The legacy result for 49
CNN-selected candidates does **not** support a defensible new subtype claim. The
teacher-supervised embedding and raw-input PCA each select two exploratory groups,
but they remain review/outlier rankings until replicated with independent
diagnostics. This discovery pass pools candidates from CNN train, calibration, and
test roles; it is not a held-out discovery evaluation.

## Label-free representation result (stale values pending regeneration)

The numerical values below describe the legacy two-way schema-v1 run, not the
current three-way reconstruction protocol. A fresh run must report the independent
test-shot mean and variation across the frozen corruption seeds separately from the
checkpoint-selection result.

The masked autoencoder uses 4,585 continuous plasma-on windows without reading any
event interval. It fits on 45 shots and selects its checkpoint from reconstruction
loss on eight disjoint shots. The final deterministic run selected epoch 95 of 100,
with checkpoint-selection normalized masked MSE 0.0619. Density-channel masked RMSE
was 0.0852 versus 0.862 for zero fill; fluctuation-channel RMSE was 0.0556 versus
0.159. This
beats a trivial missing-value baseline, but has not yet been compared with temporal
or neighboring-chord interpolation. Reconstruction alone does not validate the
96-dimensional embedding as a snake class or a physical interpretation.

## Controlled failure-mode stress test

`synthetic_benchmark.py` supplies known radial-profile surrogates, including clean,
short, weak, crash-interrupted and crash-surviving moving peaks plus quiet,
common-mode, breathing, out-of-band, crash-only, and phase-gradient controls. The
benchmark is designed to expose precision/recall failure modes, including short or
weak events and non-localized phase-gradient waves. Any operating-behavior claim
must quote the regenerated scenario detection rates. Synthetic results test software
and constructed failure modes only; they are not experimental accuracy and are never
mixed into expert annotations.

## Expert annotation before a scientific claim

`annotations/events.csv` currently contains only that publication-derived positive;
it is not an independently adjudicated representative evaluation set.
Unreviewed time is explicitly masked as unknown and is never silently changed to
`no_snake`. The legacy generated package contains 53 complete-shot presence screens,
64 diverse targeted clips, 117 raw-FIR figures without model overlays, two independent
reviewer CSVs, and a private SHA-256-linked selection manifest. Hash linkage detects
byte changes but does not authenticate a reviewer. The workflow validates reviewer
independence fields, interval bounds, agreement, Cohen's kappa, and an unfilled
third-person adjudication queue. It must be regenerated and rebound to the current
model/report pair before reviewer use. See
[`annotations/review_protocol.md`](annotations/review_protocol.md).

After two reviews and third-person adjudication, `ground_truth_workflow.py finalize`
writes new versioned coverage, event, shot-presence, overlap, and provenance tables;
`build-expert-dataset` then creates CNN windows only where binary expert support is
complete. Full-shot positives never become invented event bounds, conflicts stop the
export, full-shot ambiguous calls never become interval coverage, signal-quality and
sawtooth evidence survive adjudication, and the builder refuses undersized
positive/negative shot sets by default.

The targeted clips are active-learning material and cannot estimate unbiased
precision or prevalence. The next scientific test partition must be frozen before
expert labels influence another model, threshold, or feature choice.

Recommended reporting after that annotation includes event precision/recall/F1,
temporal IoU, onset/offset error, and shot-clustered (or, for a campaign-level target,
campaign-clustered) uncertainty, plus physics parameter errors only where the
parameters themselves were validated. All events from a sampled shot/campaign must
move together; events must not be bootstrapped as independent observations.
