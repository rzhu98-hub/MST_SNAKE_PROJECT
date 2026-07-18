# V3 scientific findings and handoff

## Executive finding

The limiting problem in v2 was not simply CNN capacity. The model was trained to
imitate a pseudo-labeler that did not implement the observable described in the
papers. V3 therefore separates three things that v2 conflated:

1. a paper-aligned FIR contour detector used only as a **weak teacher**;
2. a detection-only CNN that learns from the baseline-corrected, shot-scaled
   chord-time structure present in the files; and
3. a separate, versioned evidence timeline for publication-derived and adjudicated
   expert annotations.

V3 supports a reproducible, within-run shot-disjoint *weak-teacher agreement*
benchmark, but no CNN scientific-accuracy claim is justified yet. The development
test split has already been inspected and is not a prospectively untouched
confirmatory set. The current weak-teacher corpus is useful for development and
prioritizing expert review, but it is not experimental truth.

## What the papers actually describe

Schmall et al. (2025, *Journal of Plasma Physics*, doi:
10.1017/S002237782500042X) study density snakes in **MST tokamak plasmas**, not
MST reversed-field-pinch operation. A snake is a rotating, helical
\(m/n=1/1\) density structure. The FIR system observes it as a density peak that
moves sinusoidally in major radius as the structure rotates past fixed vertical
viewing chords (Fig. 1, article p. 3).

The published FIR routine operates on chord-averaged density
\(\langle n_e\rangle(R,t)\):

- interpolate the 11 chords over their major-radius span, \(R=1.18\)--1.93 m;
- find the density maximum and its inboard/outboard 85%-of-maximum contours;
- fit both contour trajectories in sliding 1 ms windows to
  \(R(t)-R_0=A\sin(2\pi f t+\phi)+C\);
- require continuous, well-determined fits with physical bounds
  \(0.02<A<0.30\) m, \(0.5<f<5\) kHz, and \(-0.30<C<0.30\) m; and
- define physical width as \(W=R_+-R_-\) (Section 2, pp. 5--8, Figs. 3--4).

Typical MST events rotate near 1.5 kHz and last only a few cycles. Amplitude,
frequency, and width vary with edge safety factor; sawtooth crashes often perturb
or terminate an event (Sections 3.1--3.3, pp. 7--16). Magnetic \(n=1\) activity at
the same frequency and the expected diagnostic phase relationships provide the
stronger helicity confirmation (Figs. 6--8). FIR alone is line integrated and is
insensitive to vertical motion, so it cannot by itself prove \(m/n=1/1\).

Parke et al. (2016, *Review of Scientific Instruments* 87, 11E115) describe the
diagnostic, not a second snake-label definition. Interferometric phase is
proportional to \(\int n_e\,dz\); the 11 channels are vertical line integrals, not
poloidal point samples. The signals are digitized at 6 MHz and density fluctuations
are resolvable to at least 600 kHz. Five chords are at 250 degrees toroidally and six
at 255 degrees (Sections II--IV, Eqs. 1 and 3).

## Why the legacy v2 results were unreliable

- **Wrong spatial abstraction.** V2 treated uniformly spaced chord indices as a
  sinusoidal poloidal-mode coordinate. Poloidal \(m=1\) is not a Fourier mode across
  11 vertical, line-integrated chords. It omitted the paper's moving peak,
  \(R_{\max}\), 85% contours, physical width, and paired-contour fit checks.
- **Unit mismatch.** The paper's amplitude bound is radial displacement in metres.
  V2 applied the numerical value 0.02 to an uncalibrated projection of shotwise
  z-scored density. Its reported “width” was also not \(R_+-R_-\).
- **Timescale mismatch.** V2 used 12.8 ms windows. The paper uses 1 ms fits, and the
  current weak-teacher median event lasts only 3.15 ms. A v2 window commonly mixed
  precursor, event, crash, and post-event signal.
- **Label defects and stale provenance.** The cached v2 corpus contains 219 positive
  windows out of 1,272. The labeler used an incorrect negative-frequency branch and
  an incorrect masked FFT index for phase; code, cache, and checkpoint subsequently
  drifted without a data/config manifest.
- **Metrics measured teacher imitation.** The validation targets were deterministic
  pseudo-labels derived from the same FIR input, not expert truth. The stored
  checkpoint reports F1 = 0.613 from an invalid mean of per-batch ratios; aggregating
  all validation decisions gives F1 = 0.695. Even the corrected value and AUROC =
  0.911 measure agreement with the legacy heuristic, not scientific snake accuracy.
- **Regression failed.** On the held-out v2 windows, true mean frequency is
  1493 Hz while the checkpoint predicts 2.16 Hz; frequency MAE is 1491 Hz and
  \(R^2=-4.94\). Circular phase MAE is 1.73 rad, width \(R^2=-0.09\), and coherence
  \(R^2=0.11\). Only amplitude has modest signal (\(R^2=0.36\)). The causes include
  incorrectly scaled physical-unit outputs, phase-unaware loss, global pooling, and
  flips/time shifts/amplitude scaling that did not transform regression targets.

## What V3 changes

- `paper_detector.py` implements the Schmall observable using nominal chord radii
  over the published span and a nominal \(R_0\): vectorized PCHIP 85% contours,
  1 ms fits over 0.5--5 kHz,
  physical \(A/C\) bounds, covariance-based parameter uncertainties, fit-quality
  outputs, and continuity-based event extraction. Density is never independently
  z-scored by chord.
- `v3_pipeline.py` stores weak events as readable, schema-versioned JSON with the
  detector configuration and SHA-256 fingerprints of each shot. CNN windows are
  rebuilt from event intervals; positional pickle caches are not trusted.
- `cnn_v3.py` is detection-only. It uses the baseline-corrected, shot-scaled
  11-chord time map rather than imposing a radial Fourier basis, preserves relative
  values present in the files with one shot-level scale, supplies density and
  local-fluctuation channels, labels the window center, excludes ambiguous
  boundaries, and uses only label-preserving noise/chord-dropout augmentation.
  This preprocessing does not establish absolute or inter-chord calibration.
  Full-context and central short-time branches provide multi-scale evidence.
- `training_v3.py` provides deterministic, shot-grouped train/calibration/test
  splits, one fixed training-set class weight, globally aggregated metrics,
  calibration-only early stopping, score calibration, and threshold selection,
  then first accesses test within that run. Repeated executions are not a governance
  mechanism for a prospectively untouched test set. It also provides event/interval
  metrics and checkpoint provenance.
- `annotations.py` and `annotations/events.csv` keep publication-derived and expert
  evidence separate from weak labels. Unknown
  time remains explicitly unannotated rather than silently becoming a negative.
  At present, the only entry is a publication-derived reference event, not an
  independently adjudicated representative test set.

## Current weak-teacher corpus

Running the current default paper detector over all 53 supplied HDF5 shots gives:

| Quantity | Current value |
|---|---:|
| Shots | 53 |
| Shots with at least one weak event | 45 |
| Weak event intervals | 66 |
| Median interval duration | 3.150 ms |
| Median event frequency | 1.711 kHz |

These are algorithm outputs, not 66 expert-confirmed physical snakes. The published
routine can fragment one event when a sawtooth increases fit error, but local
fragmentation cannot be attributed to a crash without an independent crash
diagnostic. The selected `fir_snakes` directory cannot be used to estimate
population prevalence.

## Frozen V3 CNN development benchmark

Calibration metrics reuse the shots that fit score calibration and select the
threshold, so they are selection diagnostics rather than independent performance
estimates. The primary metric scope is plasma-on windows; the report also binds the
all-valid scope, including off-plasma windows.

The deterministic seed-42 run uses 37 training, 7 calibration, and 9 test shots.
The publication shot is held out from CNN fitting and selection, but it is not a
blind case because its known event informed detector validation and project design.
Calibration alone selected epoch 15 and the weak-teacher-calibrated candidate-score
threshold 0.561121.

- calibration vs weak teacher (1,191 plasma-on windows): precision 0.912,
  recall 0.783, F1 0.843, AUPRC 0.878, AUROC 0.976;
- continuous held-out test vs weak teacher (1,584 plasma-on windows): precision
  0.862, recall 0.818, F1 0.840, AUPRC 0.905, AUROC 0.970; and
- continuous test event agreement at IoU 0.5: 6 matches among 9 predictions and
  11 weak events, precision 0.667, recall 0.545, F1 0.600, duration IoU 0.723,
  mean matched IoU 0.816, and 0.417 ms onset MAE.

The continuous test pass covers all 2,934 valid stride positions without the
training-time boundary exclusions or off-plasma thinning. All-valid window
precision/recall/F1 remain 0.862/0.818/0.840, with AUPRC 0.903 and AUROC 0.975.
Plasma-on shot-bootstrap 95% intervals are 0.776--0.953 for precision,
0.657--0.942 for recall, and 0.755--0.896 for F1. Event F1 is 0.800 at IoU 0.1
and 0.3, but its nine-shot 95% interval at IoU 0.5 is 0.291--1.000.

On the publication-positive interval, all 14 in-event CNN centres exceed the frozen
threshold. The predicted interval is 13.377--17.627 ms, giving temporal IoU 0.794
and 0.623 ms onset error against the cited 14.000--17.375 ms interval. Time outside
the cited interval is unannotated, so this check cannot estimate precision or a
false-positive rate.

A separately frozen conservative threshold of 0.961775 reaches held-out
weak-teacher window precision 0.977 but reduces recall to 0.483 and F1 to 0.646.
Its strict event precision/recall/F1 are 0.429/0.273/0.333, and canonical-positive
window recall falls to 0.429. It is a conservative triage option, not evidence of
0.99 scientific precision and not a replacement for the balanced operating point.

## Canonical publication validation

For `fir_1201103019`, Schmall Figs. 1 and 4 identify one event from
14.000 to 17.375 ms at approximately 1.5 kHz. The current detector returns:

- 13.990--17.290 ms;
- mean instantaneous frequency \(1324\pm176\) Hz;
- inboard/outboard radial amplitudes 0.066/0.085 m; and
- 24 qualifying 1 ms fit windows.

This single publication-derived anchor has close interval overlap with the detector
output, but it does not validate general event accuracy. The fitted instantaneous
frequency decreases through the event, so the summary includes within-event
variation; 1.5 kHz lies at the upper edge of that spread rather than being
reproduced as an exact constant.

## Controlled falsification and operating behavior

The synthetic benchmark is intentionally a stress test, not a substitute for
experimental truth. It generates a localized moving density peak with known timing
and dynamics, then adds short/weak events, density-drop interruptions, and nuisance
controls. On 80 binary-evaluable cases, the balanced CNN has presence precision
1.000, recall 0.600, and F1 0.750. At temporal IoU 0.5, event precision/recall/F1
are 0.378/0.350/0.364. It produces no candidate on 40 negative controls, detects
8/8 clean and 8/8 crash-terminated events, detects 8/8 crash-surviving events but
temporally matches 0/8, and misses 8/8 short and 8/8 weak events. The ambiguous
phase-gradient wave is accepted by the contour teacher but rejected by the CNN.
The crash-survival fragmentation, short-event duration rule, and weak-event miss
are explicit operating limitations; success on any constructed surrogate is not
evidence of experimental robustness. This suite exposed and was reused to verify a
floating-point duration-boundary fix, so its regenerated values are development
diagnostics rather than an untouched synthetic test.

This explains why maximizing a single weak-label F1 is not enough. A higher
calibration precision constraint is available through `--minimum-precision`, but it
still optimizes the same calibration weak labels and guarantees neither held-out
weak-label precision nor scientific precision. Scientific precision is still
undefined. Expert negatives are necessary to identify false positives, but a
defensible estimate additionally requires representative, prospectively frozen
expert review of every prediction in the evaluation scope, with positives,
ambiguous/excluded cases, and uncertainty retained.

## Physical characterization and representation discovery

The all-shot catalog contains 66 contour events and 50 continuous CNN candidates.
Forty-five CNN candidates strongly overlap a contour event and five partially
overlap; from the contour side, 45 are strong matches, 16 partial matches, and five
have no CNN overlap. Since the CNN was trained on contour-derived labels, this is
correlated evidence and does not constitute independent confirmation.

For each contour event, the catalog reports detector-fit descriptors for
duration/cycles, mean frequency, within-event variation and chirp, nominal
inboard/outboard amplitudes, asymmetry, nominal contour width, and fit
uncertainty/quality. Correlation-aware
block-bootstrap intervals are present only when an event has enough valid fitted
windows; otherwise those interval fields remain missing. These intervals are
conditional on selected fit windows and do not include detector, geometry, or
campaign uncertainty. The canonical event has mean frequency 1324 Hz and a
detector-fit frequency drift of
-234.6 Hz/ms (95% block-bootstrap interval approximately -285 to -179 Hz/ms). That
drift is an interpretable detector-fit descriptor; its physical cause still requires
other diagnostics.

The separate masked autoencoder trains on 4,585 continuous plasma windows without
reading any event interval. It uses a 37/8/8 shot-disjoint train/calibration/test
split and exports one 96-dimensional embedding per window. The final run selected
epoch 99/100 with calibration normalized masked MSE 0.07235. Across five frozen
corruption seeds on 672 held-out test windows, normalized masked MSE is
0.06621 +/- 0.00097. Density masked RMSE is 0.09049 +/- 0.00059 versus
0.86655 +/- 0.00826 for zero fill, and fluctuation masked RMSE is
0.05734 +/- 0.00043 versus 0.16010 +/- 0.00051. These results do not replace a
stronger interpolation baseline.

At candidate level, the label-free autoencoder, supervised embedding, and raw-window
PCA all select the one-cluster null model under the same-family Gaussian-mixture
BIC/size/stability guard. This post-hoc, all-shot exploratory result does not justify
a new physical subtype. Candidate clustering pools CNN train, calibration, and test
roles and is not a held-out discovery evaluation.

Abrupt density decreases are exported only as FIR `density_crash_proxy` records.
They use a guarded in-plasma interval to reject onset/termination ramps, but cannot
be promoted to sawtooth times or snake-resilience labels without independent
magnetic/temperature evidence.

## Expert-reference acquisition workflow

The current package is regenerated from and bound to the frozen model/report pair.
It includes one complete-shot presence task for every supplied shot and 64 diverse
targeted clips, for 117 tasks total. Two reviewer CSVs are tied to the randomized
queue by SHA-256; 117 raw-FIR figures omit CNN/teacher overlays; a private,
hash-linked manifest retains hidden selection provenance; and a render manifest
binds the exact queue, selection manifest, and each PNG. Finalization verifies this
figure-manifest chain. A hash
detects byte changes but is neither access control nor reviewer authentication.
Validation distinguishes unreviewed, explicit negative, and ambiguous judgments
and produces agreement,
Cohen's kappa, boundary error, and a third-reviewer adjudication queue without
auto-resolving any disagreement. Targeted active-learning clips are not an unbiased
performance sample; a prospective frozen expert test set is still required.

## Explicit limitations

- The published routine itself recovered 72 of roughly 100 visually identified
  events, so it was never complete ground truth. The text states a 10% fit-error
  threshold while Fig. 4 appears to plot a 0.01 threshold; the original analysis
  code or author confirmation is needed for exact replication.
- The paper states the chord-radius span but the present default assumes evenly
  spaced radii. Hardware channel coordinates, ordering, calibration, bad-channel
  flags, and the 250/255-degree grouping should be confirmed from diagnostic records.
- V3 adds explicit numerical quality/continuity constraints beyond the terse paper
  description. Their operating point has not been tuned against expert negatives.
- FIR-only labels remain vulnerable to sawteeth, other coherent modes, startup and
  shutdown structure, and cannot independently establish helicity. Magnetic coils,
  internal-probe data, equilibrium \(q(a)\), and spectroscopy should be used when
  available.
- The 50 kHz teacher stream preserves the 0.5--5 kHz contour motion, while the
  20 kHz CNN stream is optimized for detection and discards much of the fast crash
  and precursor bandwidth. A higher-rate auxiliary branch may ultimately help.
- The current V3 artifact was evaluated against development-held-out weak labels, not an
  independently annotated, representative truth set. It demonstrated reproducible
  within-run teacher agreement and one canonical positive timing check, not scientific
  sensitivity or precision.
- The current split separates shots but not acquisition campaigns: adjacent March
  2024 discharges occur in train, calibration, and test. A prospectively frozen new
  campaign or campaign/date-grouped evaluation is required to measure distribution
  shift; the development-held-out agreement may be optimistic.
- The self-supervised reconstruction result is compared with zero fill, not stronger
  temporal-interpolation or neighboring-chord baselines. It demonstrates a working
  label-free objective, not validated representation quality.

## Required expert-annotation next steps

1. Give the existing blinded queue and raw-FIR figures to two domain experts; keep
   its selection manifest in a separate access-controlled location until both review
   files are complete and frozen.
2. Have both experts independently label the same timelines as
   `snake`, `no_snake`, or `ambiguous`, blinded to CNN output and preferably to the
   weak-teacher decision. Permit consultation of magnetic and spectroscopic evidence
   while recording the diagnostic source.
3. Adjudicate disagreements with a third expert. Preserve unresolved cases as
   `ambiguous`; never convert unreviewed time into `no_snake`.
4. Freeze shot- and campaign-grouped train, calibration, and test partitions before
   model selection. Do not use test shots to tune teacher gates, CNN architecture,
   event merging, or candidate-score thresholds.
5. Quantify the weak teacher first against adjudicated intervals, then train V3.
   Report event precision/recall/F1, temporal IoU, onset/offset error, frequency and
   width errors where validated, and shot-clustered uncertainty (or campaign-clustered
   uncertainty when campaigns are the sampling unit). Keep all events from a sampled
   shot/campaign together rather than bootstrapping individual events.
6. Treat only a prospectively frozen, independently adjudicated final test result as
   the first scientific performance estimate. The current weak-teacher summary,
   development-exposed split, and legacy v2 metrics must not be presented as one.
