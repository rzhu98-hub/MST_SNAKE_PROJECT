# Literature and data assessment

Checked 2026-07-17. This note separates published evidence from proposals and
inference. It focuses on MST **tokamak** density snakes, not ordinary MST
reversed-field-pinch operation.

## Bottom line

- **Evidence:** No downloadable, labeled MST density-snake corpus or published
  author detector code was located. The Schmall paper says that its supporting data
  are available from the corresponding author on reasonable request; its article page
  provides no supplemental data or code archive. WiPPL stores shot data in MDSplus,
  but outside access requires lab coordination, a static IP, access approval, and
  diagnostic tree information. The public `pyMST` repository is an old access client, not a data
  release.
- **Evidence:** The 53 local HDF5 files all have the same bare schema: `data`
  `(11, 524288)` float32 and `time` `(524288,)` float32, sampled at approximately
  6 MHz from -5.0 to 82.38 ms. They contain no attributes, units, chord coordinates,
  magnetic signals, equilibrium reconstruction, spectroscopy, sawtooth markers, or
  expert labels.
- **Conclusion:** These files can support a physically grounded FIR candidate
  detector and useful density-dynamics measurements. They cannot, by themselves,
  prove `m/n=1/1`, distinguish all competing coherent modes, or establish whether a
  snake survived a *magnetically identified* sawtooth crash. A detector output is a
  weak label, not ground truth.
- **Consequence for precision:** There is currently no scientific precision or
  false-positive rate to report. One publication-positive interval can verify timing
  on one event, but cannot estimate precision. Unreviewed time must remain unknown,
  not be converted to `no_snake`.

No verified plug-and-play density-snake training set was found in targeted searches
of the article/DOI record, WiPPL publication and data pages, DOE Data Explorer,
Zenodo/Dryad/Mendeley, GitHub, and author/title searches. This is a search result, not
a proof that no private or unpublished event table exists. The direct route is the
authors and WiPPL.

## What the primary MST paper establishes

[Schmall et al., *Journal of Plasma Physics* 91, E72 (2025),
DOI 10.1017/S002237782500042X](https://doi.org/10.1017/S002237782500042X)
is the controlling source for the detection target.

### FIR observable and published weak detector

The 11 vertical interferometer chords span major radius `R=1.18-1.93 m`. At every
time, the paper interpolates line-integrated density over `R`, finds its maximum, and
tracks the inboard and outboard locations at 85% of that maximum. It fits both contour
trajectories in sliding 1 ms windows to a radial sinusoid. Candidate windows require
continuous fits with relative amplitude and frequency errors below 10%, plus
`0.02 < A < 0.30 m`, `0.5 < f < 5 kHz`, and `-0.30 < C < 0.30 m`. Width is
`W=R_out-R_in`.

The paper reports approximately 100 events identified by eye across separate
discharges and 72 recovered by the numerical routine. It explicitly notes missed
visually recognizable events, temporary splitting of one event into multiple intervals
when a sawtooth raises fit error, and weak precursor oscillations that the routine does
not capture. Therefore, even an exact implementation is a **published weak teacher**,
not exhaustive truth. The paper does not provide the false-positive count needed to
calculate precision.

Typical lower-`q(a)` events have `f=1.5 +/- 0.11 kHz`, `A=0.082 +/- 0.027 m`, and
`W=0.20 +/- 0.028 m`; higher-`q(a)` events are somewhat faster, narrower, and smaller.
These distributions are useful physical checks, not hard class boundaries.

### What confirms helicity

FIR sees the rotating radial density peak but is insensitive to vertical motion. The
paper's `m/n=1/1` interpretation uses additional, synchronized evidence:

- edge toroidal and poloidal magnetic pickup arrays resolve mode spectra;
- an edge `n=1` component dominates and rotates at the FIR snake frequency;
- an internal three-axis magnetic probe and FIR chord have the phase relation expected
  from `m*delta_theta + n*delta_phi`; and
- Boron-IV spectroscopy shows an impurity-emission oscillation at the same frequency
  with a geometrically consistent phase.

Thus an FIR-only event can be called a **snake-like FIR candidate** or an
expert-confirmed FIR snake. Calling it a diagnostic-confirmed `m/n=1/1` structure
requires magnetic evidence. The instrument description is
[Parke et al., *Review of Scientific Instruments* 87, 11E115 (2016),
DOI 10.1063/1.4960731](https://doi.org/10.1063/1.4960731); it confirms that these are
line-integrated chords and that interferometry has bandwidth well above the 0.5-5 kHz
snake band.

### Sawtooth interaction and "resilience"

The scientifically relevant word is **resilience** (survival through a perturbation),
not **resistivity** (an electrical plasma property). Schmall et al. report that most MST
snakes terminate at the first major sawtooth; less commonly they survive one or more
crashes but with strong changes in rotation frequency, radial amplitude, width, and
density perturbation. Higher `q(a)` events appear more resilient, although the authors
state that more data are needed. Crash times in the paper are identified from bursts of
magnetic activity. [Hurst et al., *Physics of Plasmas* 29, 080704 (2022),
DOI 10.1063/5.0101880](https://doi.org/10.1063/5.0101880) supplies the broader low-edge-
safety-factor and current-profile context.

FIR alone can measure persistence or reappearance of a coherent density pattern. It
cannot establish "survived a sawtooth" unless independently derived crash times are
available. Once crash times are synchronized, useful outcomes are:

- terminated, survived continuously, or recovered after temporary decoherence;
- number of crashes survived and time/cycles to termination;
- pre/post-crash ratios and changes in `f`, `A`, `W`, density perturbation, and fit
  quality;
- recovery time and phase/frequency continuity across the crash; and
- pre/post-event radial-profile broadening.

Those quantities are candidate scientist-facing prediction targets once synchronized
diagnostics and sufficient adjudicated examples exist. Thresholds for "continuous"
and "recovered" should be set with domain experts and frozen before final evaluation.

## A defensible reference-evidence hierarchy

| Tier | Meaning | Required evidence | Permitted use |
|---|---|---|---|
| A | Diagnostic-confirmed snake | FIR morphology plus same-frequency magnetic `n=1` and consistent phase/helicity evidence; expert adjudication | Final scientific test and multimodal training |
| B | Expert-confirmed FIR snake | Two independent reviewers agree on an FIR interval, or a third expert adjudicates their disagreement; helicity unconfirmed | FIR detector training/test, clearly labeled as FIR-reference truth |
| C | Weak candidate | Paper-aligned contour routine or CNN candidate | Pretraining, triage, candidate discovery only |
| U | Unknown/ambiguous | Unreviewed, insufficient diagnostics, or reviewer disagreement | Never silently use as negative |

A true negative also needs review over an explicitly covered interval. "The weak
detector did not fire" is not a true negative. The strongest protocol is two independent
reviewers blinded to model output, followed by adjudication; preserve disagreement as
ambiguous. Split by entire shot and experimental campaign before tuning.

## Scientist-useful features available from the current FIR files

The current 53 files can support an event catalog with directly interpretable
features, but metre-valued radial quantities are provisional under the nominal,
evenly spaced geometry until the lab supplies channel coordinates and calibration:

- onset, offset, duration, and coherent rotation-cycle count;
- median frequency, chirp/slope, cycle-to-cycle jitter, and spectral concentration;
- inboard/outboard radial amplitude, asymmetry, phase agreement, and centre offset;
- 85%-contour width and its growth/decay rate;
- density-peak perturbation relative to the local background;
- fit uncertainty, residual structure, missing/bad-chord sensitivity, and event quality;
- precursor-band power and growth rate before a candidate;
- fragmentation/recovery gaps and FIR-only persistence; and
- before/after radial-profile changes as a transport proxy.

These measurements can be clustered and correlated with learned embeddings for
exploratory ranking. The current discovery pass pools CNN train, calibration, and
test roles, so it is not a held-out discovery evaluation. The following claims
require lab data and must not be inferred as facts from FIR alone:
`m`, `n`, magnetic-island topology, ideal versus resistive kink, `q(r)`/the `q=1`
radius, impurity or temperature localization, an actual sawtooth time, and true
crash-survival class.

## Representation learning without pretending it created truth

A CNN may encode structure beyond a fixed contour detector, but the current project
has not physically validated such additional structure, and a latent coordinate is
not automatically a physical discovery. A responsible sequence is:

1. Pretrain an encoder on all within-plasma FIR windows using self-supervision and
   physics-preserving perturbations. [TS2Vec](https://doi.org/10.1609/aaai.v36i8.20881)
   is a primary example of timestamp/subsequence-level contrastive learning suitable
   for clustering and anomaly discovery. Augmentations must not destroy chord geometry,
   phase direction, frequency, or event boundaries.
2. Attach explicit heads for the observable features above. A
   [concept-bottleneck model](https://proceedings.mlr.press/v119/koh20a.html) makes the
   network's decision pass through named physical quantities; alternatively,
   [TCAV](https://proceedings.mlr.press/v80/kim18d.html) can test whether learned
   activations encode concepts such as coherent contour motion, chirp, or post-crash
   recovery.
3. For a confirmatory claim, define and freeze a shot- or campaign-held-out discovery
   protocol, then test cluster stability across seeds, campaigns, preprocessing
   choices, and missing chords. Current all-shot clustering is exploratory only.
   Treat a cluster as a hypothesis until it correlates with an independent diagnostic
   or a reproducible physical feature.
4. Once several confirmed positives exist and the positive class prior can be estimated,
   use [non-negative positive-unlabeled learning](https://proceedings.neurips.cc/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html)
   instead of declaring every unlabeled window negative. One published event is not
   enough to fit or validate a flexible PU model.
5. Train multiple independently initialized models and use disagreement to prioritize
   review. [Deep ensembles](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)
   are an established uncertainty baseline, but their uncertainty still needs calibration
   on expert labels.
6. When synchronized diagnostics arrive, learn a shared multimodal representation and
   test whether FIR embeddings predict held-out magnetic, temperature, or impurity
   signals. [Diag2Diag](https://doi.org/10.1038/s41467-025-63492-1) is a recent primary
   fusion example of extracting cross-diagnostic correlations; it is precedent, not a
   pretrained model that can be transferred directly to MST.

For interpretable dynamics after a reliable low-dimensional state is found,
[SINDy](https://doi.org/10.1073/pnas.1517384113) can generate sparse dynamical
hypotheses. With 53 selected shots and FIR only, such equations would be exploratory,
not validated governing laws.

## What needs Noah/lab access

Request the following for exactly the 53 shot numbers, with common clocks and units:

1. The original visually reviewed event table (approximately 100 events), the 72
   algorithm detections, interval boundaries, rejected/ambiguous cases, reviewer notes,
   and the original detector/model code and configuration.
2. Exact FIR chord major radii, channel ordering, the 250/255-degree grouping,
   calibration/units, sign conventions, bad-channel masks, phase-jump handling, and
   raw/processed provenance. The HDF5 files currently contain none of this metadata.
3. Raw or processed edge toroidal and poloidal magnetic-array signals, including mode
   amplitude and phase; internal magnetic-probe data where available; and FIR
   polarimetry if it was recorded.
4. Sawtooth crash timestamps or the raw magnetic signals and documented crash-detection
   method used to derive them.
5. `I_p`, `B_phi`, `q(a)`, MSTFit equilibrium products including `q(r)` and `r_1`, and
   shot-logbook operating-condition metadata.
6. Boron-IV spectroscopy and any usable Thomson-scattering/soft-X-ray temperature or
   profile data, with availability masks. Missing diagnostics must be explicit rather
   than imputed as normal.
7. A small, blinded adjudication set containing obvious snakes, weak/fragmented
   candidates, sawtooth-only intervals, other coherent modes, startup/shutdown artifacts,
   and confirmed no-snake shots. This is necessary calibration material, not by
   itself a precision estimate; the latter requires a representative prospective
   evaluation set in which every model prediction is expert assessed.

The paper's corresponding author is B. A. Schmall (`baschmall@wisc.edu`). The article
itself states that supporting data are available on reasonable request.

## Data and code access routes verified

- [WiPPL: How do I access data?](https://wippl.wisc.edu/how-do-i-access-data/) - all
  WiPPL device data are stored in diagnostic MDSplus trees; external users are told to
  arrange a static IP and determine tree structure with their scientific facilitator.
- [WiPPL data-management plan](https://wippl.wisc.edu/what-is-your-data-management-plan/)
  - access is normally through firewall-protected/trusted-user systems and requires PI
  approval; the logbook and analysis tools are also lab-side resources. The plan says
  figure/table data should be archived publicly, but no archive linked to the Schmall
  article was located, so the authors should be asked for that material directly.
- [Public `pyMST` repository](https://github.com/mdnornberg/pyMST) - contains legacy
  Python routines for retrieving MST data from MDSplus, but no shots, snake labels, or
  modern reproducible environment. It should be treated as a protocol example, not a
  dataset dependency.
- [Official MST diagnostic overview](https://wippl.wisc.edu/madison-symmetric-torus/)
  - documents available FIR, magnetic probes, Thomson scattering, spectroscopy, soft
  X-ray, and equilibrium-constraining diagnostics. Availability for these specific 53
  shots still has to be confirmed by the lab.

The practical conclusion is not to search indefinitely for synthetic "ground truth."
Use the current FIR data to build a transparent candidate and feature catalog, then
use lab-side synchronized diagnostics and blinded expert review to promote a subset
to a defensible reference standard. That creates the evidence needed to estimate
detector accuracy and test new physical hypotheses; it does not guarantee precision
or a discovery.
