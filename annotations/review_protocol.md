# Algorithm-evidence-blind density-snake review protocol

This protocol is the path to an adjudicated FIR reference standard, not by itself
to multimodal physical ground truth. The CNN and the Schmall-style contour detector
are selection aids, not truth sources. A label is expert-backed only after the
relevant FIR signal has been independently reviewed and, where necessary,
adjudicated.

Every finalized positive event from completed independent review and, where needed,
adjudication is eligible only for **Tier B FIR expert evidence**. Unreviewed tasks,
model candidates, and weak-teacher events are not Tier B. The canonical-candidate
export records finalized positives as `B_FIR_expert` in its structured notes.
Promotion to Tier A physical confirmation requires a separately defined,
synchronized multi-diagnostic review (for example magnetic mode identity); a
sawtooth evidence source alone does not promote the snake label.

## Package and partial blinding

Run `python ground_truth_workflow.py build` to create the package under
`results/v3/expert_review/`. It contains:

- `review_queue_BLINDED.csv`: randomized review scopes for all 53 shots plus
  targeted event clips;
- `reviewer_A_BLINDED.csv` and `reviewer_B_BLINDED.csv`: independent response
  files linked to the exact queue bytes by SHA-256;
- `review_queue_SELECTION_MANIFEST_DO_NOT_SHOW_REVIEWERS.json`: private sampling
  provenance containing CNN and weak-teacher evidence.
- `reviewer_figures/render_manifest.json`: queue, private-manifest, and per-PNG
  SHA-256 bindings for the complete rendered evidence set.

The hashes detect a changed queue or response file; they are not a digital
signature and do not authenticate the reviewer. Reviewer identity and custody
must come from the lab's access controls and audit trail.

Do not show the selection manifest, model candidate scores, weak-teacher events,
training split, or the other reviewer's decisions to either reviewer until both
review files are complete, validated, and frozen. Reviewers may inspect the raw
FIR diagnostic and other shot diagnostics needed for a physical judgment. Record
which auxiliary diagnostics were used in `notes`.

This is not fully anonymous blinding: shot IDs, absolute time, and task scope are
visible so reviewers can retrieve the physical diagnostics. A reviewer familiar
with the publication may recognize its canonical shot. "Blinded" here means
blinded to CNN/weak-teacher output and selection reasons. Store the selection
manifest outside the reviewer-visible folder, with separate file permissions or
access control, until both review files are frozen; its filename alone is not a
security boundary.

Render a raw-FIR figure for every randomized task with:

```powershell
python ground_truth_workflow.py render `
  results/v3/expert_review/review_queue_BLINDED.csv
```

The resulting `results/v3/expert_review/reviewer_figures/` images contain the
baseline-subtracted 11-chord FIR heatmap and input-unit chord traces only. They do
not contain CNN candidate scores, weak-teacher intervals, selection reasons, split
membership, or publication labels. The figure number matches `display_order` in
the reviewer CSV. To render only one task, add
`--task-id task_<identifier-from-the-queue>`.

A complete render writes `render_manifest.json` with one hashed PNG for every queue
task and `complete_queue_rendered=true`. Before distributing the package, require
the reviewer-visible folder to contain exactly those manifest-listed PNGs; archive
any superseded figures outside that folder. Finalization automatically verifies the
queue bytes, private selection-manifest bytes, task coverage, and each recorded PNG
hash. A one-task diagnostic render is intentionally incomplete and cannot satisfy
that finalization check.

The radius labels use the project's current nominal, evenly spaced 1.18--1.93 m
assumption. The HDF5 files do not contain hardware coordinates or calibration
metadata; replace those labels with lab-verified channel geometry before treating
radial values as calibrated measurements.

The queue contains two scopes:

- `full_shot_presence`: decide whether at least one convincing density snake is
  present anywhere in the complete shot. Do not enter event boundaries in this
  row. Completing and adjudicating every such task enables a 53-shot presence
  census instead of letting the model decide which shots count.
- `candidate_event`: decide whether the displayed short interval contains a
  density snake. A `snake` response requires start and end times within the clip.
  If more than one distinct event is visible, put the earliest event in
  `event_start_s`/`event_end_s` and encode the remaining sorted, non-overlapping
  intervals as JSON in `additional_event_intervals_s`, for example
  `[[0.021,0.023],[0.025,0.0265]]`.

The interval in `event_start_s`/`event_end_s` is the **primary event** for that
row. Relative sawtooth values (`before`, `during`, and `after`) refer only to this
primary event, never to an interval in `additional_event_intervals_s`. If a
sawtooth relationship to an additional event matters scientifically, create a
separate candidate task for that event in the next frozen review round; do not
copy the primary event's relationship onto it.

The targeted clips deliberately oversample uncertainty and disagreement. They
are useful for active learning and failure analysis, but their class proportions
must not be used as an unbiased estimate of prevalence or model precision.

## Review fields

Do not change the queue columns, their formatting, row order, task IDs, or queue
hash. For every completed row:

1. Change `review_status` from `unreviewed` to `complete`.
2. Set `label` to exactly one of:
   - `snake`: convincing rotating FIR density-snake morphology; helicity remains
     unconfirmed at Tier B;
   - `no_snake`: an explicit negative judgment for this scope;
   - `ambiguous`: inspected, but a defensible binary judgment is not possible.
3. For a `candidate_event` labeled `snake`, enter at least one half-open interval
   `[event_start_s, event_end_s)` contained inside the clip. Leave boundaries
   blank for every other combination.
4. Enter `confidence` from 0 to 1. Confidence is a reviewer assessment, not a
   substitute for the class.
5. Set `signal_quality` to `good`, `degraded`, or `unusable`. An `unusable`
   signal cannot support a binary label and therefore requires `ambiguous`.
6. Set `sawtooth_relation` to exactly one of `none_observed`,
   `observed_in_scope`, `before`, `during`, `after`, `uncertain`, or
   `not_assessed`:
   - `before`, `during`, and `after` require a `candidate_event` labeled `snake`,
     a bounded primary event, a diagnostic source, and a measured crash time.
     The time must be before the primary start, inside its half-open interval, or
     at/after its end, respectively.
   - `observed_in_scope` records a measured crash in a full-shot, negative,
     ambiguous, or otherwise event-unbounded scope. It requires a diagnostic
     source and time, but asserts no relationship to a snake.
   - `none_observed` means the named diagnostic was actually inspected and no
     crash was found in the review scope. Supply the source and leave time blank.
   - `uncertain` requires the diagnostic source; a measured candidate time is
     optional.
   - `not_assessed` means the necessary diagnostic was not assessed. Leave both
     evidence source and time blank.

   Any supplied `sawtooth_time_s` must lie inside the reviewed clip or full-shot
   scope. Never infer a sawtooth from FIR or CNN output alone. These fields record
   diagnostic evidence, not a snake-resilience label: a survival claim requires a
   bounded event spanning an independently identified crash and evidence that the
   same coherent event persists on both sides. Spanning alone is necessary but not
   sufficient.
7. Use one stable `reviewer_id` throughout the file and enter a timezone-aware
   ISO-8601 `reviewed_utc` timestamp.

An `unreviewed` row has a blank label and remains unknown. It is not a negative.
Only a completed `no_snake` row is an expert negative. Poor or conflicting
evidence should be labeled `ambiguous`, not forced into a binary class.

Validate each frozen file:

```powershell
python ground_truth_workflow.py validate `
  results/v3/expert_review/review_queue_BLINDED.csv `
  results/v3/expert_review/reviewer_A_BLINDED.csv `
  --require-complete
```

## Independence and adjudication

Reviewers must work independently. File validation checks distinct reviewer IDs,
exact task coverage, immutable queue fields, valid intervals, and explicit unknown
semantics. It cannot prove that reviewers were behaviorally independent; the lab
must enforce and document that condition.

After both files are frozen, run:

```powershell
python ground_truth_workflow.py agreement `
  results/v3/expert_review/review_queue_BLINDED.csv `
  results/v3/expert_review/reviewer_A_BLINDED.csv `
  results/v3/expert_review/reviewer_B_BLINDED.csv `
  --output results/v3/expert_review/agreement.json `
  --adjudication-output results/v3/expert_review/adjudication.csv
```

The report includes exact agreement, Cohen's kappa, the three-class confusion
matrix, boundary IoU/onset differences, and a list of tasks needing adjudication.
A third domain expert must decide those tasks from the physical diagnostics. The
software never resolves a dispute in favor of the CNN or weak teacher and never
copies either source into the canonical annotation file.

The adjudicator fills every row, uses one stable identity distinct from both
reviewers, preserves or resolves the signal-quality and sawtooth fields (including
the diagnostic source and measured crash time), applies the same primary-event
semantics above, and records a timezone-aware timestamp later than both reviews.
Then:

```powershell
python ground_truth_workflow.py validate-adjudication `
  results/v3/expert_review/review_queue_BLINDED.csv `
  results/v3/expert_review/reviewer_A_BLINDED.csv `
  results/v3/expert_review/reviewer_B_BLINDED.csv `
  results/v3/expert_review/adjudication.csv `
  --require-complete

python ground_truth_workflow.py finalize `
  results/v3/expert_review/review_queue_BLINDED.csv `
  results/v3/expert_review/reviewer_A_BLINDED.csv `
  results/v3/expert_review/reviewer_B_BLINDED.csv `
  results/v3/expert_review/adjudication.csv
```

Finalization writes new versioned coverage, event, shot-presence, overlap, and
manifest files under `results/v3/expert_review/finalized/`. It never overwrites
`annotations/events.csv`. Exact duplicate intervals are consolidated while all
source task IDs are retained. Redundant overlapping negative or ambiguous scopes
are reported. Any cross-class overlap, or any partial overlap between positive
event intervals that could double-count one snake, stops finalization before output
is written and must be resolved explicitly.

A full-shot `snake` establishes shot presence only and never becomes a fabricated
whole-shot positive interval. A full-shot `ambiguous` likewise remains a
presence-level judgment and never becomes interval coverage. Only a full-shot
`no_snake` decision establishes complete-shot negative coverage. Candidate snake
boundaries become positive event intervals. Everything outside finalized coverage
remains unknown. Final tables retain both reviewers' signal-quality and sawtooth
assessments alongside the adjudicated/consensus values. The final event and
coverage tables set `sawtooth_assessment_target` to `primary_event` only for
`before`/`during`/`after`; all other relations target the `review_scope`.

To build model windows only where binary expert support is complete:

```powershell
python ground_truth_workflow.py build-expert-dataset `
  results/v3/expert_review/finalized/finalization_manifest.json
```

The builder excludes unknown and ambiguous support and refuses by default until
at least three positive shots and three explicit-negative shots are present. A
small corpus is evidence to collect more annotations, not permission to relabel
unknown time as negative.

To prepare the bounded positive events for a human-reviewed canonical update,
export them to an explicit new candidate path:

```powershell
python ground_truth_workflow.py export-canonical-candidate `
  results/v3/expert_review/finalized/finalization_manifest.json `
  annotations/candidates/expert_round_1.csv
```

This command verifies the finalization-manifest schema and the SHA-256 of every
finalized coverage, event, shot-presence, and overlap CSV before exporting. The
candidate uses the exact `annotations/events.csv` columns and schema, contains
only bounded `snake` events, and retains the finalization ID, source task IDs,
decision basis, reviewer/adjudicator identities, timestamps, signal quality, and
sawtooth provenance. It refuses to write directly to `annotations/events.csv`,
to replace any finalized evidence file, or to replace an existing candidate
unless `--force` is supplied. `no_snake` and `ambiguous` decisions remain in the
finalized coverage/presence records and are never converted into canonical event
rows.

Treat this as a merge candidate, not an automatic promotion. Review its diff,
resolve any duplicate or overlapping interval against the existing canonical
file, merge deliberately, then run `load_annotations()` (or the annotation test
suite) on the result before committing. Archive the candidate and its reported
hash with the same review round.

Running `build` again refuses to replace an existing queue or reviewer file. Never
use `--force` on a package that contains human-completed files. After archiving and
verifying the old round, create a new versioned directory with `--output-dir`
instead. A local copy or Git history is not an archive.

## Evidence custody and archival

Reviewer and adjudication files are non-regenerable human research records. The
repository ignores them to reduce accidental commits, but `.gitignore` is not a
backup, an access control, or a retention system. The review coordinator must use
institution-managed, access-controlled storage with encryption in transit and at
rest, object versioning or immutable snapshots, documented retention, and verified
backup. If that system has no independently verified backup, keep a second encrypted
institutional copy under a different failure domain; do not use a personal cloud
account or a public Git repository.

Archive each stage as a byte-for-byte, timestamped round rather than editing files
in place:

1. At package creation, archive the queue and private selection manifest. Give each
   reviewer access only to their own response file and the reviewer-visible inputs;
   only the coordinator can read the selection manifest.
2. When each review is complete, validate it with `--require-complete`, stop editing
   it, compute its SHA-256, and archive that exact file. Reviewer A must not gain
   access to reviewer B's decisions, or vice versa, before both are frozen.
3. After both freezes, archive the agreement report, adjudication CSV, and its
   provenance manifest. Give the adjudicator read-only access to the frozen inputs
   and write access only to the adjudication work area.
4. After validation and finalization, archive every finalized CSV/JSON manifest and
   the expert-dataset manifest, while retaining the frozen inputs needed to rebuild
   them.

On PowerShell, record hashes without rewriting the files:

```powershell
Get-FileHash -Algorithm SHA256 `
  results/v3/expert_review/reviewer_A_BLINDED.csv
Get-FileHash -Algorithm SHA256 `
  results/v3/expert_review/reviewer_B_BLINDED.csv
Get-FileHash -Algorithm SHA256 `
  results/v3/expert_review/adjudication.csv
```

Store a private `ARCHIVE_MANIFEST` alongside each archived round containing the
round ID, UTC freeze time, custodian and reviewer/adjudicator IDs, original relative
paths, byte sizes, SHA-256 values, storage object/version IDs, access list, retention
policy, and the date/result of a restoration check. A hash provides integrity
linkage, not authorship; use the institution's authenticated audit log or signing
service if reviewer non-repudiation is required. At least one other authorized lab
member should periodically restore a round and verify every recorded hash.

## Scientific use

Keep three evaluation categories separate:

- The complete shot-presence census records adjudicated presence, absence, or
  ambiguity for these 53 selected shots. It is not a population-prevalence sample,
  and ambiguous shots must remain visible in its denominator and reporting.
- Candidate clips measure targeted failure modes and supply hard examples for a
  later training round. Because selection is model-informed, they are not an
  unbiased performance sample.
- Expert negatives are necessary for counting false positives but do not by
  themselves establish precision. A final performance claim requires a
  representative, prospectively frozen expert-labeled set of new shots or campaigns
  that was not used for weak-label training, active-learning selection, architecture
  choices, early stopping, or threshold calibration. Evaluate every prediction in
  scope, retain the positive and negative denominators, and report ambiguous and
  excluded cases.

If adjudicated labels are used to retrain the model, freeze a disjoint expert
test set first. Report shot- or covered-window-level sensitivity and specificity;
event precision, recall, and F1; false-positive events per shot or plasma-second;
temporal IoU; confidence intervals; and ambiguous/excluded counts. Never collapse
`ambiguous` or unreviewed time into
`no_snake`. For event metrics, resample whole shots (or whole campaigns when the
campaign is the intended sampling unit), keeping all events from a sampled unit
together. Do not bootstrap individual events as if events from the same shot were
independent; with few independent units, report the raw counts and qualify the
uncertainty rather than relying on a nominal 95% interval.
