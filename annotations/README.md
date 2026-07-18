# Expert event annotations

`events.csv` is the version-controlled canonical evidence timeline intended for
evaluation. It is deliberately separate from the physics labeler and CNN.
Pseudo-labels from a weak teacher are useful training evidence, but they are
not experimental truth and must never be copied into this file as expert
labels.

The canonical file currently contains exactly one publication-derived reference
event; it is not an independently adjudicated or representative evaluation set:
`fir_1201103019`, `[0.014, 0.017375)` seconds, identified from Schmall 2025
Fig. 1/Fig. 4. The annotator is `publication`. Numeric confidence is blank
because the publication does not state a numerical confidence; assigning one
would invent evidence.

## Schema version 1

The CSV header and order are strict:

| Field | Meaning |
|---|---|
| `schema_version` | Integer schema version; currently `1`. |
| `shot_id` | MST FIR identifier in the form `fir_<digits>`. |
| `start_s` | Inclusive interval start in seconds. |
| `end_s` | Exclusive interval end in seconds. |
| `class` | One of `snake`, `no_snake`, or `ambiguous`. |
| `confidence` | Optional numeric confidence in `[0,1]`; blank means the source did not quantify it. |
| `source` | Traceable evidence such as a publication figure or lab record. |
| `annotator` | Person or provenance responsible for the judgment. |
| `notes` | Optional concise context. |

Rows must be sorted by `(shot_id, start_s, end_s)`. Intervals within a shot
may touch but cannot overlap. Breaking schema changes require incrementing
`SCHEMA_VERSION` in `annotations.py`, migrating the CSV deliberately, and
reviewing the change in version control.

## Unknown time is not negative time

Only an explicit `no_snake` interval is negative truth. Time outside every
expert interval is unannotated, not `no_snake`. `annotations_to_sample_mask()`
therefore returns a NumPy masked array: unannotated samples are masked and fill
with `-1`, while an expert `no_snake` sample is unmasked with value `0`.

```python
from annotations import annotations_to_sample_mask, load_annotations

events = load_annotations()
labels = annotations_to_sample_mask(events, shot_id, time_s)
covered = ~labels.mask
```

Do not call `.filled(0)` on this result; doing so would erase the distinction
between unknown and expert-negative time.

## Double-label and adjudication workflow

1. Two domain experts annotate the same selected scopes independently, blinded to
   model/weak-teacher output and selection reasons. The scopes themselves are
   model-informed and visible, so this is partial rather than anonymous blinding;
   follow `review_protocol.md` for custody and disclosure rules.
2. Keep their draft CSVs separate from the canonical file so overlapping
   independent judgments remain attributable.
3. Compare interval boundaries, classes, confidence, and notes. A third expert
   adjudicates disagreements, consulting the raw diagnostics and cited source.
4. Add only the adjudicated, non-overlapping result to `events.csv`. Preserve
   unresolved cases as `ambiguous`; never force them to `snake` or `no_snake`.
5. Record the adjudication provenance in `annotator`, `source`, and `notes`, and
   review every canonical change in version control.

Model selection, score calibration, and threshold tuning must use a
training/calibration partition.
The final test partition must contain independently adjudicated labels from
shots or campaigns that were untouched during development.
