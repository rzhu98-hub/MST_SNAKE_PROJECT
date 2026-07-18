"""Blinded expert-review and active-learning workflow for MST snake events.

This module does **not** manufacture ground truth.  It turns the current weak
physics detector and CNN into a reproducible sampling instrument for independent
human review.  Every shot receives a full-shot presence screen, while additional
short clips target model/teacher disagreement, uncertainty, likely misses, and
diverse controls.  Selection evidence is stored in a separate manifest that must
not be shown to reviewers until their files are frozen.

The workflow deliberately preserves three different states:

``unreviewed``
    Unknown.  It is represented by a blank label and must never be interpreted as
    a negative.
``no_snake``
    An explicit expert negative judgment for the requested scope.
``ambiguous``
    The reviewer inspected the scope but could not make a defensible binary call.

Two completed reviewer files remain independent inputs.  Agreement diagnostics
produce an adjudication queue, never an automatically promoted canonical label.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from artifact_binding_v3 import validate_artifact_output_paths
from annotations import (
    CSV_COLUMNS as ANNOTATION_EVENT_COLUMNS,
    DEFAULT_ANNOTATIONS_PATH,
    SCHEMA_VERSION as ANNOTATION_SCHEMA_VERSION,
    EventAnnotation,
    EventClass,
    load_annotations,
    validate_annotations,
)
from cnn_v3 import SnakeCNNV3, build_inference_windows, preprocess_fir_shot
from paper_detector import DEFAULT_CHORD_RADII_M, load_fir_hdf5, resample_fir
from predict_v3 import load_frozen_predictor
from training_v3 import interval_iou, intervals_from_centre_predictions
from v3_pipeline import (
    TRAINING_REPORT_SCHEMA,
    WEAK_LABEL_SCHEMA,
    load_weak_teacher_cache,
)


QUEUE_SCHEMA = "mst-snake-review-queue/1"
MANIFEST_SCHEMA = "mst-snake-review-selection-manifest/1"
RENDER_MANIFEST_SCHEMA = "mst-snake-review-figure-manifest/1"
REVIEW_SCHEMA = "mst-snake-independent-review/1"
AGREEMENT_SCHEMA = "mst-snake-reviewer-agreement/1"
ADJUDICATION_SCHEMA = "mst-snake-adjudication-queue/3"
ADJUDICATION_MANIFEST_SCHEMA = "mst-snake-adjudication-template-provenance/2"
FINALIZATION_MANIFEST_SCHEMA = "mst-snake-expert-finalization/2"
FINAL_COVERAGE_SCHEMA = "mst-snake-finalized-expert-coverage/2"
FINAL_EVENT_SCHEMA = "mst-snake-finalized-expert-events/2"
FINAL_PRESENCE_SCHEMA = "mst-snake-finalized-shot-presence/2"
OVERLAP_SCHEMA = "mst-snake-finalized-overlap-flags/1"
EXPERT_DATASET_SCHEMA = "mst-snake-expert-cnn-dataset/1"

QUEUE_COLUMNS = (
    "schema",
    "queue_id",
    "task_id",
    "display_order",
    "scope",
    "shot_id",
    "clip_start_s",
    "clip_end_s",
)
REVIEW_COLUMNS = QUEUE_COLUMNS + (
    "queue_sha256",
    "review_status",
    "label",
    "event_start_s",
    "event_end_s",
    "additional_event_intervals_s",
    "confidence",
    "signal_quality",
    "sawtooth_relation",
    "sawtooth_evidence_source",
    "sawtooth_time_s",
    "reviewer_id",
    "reviewed_utc",
    "notes",
)
ADJUDICATION_COLUMNS = QUEUE_COLUMNS + (
    "queue_sha256",
    "reviewer_a_sha256",
    "reviewer_b_sha256",
    "reviewer_a_id",
    "reviewer_a_label",
    "reviewer_a_event_start_s",
    "reviewer_a_event_end_s",
    "reviewer_a_additional_event_intervals_s",
    "reviewer_a_signal_quality",
    "reviewer_a_sawtooth_relation",
    "reviewer_a_sawtooth_evidence_source",
    "reviewer_a_sawtooth_time_s",
    "reviewer_b_id",
    "reviewer_b_label",
    "reviewer_b_event_start_s",
    "reviewer_b_event_end_s",
    "reviewer_b_additional_event_intervals_s",
    "reviewer_b_signal_quality",
    "reviewer_b_sawtooth_relation",
    "reviewer_b_sawtooth_evidence_source",
    "reviewer_b_sawtooth_time_s",
    "disagreement_reasons",
    "adjudication_status",
    "adjudicator_id",
    "adjudicated_label",
    "adjudicated_event_start_s",
    "adjudicated_event_end_s",
    "adjudicated_additional_event_intervals_s",
    "adjudicated_confidence",
    "adjudicated_signal_quality",
    "adjudicated_sawtooth_relation",
    "adjudicated_sawtooth_evidence_source",
    "adjudicated_sawtooth_time_s",
    "adjudicated_utc",
    "adjudicated_notes",
)
FINAL_COVERAGE_COLUMNS = (
    "schema",
    "finalization_id",
    "shot_id",
    "start_s",
    "end_s",
    "class",
    "source_task_ids",
    "source_scopes",
    "decision_basis",
    "reviewer_a_id",
    "reviewer_b_id",
    "adjudicator_id",
    "reviewer_a_reviewed_utc",
    "reviewer_b_reviewed_utc",
    "adjudicated_utc",
    "reviewer_a_confidence",
    "reviewer_b_confidence",
    "adjudicated_confidence",
    "reviewer_a_signal_quality",
    "reviewer_b_signal_quality",
    "final_signal_quality",
    "reviewer_a_sawtooth_relation",
    "reviewer_a_sawtooth_evidence_source",
    "reviewer_a_sawtooth_time_s",
    "reviewer_b_sawtooth_relation",
    "reviewer_b_sawtooth_evidence_source",
    "reviewer_b_sawtooth_time_s",
    "final_sawtooth_relation",
    "final_sawtooth_evidence_source",
    "final_sawtooth_time_s",
    "sawtooth_assessment_target",
    "source_decisions_json",
    "notes",
)
FINAL_EVENT_COLUMNS = FINAL_COVERAGE_COLUMNS
FINAL_PRESENCE_COLUMNS = (
    "schema",
    "finalization_id",
    "shot_id",
    "shot_start_s",
    "shot_end_s",
    "class",
    "source_task_id",
    "decision_basis",
    "reviewer_a_id",
    "reviewer_b_id",
    "adjudicator_id",
    "reviewer_a_reviewed_utc",
    "reviewer_b_reviewed_utc",
    "adjudicated_utc",
    "reviewer_a_confidence",
    "reviewer_b_confidence",
    "adjudicated_confidence",
    "reviewer_a_signal_quality",
    "reviewer_b_signal_quality",
    "final_signal_quality",
    "reviewer_a_sawtooth_relation",
    "reviewer_a_sawtooth_evidence_source",
    "reviewer_a_sawtooth_time_s",
    "reviewer_b_sawtooth_relation",
    "reviewer_b_sawtooth_evidence_source",
    "reviewer_b_sawtooth_time_s",
    "final_sawtooth_relation",
    "final_sawtooth_evidence_source",
    "final_sawtooth_time_s",
    "sawtooth_assessment_target",
    "notes",
)
OVERLAP_COLUMNS = (
    "schema",
    "shot_id",
    "left_source_task_ids",
    "right_source_task_ids",
    "left_class",
    "right_class",
    "overlap_start_s",
    "overlap_end_s",
    "flag",
)

SCOPES = ("full_shot_presence", "candidate_event")
REVIEW_STATUSES = ("unreviewed", "complete")
LABELS = ("snake", "no_snake", "ambiguous")
SIGNAL_QUALITIES = ("good", "degraded", "unusable")
SAWTOOTH_RELATIONS = (
    "none_observed",
    "observed_in_scope",
    "before",
    "during",
    "after",
    "uncertain",
    "not_assessed",
)


class ReviewWorkflowError(ValueError):
    """Raised for a malformed queue, review, or incompatible checkpoint."""


@dataclass(frozen=True, slots=True)
class SelectionConfig:
    """Configuration frozen into the private selection manifest."""

    seed: int = 20260717
    sample_rate_hz: float = 20_000.0
    window_ms: float = 6.0
    stride_ms: float = 0.25
    minimum_model_event_ms: float = 1.0
    candidate_clip_ms: float = 10.0
    max_active_candidates: int = 64
    max_candidate_clips_per_shot: int = 3
    uncertainty_per_shot: int = 2
    disagreement_iou_threshold: float = 0.25
    diversity_weight: float = 0.35

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0 or self.window_ms <= 0 or self.stride_ms <= 0:
            raise ValueError("sample rate and window/stride lengths must be positive")
        if self.minimum_model_event_ms < 0 or self.candidate_clip_ms <= 0:
            raise ValueError("event and clip lengths must be non-negative/positive")
        if self.max_active_candidates < 0 or self.max_candidate_clips_per_shot < 1:
            raise ValueError("candidate limits are invalid")
        if self.uncertainty_per_shot < 0:
            raise ValueError("uncertainty_per_shot must be non-negative")
        if not 0 <= self.disagreement_iou_threshold <= 1:
            raise ValueError("disagreement_iou_threshold must lie in [0, 1]")
        if not 0 <= self.diversity_weight <= 1:
            raise ValueError("diversity_weight must lie in [0, 1]")


def _bind_frozen_inference_selection_config(
    config: SelectionConfig,
    report: Mapping[str, Any],
    checkpoint_metadata: Mapping[str, Any],
) -> SelectionConfig:
    """Replace inference settings with the byte-bound checkpoint contract."""

    report_window = report.get("window_config")
    checkpoint_window = checkpoint_metadata.get("window_config")
    report_post = report.get("postprocessing_config")
    checkpoint_post = checkpoint_metadata.get("postprocessing_config")
    if not all(
        isinstance(value, Mapping)
        for value in (report_window, checkpoint_window, report_post, checkpoint_post)
    ):
        raise ReviewWorkflowError(
            "checkpoint/report lack frozen window or postprocessing settings"
        )
    try:
        report_values = {
            name: float(report_window[name])
            for name in ("sample_rate_hz", "window_ms", "stride_ms")
        }
        checkpoint_values = {
            name: float(checkpoint_window[name])
            for name in ("sample_rate_hz", "window_ms", "stride_ms")
        }
        report_minimum_s = float(report_post["minimum_event_duration_s"])
        checkpoint_minimum_s = float(
            checkpoint_post["minimum_event_duration_s"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReviewWorkflowError(
            "checkpoint/report frozen inference settings are malformed"
        ) from exc
    numeric_values = (
        *report_values.values(),
        *checkpoint_values.values(),
        report_minimum_s,
        checkpoint_minimum_s,
    )
    if not all(math.isfinite(value) for value in numeric_values):
        raise ReviewWorkflowError("frozen inference settings must be finite")
    for name in report_values:
        if not math.isclose(
            report_values[name], checkpoint_values[name], rel_tol=0.0, abs_tol=1e-12
        ):
            raise ReviewWorkflowError(
                f"checkpoint/report frozen setting {name!r} disagrees"
            )
    if not math.isclose(
        report_minimum_s, checkpoint_minimum_s, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ReviewWorkflowError(
            "checkpoint/report frozen minimum event durations disagree"
        )
    if any(value <= 0.0 for value in report_values.values()) or report_minimum_s < 0.0:
        raise ReviewWorkflowError("frozen inference lengths are invalid")
    return replace(
        config,
        sample_rate_hz=report_values["sample_rate_hz"],
        window_ms=report_values["window_ms"],
        stride_ms=report_values["stride_ms"],
        minimum_model_event_ms=1e3 * report_minimum_s,
    )


@dataclass(frozen=True, slots=True)
class QueueTask:
    schema: str
    queue_id: str
    task_id: str
    display_order: int
    scope: str
    shot_id: str
    clip_start_s: float
    clip_end_s: float


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    task: QueueTask
    queue_sha256: str
    review_status: str
    label: str | None
    event_start_s: float | None
    event_end_s: float | None
    additional_event_intervals_s: tuple[tuple[float, float], ...]
    confidence: float | None
    signal_quality: str | None
    sawtooth_relation: str | None
    sawtooth_evidence_source: str | None
    sawtooth_time_s: float | None
    reviewer_id: str | None
    reviewed_utc: str | None
    notes: str


@dataclass(frozen=True, slots=True)
class AdjudicationRecord:
    task: QueueTask
    adjudication_status: str
    adjudicator_id: str | None
    label: str | None
    event_start_s: float | None
    event_end_s: float | None
    additional_event_intervals_s: tuple[tuple[float, float], ...]
    confidence: float | None
    signal_quality: str | None
    sawtooth_relation: str | None
    sawtooth_evidence_source: str | None
    sawtooth_time_s: float | None
    adjudicated_utc: str | None
    notes: str


@dataclass(frozen=True, slots=True)
class ExpertDatasetBundle:
    features: np.ndarray
    labels: np.ndarray
    shot_ids: np.ndarray
    centre_times_s: np.ndarray


@dataclass(slots=True)
class ShotInference:
    """Continuous inference evidence for one shot (small, resampled arrays)."""

    shot_id: str
    time_s: np.ndarray
    density: np.ndarray
    centre_times_s: np.ndarray
    probabilities: np.ndarray
    teacher_positive: np.ndarray
    plasma_on: np.ndarray
    teacher_events: tuple[tuple[float, float], ...]
    model_intervals: tuple[tuple[float, float], ...]
    split_role: str


@dataclass(slots=True)
class _Candidate:
    shot_id: str
    start_s: float
    end_s: float
    reasons: set[str] = field(default_factory=set)
    priority: float = 0.0
    descriptor: np.ndarray | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class QueueBuildResult:
    tasks: tuple[QueueTask, ...]
    hidden_task_evidence: tuple[dict[str, Any], ...]
    queue_id: str


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    return value


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_plain(payload), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def _atomic_csv(rows: Iterable[Mapping[str, Any]], columns: Sequence[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_review_output_paths(
    outputs: Mapping[str, str | Path],
    *,
    protected_inputs: Mapping[str, str | Path],
) -> dict[str, Path]:
    """Apply the shared alias check with the workflow's public error type."""

    try:
        return validate_artifact_output_paths(
            outputs, protected_inputs=protected_inputs
        )
    except ValueError as exc:
        raise ReviewWorkflowError(str(exc)) from exc


def _sha256_arrays(time_s: np.ndarray, data: np.ndarray) -> str:
    """Match the v3 cache fingerprint over numerical HDF5 content."""

    digest = hashlib.sha256()
    for array in (np.asarray(time_s), np.asarray(data)):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _format_time(value: float) -> str:
    return f"{float(value):.9f}"


def _task_row(task: QueueTask) -> dict[str, str | int]:
    return {
        "schema": task.schema,
        "queue_id": task.queue_id,
        "task_id": task.task_id,
        "display_order": task.display_order,
        "scope": task.scope,
        "shot_id": task.shot_id,
        "clip_start_s": _format_time(task.clip_start_s),
        "clip_end_s": _format_time(task.clip_end_s),
    }


def load_v3_model(
    checkpoint_path: str | Path,
    report_path: str | Path | None = None,
    *,
    device: str = "auto",
) -> tuple[SnakeCNNV3, float, dict[str, Any], torch.device]:
    """Load a byte-bound checkpoint/report pair and its frozen threshold."""

    if report_path is None:
        raise ReviewWorkflowError(
            "expert-review selection requires the checkpoint's bound training report"
        )
    try:
        frozen = load_frozen_predictor(
            checkpoint_path, report_path, device=device
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ReviewWorkflowError(
            f"frozen checkpoint/report verification failed: {exc}"
        ) from exc
    metadata = frozen.artifacts.checkpoint["metadata"]
    return (
        frozen.model,
        frozen.config.threshold,
        metadata,
        torch.device(frozen.resolved_device),
    )


@torch.inference_mode()
def _predict(
    model: torch.nn.Module,
    features: np.ndarray,
    batch_size: int,
    *,
    score_slope: float,
    score_intercept: float,
) -> np.ndarray:
    if not len(features):
        return np.empty(0, dtype=np.float64)
    device = next(model.parameters()).device
    output: list[np.ndarray] = []
    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[start : start + batch_size]).to(device)
        output.append(model(batch).cpu().numpy())
    logits = np.concatenate(output).astype(np.float64)
    transformed = score_slope * logits + score_intercept
    positive = transformed >= 0.0
    probabilities = np.empty_like(transformed)
    probabilities[positive] = 1.0 / (1.0 + np.exp(-transformed[positive]))
    exponent = np.exp(transformed[~positive])
    probabilities[~positive] = exponent / (1.0 + exponent)
    return probabilities


def _teacher_mask(times: np.ndarray, events: Iterable[tuple[float, float]]) -> np.ndarray:
    result = np.zeros(len(times), dtype=bool)
    for start, end in events:
        result |= (times >= start) & (times < end)
    return result


def infer_all_shots(
    *,
    data_dir: str | Path,
    weak_payload: Mapping[str, Any],
    model: SnakeCNNV3,
    threshold: float,
    checkpoint_metadata: Mapping[str, Any],
    config: SelectionConfig,
    batch_size: int = 256,
    verbose: bool = True,
) -> tuple[ShotInference, ...]:
    """Run continuous inference on every cached shot without label filtering."""

    if weak_payload.get("schema") != WEAK_LABEL_SCHEMA:
        raise ReviewWorkflowError("weak teacher payload has an incompatible schema")
    split_lookup: dict[str, str] = {}
    for split, shots in checkpoint_metadata.get("split_shot_names", {}).items():
        for shot in shots:
            split_lookup[str(shot)] = str(split)
    preprocessing = checkpoint_metadata.get("preprocessing_config")
    if not isinstance(preprocessing, Mapping):
        raise ReviewWorkflowError("checkpoint lacks frozen preprocessing settings")
    try:
        baseline_end_s = float(preprocessing["baseline_end_s"])
        scale_percentile = float(preprocessing["scale_percentile"])
        plasma_fraction = float(preprocessing["plasma_fraction"])
        clip_values = tuple(float(value) for value in preprocessing["clip_range"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ReviewWorkflowError("checkpoint preprocessing settings are malformed") from exc
    if len(clip_values) != 2:
        raise ReviewWorkflowError("checkpoint clip_range must contain two values")
    score_calibration = checkpoint_metadata.get("score_calibration")
    if not isinstance(score_calibration, Mapping):
        raise ReviewWorkflowError("checkpoint lacks frozen score calibration")
    try:
        score_slope = float(score_calibration["slope"])
        score_intercept = float(score_calibration["intercept"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ReviewWorkflowError("checkpoint score calibration is malformed") from exc
    if not math.isfinite(score_slope) or score_slope <= 0.0 or not math.isfinite(
        score_intercept
    ):
        raise ReviewWorkflowError("checkpoint score calibration is invalid")

    outputs: list[ShotInference] = []
    records = list(weak_payload["shots"])
    for index, record in enumerate(records, start=1):
        shot_id = str(record["shot_id"])
        raw_time, raw_data = load_fir_hdf5(Path(data_dir) / str(record["file_name"]))
        actual_hash = _sha256_arrays(raw_time, raw_data)
        if actual_hash != record.get("content_sha256"):
            raise ReviewWorkflowError(
                f"raw FIR numerical fingerprint changed for {shot_id}; rebuild the weak cache "
                "and model provenance before creating a review queue"
            )
        time_s, data, _ = resample_fir(raw_time, raw_data, config.sample_rate_hz)
        density, plasma, _ = preprocess_fir_shot(
            time_s,
            data,
            baseline_end_s=baseline_end_s,
            scale_percentile=scale_percentile,
            plasma_fraction=plasma_fraction,
            clip_range=(clip_values[0], clip_values[1]),
        )
        features, windows = build_inference_windows(
            density,
            time_s,
            window_ms=config.window_ms,
            stride_ms=config.stride_ms,
        )
        probabilities = _predict(
            model,
            features,
            batch_size,
            score_slope=score_slope,
            score_intercept=score_intercept,
        )
        teacher_events = tuple(
            (float(event["start_time_s"]), float(event["end_time_s"]))
            for event in record["events"]
        )
        teacher_positive = _teacher_mask(windows.centre_times, teacher_events)
        decisions = probabilities >= threshold
        model_intervals = tuple(
            intervals_from_centre_predictions(
                windows.centre_times,
                decisions,
                centre_step_s=config.stride_ms * 1e-3,
                min_duration_s=config.minimum_model_event_ms * 1e-3,
            )
        )
        outputs.append(
            ShotInference(
                shot_id=shot_id,
                time_s=time_s,
                density=density,
                centre_times_s=windows.centre_times,
                probabilities=probabilities,
                teacher_positive=teacher_positive,
                plasma_on=plasma[windows.centre_indices],
                teacher_events=teacher_events,
                model_intervals=model_intervals,
                split_role=split_lookup.get(shot_id, "not_in_checkpoint_split"),
            )
        )
        if verbose:
            print(
                f"[{index:02d}/{len(records):02d}] {shot_id}: "
                f"teacher={len(teacher_events)}, model={len(model_intervals)}, "
                f"max_p={probabilities.max():.3f}"
            )
    return tuple(outputs)


def _mask_intervals(times: np.ndarray, mask: np.ndarray, step_s: float) -> list[tuple[float, float]]:
    return intervals_from_centre_predictions(
        times, mask, centre_step_s=step_s, min_duration_s=0.0
    )


def _overlap_fraction(interval: tuple[float, float], mask_times: np.ndarray, mask: np.ndarray) -> float:
    selected = (mask_times >= interval[0]) & (mask_times < interval[1])
    return float(mask[selected].mean()) if selected.any() else 0.0


def _interval_max_iou(interval: tuple[float, float], others: Sequence[tuple[float, float]]) -> float:
    return max((interval_iou(interval, other) for other in others), default=0.0)


def _candidate_descriptor(shot: ShotInference, start_s: float, end_s: float) -> np.ndarray:
    centre = 0.5 * (start_s + end_s)
    selected = (shot.centre_times_s >= start_s) & (shot.centre_times_s < end_s)
    if not selected.any():
        selected[np.argmin(np.abs(shot.centre_times_s - centre))] = True
    probability = shot.probabilities[selected]
    time_selected = (shot.time_s >= start_s) & (shot.time_s < end_s)
    if not time_selected.any():
        time_selected[np.argmin(np.abs(shot.time_s - centre))] = True
    density = shot.density[time_selected]
    descriptor = np.concatenate(
        [
            np.asarray(
                [
                    probability.mean(),
                    probability.std(),
                    probability.max(),
                    np.quantile(probability, 0.25),
                    np.quantile(probability, 0.75),
                    shot.teacher_positive[selected].mean(),
                    shot.plasma_on[selected].mean(),
                    end_s - start_s,
                ],
                dtype=np.float64,
            ),
            density.mean(axis=0).astype(np.float64),
            density.std(axis=0).astype(np.float64),
        ]
    )
    return np.nan_to_num(descriptor, nan=0.0, posinf=0.0, neginf=0.0)


def _candidate_evidence(shot: ShotInference, start_s: float, end_s: float) -> dict[str, Any]:
    selected = (shot.centre_times_s >= start_s) & (shot.centre_times_s < end_s)
    if not selected.any():
        selected[np.argmin(np.abs(shot.centre_times_s - 0.5 * (start_s + end_s)))] = True
    probabilities = shot.probabilities[selected]
    return {
        "evidence_interval_s": [float(start_s), float(end_s)],
        "model_probability_mean": float(probabilities.mean()),
        "model_probability_max": float(probabilities.max()),
        "model_probability_min": float(probabilities.min()),
        "teacher_positive_fraction": float(shot.teacher_positive[selected].mean()),
        "plasma_on_fraction": float(shot.plasma_on[selected].mean()),
        "checkpoint_split_role": shot.split_role,
    }


def _add_candidate(candidates: list[_Candidate], candidate: _Candidate) -> None:
    """Merge strongly overlapping evidence regions from the same shot."""

    for existing in candidates:
        if existing.shot_id != candidate.shot_id:
            continue
        intersection = max(0.0, min(existing.end_s, candidate.end_s) - max(existing.start_s, candidate.start_s))
        shortest = min(existing.end_s - existing.start_s, candidate.end_s - candidate.start_s)
        centres_close = abs(
            0.5 * (existing.start_s + existing.end_s)
            - 0.5 * (candidate.start_s + candidate.end_s)
        ) <= 0.0015
        if (shortest > 0 and intersection / shortest >= 0.5) or centres_close:
            existing.start_s = min(existing.start_s, candidate.start_s)
            existing.end_s = max(existing.end_s, candidate.end_s)
            existing.reasons.update(candidate.reasons)
            existing.priority = max(existing.priority, candidate.priority)
            return
    candidates.append(candidate)


def collect_active_candidates(
    shots: Sequence[ShotInference],
    *,
    threshold: float,
    config: SelectionConfig,
) -> list[_Candidate]:
    """Collect auditable model/teacher disagreement and uncertainty candidates."""

    candidates: list[_Candidate] = []
    step_s = config.stride_ms * 1e-3
    for shot in shots:
        decisions = shot.probabilities >= threshold
        teacher_intervals = shot.teacher_events

        for interval in shot.model_intervals:
            iou = _interval_max_iou(interval, teacher_intervals)
            selected = (shot.centre_times_s >= interval[0]) & (shot.centre_times_s < interval[1])
            max_probability = float(shot.probabilities[selected].max()) if selected.any() else threshold
            if iou < config.disagreement_iou_threshold:
                reason = "model_only_candidate"
                priority = 0.80 + 0.20 * max_probability
            else:
                reason = "consensus_positive_control"
                priority = 0.30 + 0.20 * max_probability
            _add_candidate(
                candidates,
                _Candidate(shot.shot_id, *interval, {reason}, priority),
            )

        for interval in teacher_intervals:
            iou = _interval_max_iou(interval, shot.model_intervals)
            selected = (shot.centre_times_s >= interval[0]) & (shot.centre_times_s < interval[1])
            mean_probability = float(shot.probabilities[selected].mean()) if selected.any() else 0.0
            if iou < config.disagreement_iou_threshold:
                _add_candidate(
                    candidates,
                    _Candidate(
                        shot.shot_id,
                        *interval,
                        {"teacher_only_miss"},
                        0.82 + 0.18 * (1.0 - mean_probability),
                    ),
                )
            elif iou < 0.75:
                _add_candidate(
                    candidates,
                    _Candidate(
                        shot.shot_id,
                        *interval,
                        {"teacher_model_boundary_disagreement"},
                        0.65 + 0.25 * (1.0 - iou),
                    ),
                )

        disagreement = decisions != shot.teacher_positive
        for interval in _mask_intervals(shot.centre_times_s, disagreement & shot.plasma_on, step_s):
            selected = (shot.centre_times_s >= interval[0]) & (shot.centre_times_s < interval[1])
            strength = float(np.mean(np.abs(shot.probabilities[selected] - threshold)))
            # Keep the directional failure mode explicit even when an excursion
            # is shorter than the deployment event-duration filter above.
            if np.all(decisions[selected] & ~shot.teacher_positive[selected]):
                directional_reason = "model_only_candidate"
            elif np.all(~decisions[selected] & shot.teacher_positive[selected]):
                directional_reason = "teacher_only_miss"
            else:
                directional_reason = "mixed_direction_disagreement"
            _add_candidate(
                candidates,
                _Candidate(
                    shot.shot_id,
                    *interval,
                    {"teacher_model_disagreement", directional_reason},
                    min(0.98, 0.65 + strength),
                ),
            )

        # Near-threshold windows have maximum decision uncertainty.  Enforce
        # temporal spacing so one noisy transition cannot fill the queue.
        if config.uncertainty_per_shot:
            uncertainty = 1.0 - np.minimum(
                1.0,
                np.abs(shot.probabilities - threshold) / max(threshold, 1 - threshold),
            )
            ranked = np.argsort(-uncertainty)
            chosen_times: list[float] = []
            for index in ranked:
                if not shot.plasma_on[index]:
                    continue
                centre = float(shot.centre_times_s[index])
                if any(abs(centre - previous) < config.candidate_clip_ms * 1e-3 for previous in chosen_times):
                    continue
                chosen_times.append(centre)
                half = 0.5 * step_s
                _add_candidate(
                    candidates,
                    _Candidate(
                        shot.shot_id,
                        centre - half,
                        centre + half,
                        {"model_uncertainty"},
                        0.55 + 0.35 * float(uncertainty[index]),
                    ),
                )
                if len(chosen_times) >= config.uncertainty_per_shot:
                    break

        if not teacher_intervals:
            plasma_indices = np.flatnonzero(shot.plasma_on)
            pool = plasma_indices if len(plasma_indices) else np.arange(len(shot.probabilities))
            index = int(pool[np.argmax(shot.probabilities[pool])])
            centre = float(shot.centre_times_s[index])
            _add_candidate(
                candidates,
                _Candidate(
                    shot.shot_id,
                    centre - 0.5 * step_s,
                    centre + 0.5 * step_s,
                    {"teacher_negative_high_model_score"},
                    0.72 + 0.25 * float(shot.probabilities[index]),
                ),
            )

    shot_lookup = {shot.shot_id: shot for shot in shots}
    for candidate in candidates:
        shot = shot_lookup[candidate.shot_id]
        candidate.descriptor = _candidate_descriptor(shot, candidate.start_s, candidate.end_s)
        candidate.evidence = _candidate_evidence(shot, candidate.start_s, candidate.end_s)
    return candidates


def _primary_reason(candidate: _Candidate) -> str:
    precedence = (
        "publication_positive_control",
        "teacher_negative_high_model_score",
        "model_only_candidate",
        "teacher_only_miss",
        "teacher_model_disagreement",
        "teacher_model_boundary_disagreement",
        "model_uncertainty",
        "consensus_positive_control",
    )
    return next((reason for reason in precedence if reason in candidate.reasons), sorted(candidate.reasons)[0])


def select_diverse_candidates(
    candidates: Sequence[_Candidate], config: SelectionConfig
) -> list[_Candidate]:
    """Select category-balanced candidates with greedy feature diversity."""

    if config.max_active_candidates == 0 or not candidates:
        return []
    descriptors = np.stack([candidate.descriptor for candidate in candidates])
    median = np.median(descriptors, axis=0)
    scale = np.median(np.abs(descriptors - median), axis=0)
    scale[scale < 1e-8] = 1.0
    z = (descriptors - median) / scale
    distances = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).mean(axis=2))
    maximum = float(distances.max())
    if maximum > 0:
        distances /= maximum

    limit = min(config.max_active_candidates, len(candidates))
    selected: list[int] = []
    per_shot: dict[str, int] = {}

    # Reserve small quotas for every evidence mode, including consensus controls.
    quota = max(1, limit // 12)
    for reason in (
        "publication_positive_control",
        "model_only_candidate",
        "teacher_only_miss",
        "teacher_model_disagreement",
        "teacher_model_boundary_disagreement",
        "model_uncertainty",
        "teacher_negative_high_model_score",
        "consensus_positive_control",
    ):
        ranked = sorted(
            (i for i, candidate in enumerate(candidates) if reason in candidate.reasons),
            key=lambda i: (-candidates[i].priority, candidates[i].shot_id, candidates[i].start_s),
        )
        count = 0
        for index in ranked:
            shot_id = candidates[index].shot_id
            if index in selected or per_shot.get(shot_id, 0) >= config.max_candidate_clips_per_shot:
                continue
            selected.append(index)
            per_shot[shot_id] = per_shot.get(shot_id, 0) + 1
            count += 1
            if count >= quota or len(selected) >= limit:
                break
        if len(selected) >= limit:
            break

    priorities = np.asarray([candidate.priority for candidate in candidates])
    p_min, p_max = float(priorities.min()), float(priorities.max())
    priority_scaled = (priorities - p_min) / (p_max - p_min) if p_max > p_min else np.ones_like(priorities)
    while len(selected) < limit:
        best_index: int | None = None
        best_score = -math.inf
        for index, candidate in enumerate(candidates):
            if index in selected:
                continue
            if per_shot.get(candidate.shot_id, 0) >= config.max_candidate_clips_per_shot:
                continue
            diversity = float(distances[index, selected].min()) if selected else 1.0
            score = (
                (1.0 - config.diversity_weight) * priority_scaled[index]
                + config.diversity_weight * diversity
            )
            if score > best_score:
                best_score, best_index = score, index
        if best_index is None:
            break
        selected.append(best_index)
        shot_id = candidates[best_index].shot_id
        per_shot[shot_id] = per_shot.get(shot_id, 0) + 1

    return [candidates[index] for index in selected]


def _opaque_task_id(queue_id: str, scope: str, shot_id: str, start: float, end: float) -> str:
    payload = f"{queue_id}|{scope}|{shot_id}|{start:.9f}|{end:.9f}".encode("ascii")
    return "task_" + hashlib.sha256(payload).hexdigest()[:16]


def build_review_queue(
    shots: Sequence[ShotInference],
    *,
    threshold: float,
    config: SelectionConfig,
    queue_id: str,
    expert_annotations: Sequence[EventAnnotation] = (),
) -> QueueBuildResult:
    """Build a randomized blinded census plus active-learning queue."""

    if not shots:
        raise ReviewWorkflowError("cannot build a review queue without shots")
    shot_ids = [shot.shot_id for shot in shots]
    if len(set(shot_ids)) != len(shot_ids):
        raise ReviewWorkflowError("shot inference contains duplicate shot ids")

    candidates = collect_active_candidates(shots, threshold=threshold, config=config)
    known_shots = set(shot_ids)
    for annotation in expert_annotations:
        if annotation.event_class is not EventClass.SNAKE:
            continue
        if annotation.shot_id not in known_shots:
            raise ReviewWorkflowError(
                f"expert annotation shot {annotation.shot_id!r} is absent from inference"
            )
        _add_candidate(
            candidates,
            _Candidate(
                annotation.shot_id,
                float(annotation.start_s),
                float(annotation.end_s),
                {"publication_positive_control"},
                1.0,
            ),
        )
    # Expert controls were added after the general descriptor pass so compute
    # their model-agnostic selection descriptors and sealed evidence now.
    shot_lookup = {shot.shot_id: shot for shot in shots}
    for candidate in candidates:
        if candidate.descriptor is None:
            shot = shot_lookup[candidate.shot_id]
            candidate.descriptor = _candidate_descriptor(
                shot, candidate.start_s, candidate.end_s
            )
            candidate.evidence = _candidate_evidence(
                shot, candidate.start_s, candidate.end_s
            )
    selected = select_diverse_candidates(candidates, config)
    task_specs: list[tuple[str, str, float, float, dict[str, Any]]] = []
    for shot in shots:
        task_specs.append(
            (
                "full_shot_presence",
                shot.shot_id,
                float(shot.time_s[0]),
                float(shot.time_s[-1]),
                {
                    "selection_reasons": ["complete_53_shot_census"],
                    "purpose": "shot_presence_census",
                    "checkpoint_split_role": shot.split_role,
                    "teacher_event_count": len(shot.teacher_events),
                    "model_event_count": len(shot.model_intervals),
                    "model_probability_max": float(shot.probabilities.max()),
                },
            )
        )

    minimum_clip = config.candidate_clip_ms * 1e-3
    for selection_rank, candidate in enumerate(selected, start=1):
        shot = shot_lookup[candidate.shot_id]
        centre = 0.5 * (candidate.start_s + candidate.end_s)
        duration = max(minimum_clip, candidate.end_s - candidate.start_s + 0.004)
        start = max(float(shot.time_s[0]), centre - 0.5 * duration)
        end = min(float(shot.time_s[-1]), centre + 0.5 * duration)
        if end - start < minimum_clip:
            if start <= shot.time_s[0] + 1e-12:
                end = min(float(shot.time_s[-1]), start + minimum_clip)
            else:
                start = max(float(shot.time_s[0]), end - minimum_clip)
        hidden = dict(candidate.evidence)
        hidden.update(
            {
                "selection_reasons": sorted(candidate.reasons),
                "primary_selection_reason": _primary_reason(candidate),
                "priority_score": float(candidate.priority),
                "active_selection_rank_before_blinding_shuffle": selection_rank,
                "diversity_descriptor": candidate.descriptor.tolist(),
                "purpose": (
                    "publication_review_quality_control"
                    if "publication_positive_control" in candidate.reasons
                    else "development_active_learning"
                ),
            }
        )
        task_specs.append(("candidate_event", candidate.shot_id, start, end, hidden))

    rng = np.random.default_rng(config.seed)
    order = rng.permutation(len(task_specs))
    tasks: list[QueueTask] = []
    hidden_rows: list[dict[str, Any]] = []
    for display_order, spec_index in enumerate(order, start=1):
        scope, shot_id, start, end, hidden = task_specs[int(spec_index)]
        task_id = _opaque_task_id(queue_id, scope, shot_id, start, end)
        task = QueueTask(
            QUEUE_SCHEMA,
            queue_id,
            task_id,
            display_order,
            scope,
            shot_id,
            start,
            end,
        )
        tasks.append(task)
        hidden_rows.append({"task_id": task_id, **hidden})

    return QueueBuildResult(tuple(tasks), tuple(hidden_rows), queue_id)


def write_queue_and_manifest(
    build: QueueBuildResult,
    *,
    queue_path: str | Path,
    manifest_path: str | Path,
    provenance: Mapping[str, Any],
    config: SelectionConfig,
) -> tuple[Path, Path, str]:
    """Write the reviewer-visible queue and private hash-linked manifest."""

    queue_path = Path(queue_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    _atomic_csv((_task_row(task) for task in build.tasks), QUEUE_COLUMNS, queue_path)
    queue_hash = sha256_file(queue_path)
    counts: dict[str, int] = {}
    for row in build.hidden_task_evidence:
        for reason in row["selection_reasons"]:
            counts[reason] = counts.get(reason, 0) + 1
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "queue_id": build.queue_id,
        "queue_path": str(queue_path),
        "queue_sha256": queue_hash,
        "reviewer_blinding": {
            "manifest_must_be_hidden_until_both_reviews_are_frozen": True,
            "visible_queue_contains_model_or_teacher_scores": False,
            "task_order_randomized": True,
            "fully_blinded": False,
            "blinding_scope": (
                "Reviewers are blinded to CNN/teacher evidence and selection reasons, "
                "but shot identifiers, absolute time, and task scope remain visible for "
                "diagnostic retrieval; a known publication shot may be recognizable."
            ),
        },
        "scientific_status": (
            "Selection provenance only. Neither weak-teacher nor CNN output is ground truth, "
            "and active-learning clips are not an unbiased performance test set."
        ),
        "selection_config": asdict(config),
        "task_counts": {
            "all": len(build.tasks),
            "full_shot_presence": sum(task.scope == "full_shot_presence" for task in build.tasks),
            "candidate_event": sum(task.scope == "candidate_event" for task in build.tasks),
            "selection_reason_occurrences": counts,
        },
        "provenance": _plain(provenance),
        "hidden_task_evidence": list(build.hidden_task_evidence),
    }
    _atomic_json(manifest, manifest_path)
    return queue_path, manifest_path, queue_hash


def load_review_queue(path: str | Path) -> tuple[QueueTask, ...]:
    """Strictly load a reviewer-visible queue."""

    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != QUEUE_COLUMNS:
            raise ReviewWorkflowError("review queue has an invalid or reordered header")
        rows = list(reader)
    if not rows:
        raise ReviewWorkflowError("review queue is empty")
    tasks: list[QueueTask] = []
    queue_ids: set[str] = set()
    task_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ReviewWorkflowError(f"queue row {row_number}: wrong number of fields")
        try:
            order = int(row["display_order"])
            start = float(row["clip_start_s"])
            end = float(row["clip_end_s"])
        except ValueError as exc:
            raise ReviewWorkflowError(f"queue row {row_number}: invalid numeric field") from exc
        if row["schema"] != QUEUE_SCHEMA:
            raise ReviewWorkflowError(f"queue row {row_number}: unsupported schema")
        if row["scope"] not in SCOPES:
            raise ReviewWorkflowError(f"queue row {row_number}: invalid scope")
        if not math.isfinite(start) or not math.isfinite(end) or start >= end:
            raise ReviewWorkflowError(f"queue row {row_number}: invalid clip interval")
        queue_ids.add(row["queue_id"])
        if not row["task_id"] or row["task_id"] in task_ids:
            raise ReviewWorkflowError(f"queue row {row_number}: duplicate/blank task_id")
        task_ids.add(row["task_id"])
        tasks.append(
            QueueTask(
                row["schema"], row["queue_id"], row["task_id"], order,
                row["scope"], row["shot_id"], start, end,
            )
        )
    if len(queue_ids) != 1:
        raise ReviewWorkflowError("all queue rows must share exactly one queue_id")
    if [task.display_order for task in tasks] != list(range(1, len(tasks) + 1)):
        raise ReviewWorkflowError("queue rows must be in contiguous display_order")
    return tuple(tasks)


def write_review_template(
    queue_path: str | Path,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Create a blank independent-review file tied to the exact queue hash."""

    queue_file = Path(queue_path).resolve()
    resolved = _validate_review_output_paths(
        {"review template": output_path},
        protected_inputs={"review queue": queue_file},
    )
    output = resolved["review template"]
    tasks = load_review_queue(queue_file)
    queue_hash = sha256_file(queue_file)
    rows = []
    for task in tasks:
        row = _task_row(task)
        row.update(
            {
                "schema": REVIEW_SCHEMA,
                "queue_sha256": queue_hash,
                "review_status": "unreviewed",
                "label": "",
                "event_start_s": "",
                "event_end_s": "",
                "additional_event_intervals_s": "",
                "confidence": "",
                "signal_quality": "",
                "sawtooth_relation": "",
                "sawtooth_evidence_source": "",
                "sawtooth_time_s": "",
                "reviewer_id": "",
                "reviewed_utc": "",
                "notes": "",
            }
        )
        rows.append(row)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite reviewer CSV that may contain human work: {output}"
        )
    _atomic_csv(rows, REVIEW_COLUMNS, output)
    return output


def _optional_float(raw: str, *, field_name: str, row_number: int) -> float | None:
    if raw == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ReviewWorkflowError(f"review row {row_number}: {field_name} must be numeric") from exc
    if not math.isfinite(value):
        raise ReviewWorkflowError(f"review row {row_number}: {field_name} must be finite")
    return value


def _validate_sawtooth_assessment(
    *,
    task: QueueTask,
    label: str,
    relation: str,
    source: str,
    sawtooth_time_s: float | None,
    event_start_s: float | None,
    event_end_s: float | None,
    context: str,
) -> None:
    """Validate a measured crash time and its explicitly defined target.

    Relative values (before/during/after) refer only to the primary bounded
    snake event. ``observed_in_scope`` records a timed crash in a negative,
    ambiguous, full-shot, or otherwise event-unbounded review scope.
    """

    if relation not in SAWTOOTH_RELATIONS:
        raise ReviewWorkflowError(f"{context}: invalid sawtooth_relation")
    if relation == "not_assessed":
        if source or sawtooth_time_s is not None:
            raise ReviewWorkflowError(
                f"{context}: not_assessed sawtooth fields must be blank"
            )
        return
    if not source.strip() or source != source.strip():
        raise ReviewWorkflowError(
            f"{context}: assessed sawtooth relation requires a diagnostic source"
        )
    timed = {"observed_in_scope", "before", "during", "after"}
    if relation in timed and sawtooth_time_s is None:
        raise ReviewWorkflowError(
            f"{context}: timed sawtooth relation requires sawtooth_time_s"
        )
    if relation == "none_observed" and sawtooth_time_s is not None:
        raise ReviewWorkflowError(
            f"{context}: none_observed must not invent a sawtooth time"
        )
    if sawtooth_time_s is not None and not (
        task.clip_start_s <= sawtooth_time_s <= task.clip_end_s
    ):
        raise ReviewWorkflowError(
            f"{context}: sawtooth_time_s must lie within the reviewed scope"
        )
    if relation in {"before", "during", "after"}:
        if (
            task.scope != "candidate_event"
            or label != "snake"
            or event_start_s is None
            or event_end_s is None
        ):
            raise ReviewWorkflowError(
                f"{context}: before/during/after require a bounded primary snake event"
            )
        assert sawtooth_time_s is not None
        valid = (
            sawtooth_time_s < event_start_s
            if relation == "before"
            else event_start_s <= sawtooth_time_s < event_end_s
            if relation == "during"
            else sawtooth_time_s >= event_end_s
        )
        if not valid:
            raise ReviewWorkflowError(
                f"{context}: sawtooth_time_s contradicts relation to the primary event"
            )


def _parse_additional_intervals(
    raw: str,
    *,
    row_number: int,
    clip_start_s: float,
    clip_end_s: float,
) -> tuple[tuple[float, float], ...]:
    if raw == "":
        return ()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReviewWorkflowError(
            f"row {row_number}: additional_event_intervals_s must be JSON"
        ) from exc
    if not isinstance(payload, list):
        raise ReviewWorkflowError(
            f"row {row_number}: additional_event_intervals_s must be a JSON list"
        )
    intervals: list[tuple[float, float]] = []
    for index, item in enumerate(payload):
        if (
            not isinstance(item, list)
            or len(item) != 2
            or isinstance(item[0], bool)
            or isinstance(item[1], bool)
        ):
            raise ReviewWorkflowError(
                f"row {row_number}: additional interval {index} must be [start_s, end_s]"
            )
        try:
            start, end = float(item[0]), float(item[1])
        except (TypeError, ValueError) as exc:
            raise ReviewWorkflowError(
                f"row {row_number}: additional interval {index} must be numeric"
            ) from exc
        if not clip_start_s <= start < end <= clip_end_s:
            raise ReviewWorkflowError(
                f"row {row_number}: additional interval {index} lies outside the clip"
            )
        intervals.append((start, end))
    if intervals != sorted(intervals):
        raise ReviewWorkflowError(
            f"row {row_number}: additional event intervals must be sorted"
        )
    for left, right in zip(intervals, intervals[1:]):
        if right[0] < left[1]:
            raise ReviewWorkflowError(
                f"row {row_number}: additional event intervals must not overlap"
            )
    return tuple(intervals)


def _intervals_json(intervals: Sequence[tuple[float, float]]) -> str:
    if not intervals:
        return ""
    return json.dumps(
        [[round(float(start), 9), round(float(end), 9)] for start, end in intervals],
        separators=(",", ":"),
    )


def _parse_iso_utc(raw: str, row_number: int) -> datetime:
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReviewWorkflowError(f"review row {row_number}: reviewed_utc is not ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ReviewWorkflowError(f"review row {row_number}: reviewed_utc must include a timezone")
    return parsed


def validate_review_csv(
    review_path: str | Path,
    queue_path: str | Path,
    *,
    require_complete: bool = False,
) -> tuple[ReviewRecord, ...]:
    """Validate immutable queue fields and explicit unknown/negative semantics."""

    tasks = load_review_queue(queue_path)
    expected_hash = sha256_file(queue_path)
    with Path(review_path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != REVIEW_COLUMNS:
            raise ReviewWorkflowError("review file has an invalid or reordered header")
        rows = list(reader)
    if len(rows) != len(tasks):
        raise ReviewWorkflowError("review file must contain exactly one row per queue task")

    records: list[ReviewRecord] = []
    completed_reviewers: set[str] = set()
    for row_number, (row, task) in enumerate(zip(rows, tasks), start=2):
        if None in row or any(value is None for value in row.values()):
            raise ReviewWorkflowError(f"review row {row_number}: wrong number of fields")
        immutable = _task_row(task)
        immutable["schema"] = REVIEW_SCHEMA
        for key in QUEUE_COLUMNS:
            if row[key] != str(immutable[key]):
                raise ReviewWorkflowError(
                    f"review row {row_number}: immutable queue field {key!r} changed"
                )
        if row["queue_sha256"] != expected_hash:
            raise ReviewWorkflowError(f"review row {row_number}: queue hash mismatch")
        status = row["review_status"]
        if status not in REVIEW_STATUSES:
            raise ReviewWorkflowError(f"review row {row_number}: invalid review_status")
        event_start = _optional_float(row["event_start_s"], field_name="event_start_s", row_number=row_number)
        event_end = _optional_float(row["event_end_s"], field_name="event_end_s", row_number=row_number)
        additional_intervals = _parse_additional_intervals(
            row["additional_event_intervals_s"],
            row_number=row_number,
            clip_start_s=task.clip_start_s,
            clip_end_s=task.clip_end_s,
        )
        confidence = _optional_float(row["confidence"], field_name="confidence", row_number=row_number)
        sawtooth_time = _optional_float(
            row["sawtooth_time_s"], field_name="sawtooth_time_s", row_number=row_number
        )

        if status == "unreviewed":
            fields = (
                "label", "event_start_s", "event_end_s", "additional_event_intervals_s",
                "confidence", "signal_quality", "sawtooth_relation",
                "sawtooth_evidence_source", "sawtooth_time_s", "reviewer_id",
                "reviewed_utc", "notes",
            )
            if any(row[field] for field in fields):
                raise ReviewWorkflowError(
                    f"review row {row_number}: unreviewed rows must keep all response fields blank"
                )
            if require_complete:
                raise ReviewWorkflowError(f"review row {row_number}: review is incomplete")
            records.append(
                ReviewRecord(
                    task, expected_hash, status, None, None, None, (), None,
                    None, None, None, None, None, None, "",
                )
            )
            continue

        label = row["label"]
        if label not in LABELS:
            raise ReviewWorkflowError(f"review row {row_number}: invalid completed label")
        if confidence is None or not 0 <= confidence <= 1:
            raise ReviewWorkflowError(f"review row {row_number}: confidence must lie in [0, 1]")
        if row["signal_quality"] not in SIGNAL_QUALITIES:
            raise ReviewWorkflowError(f"review row {row_number}: invalid signal_quality")
        if row["signal_quality"] == "unusable" and row["label"] != "ambiguous":
            raise ReviewWorkflowError(
                f"review row {row_number}: unusable signal must remain ambiguous"
            )
        sawtooth_source = row["sawtooth_evidence_source"]
        if not row["reviewer_id"].strip() or row["reviewer_id"] != row["reviewer_id"].strip():
            raise ReviewWorkflowError(f"review row {row_number}: reviewer_id is required and trimmed")
        _parse_iso_utc(row["reviewed_utc"], row_number)
        completed_reviewers.add(row["reviewer_id"])

        if task.scope == "candidate_event" and label == "snake":
            if event_start is None or event_end is None:
                raise ReviewWorkflowError(
                    f"review row {row_number}: candidate snake requires event boundaries"
                )
            if not task.clip_start_s <= event_start < event_end <= task.clip_end_s:
                raise ReviewWorkflowError(
                    f"review row {row_number}: event must lie within the review clip"
                )
            if additional_intervals and additional_intervals[0][0] < event_end:
                raise ReviewWorkflowError(
                    f"review row {row_number}: primary and additional event intervals must be sorted and non-overlapping"
                )
        elif event_start is not None or event_end is not None or additional_intervals:
            raise ReviewWorkflowError(
                f"review row {row_number}: boundaries are only allowed for candidate_event snake"
            )
        _validate_sawtooth_assessment(
            task=task,
            label=label,
            relation=row["sawtooth_relation"],
            source=sawtooth_source,
            sawtooth_time_s=sawtooth_time,
            event_start_s=event_start,
            event_end_s=event_end,
            context=f"review row {row_number}",
        )
        records.append(
            ReviewRecord(
                task, expected_hash, status, label, event_start, event_end,
                additional_intervals, confidence,
                row["signal_quality"], row["sawtooth_relation"], sawtooth_source,
                sawtooth_time, row["reviewer_id"],
                row["reviewed_utc"], row["notes"],
            )
        )

    if len(completed_reviewers) > 1:
        raise ReviewWorkflowError("one independent review file must contain exactly one reviewer_id")
    if require_complete and len(completed_reviewers) != 1:
        raise ReviewWorkflowError("completed review has no unique reviewer_id")
    return tuple(records)


def _cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        return math.nan
    observed = float(np.mean(np.asarray(a) == np.asarray(b)))
    pa = np.asarray([a.count(label) / len(a) for label in LABELS])
    pb = np.asarray([b.count(label) / len(b) for label in LABELS])
    expected = float(np.dot(pa, pb))
    return 1.0 if expected == 1.0 and observed == 1.0 else (observed - expected) / (1.0 - expected)


def _record_interval_evidence(
    record: ReviewRecord,
) -> tuple[tuple[tuple[float, float], str], ...]:
    """Return interval evidence without turning shot presence into an event."""

    if record.label == "snake":
        if record.task.scope == "candidate_event":
            assert record.event_start_s is not None and record.event_end_s is not None
            return (
                ((record.event_start_s, record.event_end_s), "snake"),
                *tuple((interval, "snake") for interval in record.additional_event_intervals_s),
            )
        return ()
    if record.label == "no_snake" or (
        record.label == "ambiguous" and record.task.scope == "candidate_event"
    ):
        return (
            ((record.task.clip_start_s, record.task.clip_end_s), str(record.label)),
        )
    return ()


def reviewer_agreement(
    reviewer_a: Sequence[ReviewRecord],
    reviewer_b: Sequence[ReviewRecord],
    *,
    boundary_iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute agreement and adjudication diagnostics without creating truth."""

    if len(reviewer_a) != len(reviewer_b) or not reviewer_a:
        raise ReviewWorkflowError("reviewer files must cover the same non-empty queue")
    if not 0 <= boundary_iou_threshold <= 1:
        raise ValueError("boundary_iou_threshold must lie in [0, 1]")
    if any(record.review_status != "complete" for record in (*reviewer_a, *reviewer_b)):
        raise ReviewWorkflowError("agreement requires two completed review files")
    id_a = {record.reviewer_id for record in reviewer_a}
    id_b = {record.reviewer_id for record in reviewer_b}
    if len(id_a) != 1 or len(id_b) != 1 or id_a == id_b:
        raise ReviewWorkflowError("reviewer files must have distinct reviewer_id values")
    for a, b in zip(reviewer_a, reviewer_b):
        if a.task != b.task or a.queue_sha256 != b.queue_sha256:
            raise ReviewWorkflowError("reviewer files do not refer to the exact same queue")

    labels_a = [str(record.label) for record in reviewer_a]
    labels_b = [str(record.label) for record in reviewer_b]
    confusion = {label: {other: 0 for other in LABELS} for label in LABELS}
    for a, b in zip(labels_a, labels_b):
        confusion[a][b] += 1

    reasons_by_task: dict[str, list[str]] = {
        record.task.task_id: [] for record in reviewer_a
    }
    boundary_ious: list[float] = []
    onset_differences: list[float] = []
    for a, b in zip(reviewer_a, reviewer_b):
        reasons = reasons_by_task[a.task.task_id]
        if a.label != b.label:
            reasons.append("label_disagreement")
        if "ambiguous" in (a.label, b.label):
            reasons.append("ambiguous_judgment")
        if (
            a.confidence is not None
            and b.confidence is not None
            and abs(a.confidence - b.confidence) >= 0.40
        ):
            reasons.append("confidence_disagreement")
        if (
            a.task.scope == "candidate_event"
            and a.label == b.label == "snake"
            and a.event_start_s is not None and a.event_end_s is not None
            and b.event_start_s is not None and b.event_end_s is not None
        ):
            iou = interval_iou(
                (a.event_start_s, a.event_end_s), (b.event_start_s, b.event_end_s)
            )
            boundary_ious.append(float(iou))
            onset_differences.append(abs(a.event_start_s - b.event_start_s))
            intervals_a = (
                (a.event_start_s, a.event_end_s),
                *a.additional_event_intervals_s,
            )
            intervals_b = (
                (b.event_start_s, b.event_end_s),
                *b.additional_event_intervals_s,
            )
            exact_intervals = len(intervals_a) == len(intervals_b) and all(
                math.isclose(left[0], right[0], abs_tol=1e-12)
                and math.isclose(left[1], right[1], abs_tol=1e-12)
                for left, right in zip(intervals_a, intervals_b)
            )
            if not exact_intervals:
                reasons.append("boundary_consensus_required")
            if iou < boundary_iou_threshold:
                reasons.append("boundary_disagreement")
        if a.signal_quality != b.signal_quality:
            reasons.append("signal_quality_disagreement")
        if "unusable" in (a.signal_quality, b.signal_quality):
            reasons.append("unusable_signal")
        if (
            a.sawtooth_relation != b.sawtooth_relation
            or a.sawtooth_evidence_source != b.sawtooth_evidence_source
            or a.sawtooth_time_s != b.sawtooth_time_s
        ):
            reasons.append("sawtooth_assessment_disagreement")

    # A per-task agreement can still contradict another task (for example a
    # full-shot no_snake judgment enclosing a candidate snake). Flag both tasks
    # for third-party review instead of applying an implicit scope hierarchy.
    for reviewer_records in (reviewer_a, reviewer_b):
        for left_index, left in enumerate(reviewer_records):
            left_evidence = _record_interval_evidence(left)
            if not left_evidence:
                continue
            for right in reviewer_records[left_index + 1 :]:
                if right.task.shot_id != left.task.shot_id:
                    continue
                right_evidence = _record_interval_evidence(right)
                if not right_evidence:
                    continue
                conflict = any(
                    min(left_interval[1], right_interval[1])
                    - max(left_interval[0], right_interval[0])
                    > 0
                    and left_class != right_class
                    for left_interval, left_class in left_evidence
                    for right_interval, right_class in right_evidence
                )
                if conflict:
                    for task_id in (left.task.task_id, right.task.task_id):
                        if "cross_task_class_conflict" not in reasons_by_task[task_id]:
                            reasons_by_task[task_id].append("cross_task_class_conflict")
                partial_positive_overlap = any(
                    min(left_interval[1], right_interval[1])
                    - max(left_interval[0], right_interval[0])
                    > 0
                    and left_class == right_class == "snake"
                    and not (
                        math.isclose(left_interval[0], right_interval[0], abs_tol=1e-12)
                        and math.isclose(left_interval[1], right_interval[1], abs_tol=1e-12)
                    )
                    for left_interval, left_class in left_evidence
                    for right_interval, right_class in right_evidence
                )
                if partial_positive_overlap:
                    for task_id in (left.task.task_id, right.task.task_id):
                        if (
                            "cross_task_positive_overlap"
                            not in reasons_by_task[task_id]
                        ):
                            reasons_by_task[task_id].append(
                                "cross_task_positive_overlap"
                            )

    adjudication: list[dict[str, Any]] = []
    for a, b in zip(reviewer_a, reviewer_b):
        reasons = reasons_by_task[a.task.task_id]
        if reasons:
            adjudication.append(
                {
                    "task_id": a.task.task_id,
                    "scope": a.task.scope,
                    "shot_id": a.task.shot_id,
                    "reasons": reasons,
                    "reviewer_a_label": a.label,
                    "reviewer_b_label": b.label,
                    "reviewer_a_confidence": a.confidence,
                    "reviewer_b_confidence": b.confidence,
                }
            )

    scope_metrics: dict[str, Any] = {}
    for scope in SCOPES:
        indices = [i for i, record in enumerate(reviewer_a) if record.task.scope == scope]
        if indices:
            left = [labels_a[i] for i in indices]
            right = [labels_b[i] for i in indices]
            scope_metrics[scope] = {
                "n": len(indices),
                "exact_label_agreement": float(np.mean(np.asarray(left) == np.asarray(right))),
                "cohen_kappa": float(_cohen_kappa(left, right)),
            }
    return {
        "schema": AGREEMENT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "queue_id": reviewer_a[0].task.queue_id,
        "queue_sha256": reviewer_a[0].queue_sha256,
        "reviewer_a_id": next(iter(id_a)),
        "reviewer_b_id": next(iter(id_b)),
        "n_tasks": len(reviewer_a),
        "exact_label_agreement": float(np.mean(np.asarray(labels_a) == np.asarray(labels_b))),
        "cohen_kappa": float(_cohen_kappa(labels_a, labels_b)),
        "confusion_matrix_rows_a_columns_b": confusion,
        "scope_metrics": scope_metrics,
        "joint_snake_boundary_count": len(boundary_ious),
        "mean_boundary_iou": float(np.mean(boundary_ious)) if boundary_ious else None,
        "median_onset_difference_ms": (
            1e3 * float(np.median(onset_differences)) if onset_differences else None
        ),
        "boundary_iou_threshold": float(boundary_iou_threshold),
        "adjudication_count": len(adjudication),
        "adjudication_tasks": adjudication,
        "auto_promoted_to_ground_truth": False,
        "scientific_status": (
            "Agreement diagnostic only. Disagreements require independent adjudication; "
            "neither reviewer, weak teacher, nor CNN is automatically treated as truth."
        ),
    }


def write_adjudication_template(
    records_a: Sequence[ReviewRecord],
    records_b: Sequence[ReviewRecord],
    diagnostics: Mapping[str, Any],
    output_path: str | Path,
    *,
    reviewer_a_sha256: str,
    reviewer_b_sha256: str,
    overwrite: bool = False,
) -> Path:
    task_lookup = {record.task.task_id: (record, records_b[index]) for index, record in enumerate(records_a)}
    rows: list[dict[str, Any]] = []
    for diagnostic in diagnostics["adjudication_tasks"]:
        a, b = task_lookup[diagnostic["task_id"]]
        row = _task_row(a.task)
        row["schema"] = ADJUDICATION_SCHEMA
        row.update(
            {
                "queue_sha256": a.queue_sha256,
                "reviewer_a_sha256": reviewer_a_sha256,
                "reviewer_b_sha256": reviewer_b_sha256,
                "reviewer_a_id": a.reviewer_id,
                "reviewer_a_label": a.label,
                "reviewer_a_event_start_s": "" if a.event_start_s is None else _format_time(a.event_start_s),
                "reviewer_a_event_end_s": "" if a.event_end_s is None else _format_time(a.event_end_s),
                "reviewer_a_additional_event_intervals_s": _intervals_json(
                    a.additional_event_intervals_s
                ),
                "reviewer_a_signal_quality": a.signal_quality,
                "reviewer_a_sawtooth_relation": a.sawtooth_relation,
                "reviewer_a_sawtooth_evidence_source": a.sawtooth_evidence_source,
                "reviewer_a_sawtooth_time_s": (
                    "" if a.sawtooth_time_s is None else _format_time(a.sawtooth_time_s)
                ),
                "reviewer_b_id": b.reviewer_id,
                "reviewer_b_label": b.label,
                "reviewer_b_event_start_s": "" if b.event_start_s is None else _format_time(b.event_start_s),
                "reviewer_b_event_end_s": "" if b.event_end_s is None else _format_time(b.event_end_s),
                "reviewer_b_additional_event_intervals_s": _intervals_json(
                    b.additional_event_intervals_s
                ),
                "reviewer_b_signal_quality": b.signal_quality,
                "reviewer_b_sawtooth_relation": b.sawtooth_relation,
                "reviewer_b_sawtooth_evidence_source": b.sawtooth_evidence_source,
                "reviewer_b_sawtooth_time_s": (
                    "" if b.sawtooth_time_s is None else _format_time(b.sawtooth_time_s)
                ),
                "disagreement_reasons": ";".join(diagnostic["reasons"]),
                "adjudication_status": "unreviewed",
                "adjudicator_id": "",
                "adjudicated_label": "",
                "adjudicated_event_start_s": "",
                "adjudicated_event_end_s": "",
                "adjudicated_additional_event_intervals_s": "",
                "adjudicated_confidence": "",
                "adjudicated_signal_quality": "",
                "adjudicated_sawtooth_relation": "",
                "adjudicated_sawtooth_evidence_source": "",
                "adjudicated_sawtooth_time_s": "",
                "adjudicated_utc": "",
                "adjudicated_notes": "",
            }
        )
        rows.append(row)
    output = Path(output_path).resolve()
    provenance_path = output.with_suffix(output.suffix + ".manifest.json")
    existing = [path for path in (output, provenance_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "refusing to overwrite adjudication CSV/provenance that may contain human "
            f"work: {[str(path) for path in existing]}"
        )
    _atomic_csv(rows, ADJUDICATION_COLUMNS, output)
    frozen_threshold = float(diagnostics["boundary_iou_threshold"])
    _atomic_json(
        {
            "schema": ADJUDICATION_MANIFEST_SCHEMA,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "adjudication_csv": str(output),
            "queue_id": diagnostics["queue_id"],
            "queue_sha256": diagnostics["queue_sha256"],
            "reviewer_a_sha256": reviewer_a_sha256,
            "reviewer_b_sha256": reviewer_b_sha256,
            "boundary_iou_threshold": frozen_threshold,
            "flagged_task_ids": [
                item["task_id"] for item in diagnostics["adjudication_tasks"]
            ],
        },
        provenance_path,
    )
    return output


def validate_adjudication_csv(
    adjudication_path: str | Path,
    queue_path: str | Path,
    reviewer_a_path: str | Path,
    reviewer_b_path: str | Path,
    *,
    require_complete: bool = False,
    boundary_iou_threshold: float | None = None,
) -> tuple[AdjudicationRecord, ...]:
    """Validate a third-party adjudication against both frozen review files."""

    records_a = validate_review_csv(reviewer_a_path, queue_path, require_complete=True)
    records_b = validate_review_csv(reviewer_b_path, queue_path, require_complete=True)
    provenance_path = Path(adjudication_path).resolve().with_suffix(
        Path(adjudication_path).suffix + ".manifest.json"
    )
    if not provenance_path.exists():
        raise ReviewWorkflowError(
            "adjudication provenance manifest is required to freeze selection settings"
        )
    with provenance_path.open(encoding="utf-8") as handle:
        provenance = json.load(handle)
    if provenance.get("schema") != ADJUDICATION_MANIFEST_SCHEMA:
        raise ReviewWorkflowError("adjudication provenance has an incompatible schema")
    frozen_threshold = float(provenance.get("boundary_iou_threshold", math.nan))
    if not 0 <= frozen_threshold <= 1:
        raise ReviewWorkflowError("adjudication provenance has an invalid IoU threshold")
    if boundary_iou_threshold is not None and not math.isclose(
        float(boundary_iou_threshold), frozen_threshold, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ReviewWorkflowError(
            "requested boundary IoU threshold differs from the frozen adjudication threshold"
        )
    diagnostics = reviewer_agreement(
        records_a, records_b, boundary_iou_threshold=frozen_threshold
    )
    expected_hash_a = sha256_file(reviewer_a_path)
    expected_hash_b = sha256_file(reviewer_b_path)
    frozen_fields = {
        "queue_sha256": sha256_file(queue_path),
        "reviewer_a_sha256": expected_hash_a,
        "reviewer_b_sha256": expected_hash_b,
    }
    for key, expected in frozen_fields.items():
        if provenance.get(key) != expected:
            raise ReviewWorkflowError(
                f"adjudication provenance {key} does not match frozen inputs"
            )
    expected_by_task = {
        item["task_id"]: item for item in diagnostics["adjudication_tasks"]
    }
    expected_order = list(expected_by_task)
    if provenance.get("flagged_task_ids") != expected_order:
        raise ReviewWorkflowError(
            "adjudication provenance task list differs from recomputed frozen diagnostics"
        )
    task_lookup = {
        record.task.task_id: (record, records_b[index])
        for index, record in enumerate(records_a)
    }

    with Path(adjudication_path).open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != ADJUDICATION_COLUMNS:
            raise ReviewWorkflowError(
                "adjudication file has an invalid or reordered header"
            )
        rows = list(reader)
    if [row.get("task_id") for row in rows] != expected_order:
        raise ReviewWorkflowError(
            "adjudication file must contain exactly the currently flagged tasks in order"
        )

    adjudicators: set[str] = set()
    output: list[AdjudicationRecord] = []
    reviewer_ids = {records_a[0].reviewer_id, records_b[0].reviewer_id}
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: wrong number of fields"
            )
        diagnostic = expected_by_task[row["task_id"]]
        a, b = task_lookup[row["task_id"]]
        immutable = _task_row(a.task)
        immutable["schema"] = ADJUDICATION_SCHEMA
        for key in QUEUE_COLUMNS:
            if row[key] != str(immutable[key]):
                raise ReviewWorkflowError(
                    f"adjudication row {row_number}: immutable queue field {key!r} changed"
                )
        expected_fields = {
            "queue_sha256": a.queue_sha256,
            "reviewer_a_sha256": expected_hash_a,
            "reviewer_b_sha256": expected_hash_b,
            "reviewer_a_id": str(a.reviewer_id),
            "reviewer_a_label": str(a.label),
            "reviewer_a_event_start_s": (
                "" if a.event_start_s is None else _format_time(a.event_start_s)
            ),
            "reviewer_a_event_end_s": (
                "" if a.event_end_s is None else _format_time(a.event_end_s)
            ),
            "reviewer_a_additional_event_intervals_s": _intervals_json(
                a.additional_event_intervals_s
            ),
            "reviewer_a_signal_quality": str(a.signal_quality),
            "reviewer_a_sawtooth_relation": str(a.sawtooth_relation),
            "reviewer_a_sawtooth_evidence_source": str(
                a.sawtooth_evidence_source or ""
            ),
            "reviewer_a_sawtooth_time_s": (
                "" if a.sawtooth_time_s is None else _format_time(a.sawtooth_time_s)
            ),
            "reviewer_b_id": str(b.reviewer_id),
            "reviewer_b_label": str(b.label),
            "reviewer_b_event_start_s": (
                "" if b.event_start_s is None else _format_time(b.event_start_s)
            ),
            "reviewer_b_event_end_s": (
                "" if b.event_end_s is None else _format_time(b.event_end_s)
            ),
            "reviewer_b_additional_event_intervals_s": _intervals_json(
                b.additional_event_intervals_s
            ),
            "reviewer_b_signal_quality": str(b.signal_quality),
            "reviewer_b_sawtooth_relation": str(b.sawtooth_relation),
            "reviewer_b_sawtooth_evidence_source": str(
                b.sawtooth_evidence_source or ""
            ),
            "reviewer_b_sawtooth_time_s": (
                "" if b.sawtooth_time_s is None else _format_time(b.sawtooth_time_s)
            ),
            "disagreement_reasons": ";".join(diagnostic["reasons"]),
        }
        for key, expected in expected_fields.items():
            if row[key] != expected:
                raise ReviewWorkflowError(
                    f"adjudication row {row_number}: frozen provenance field {key!r} changed"
                )

        status = row["adjudication_status"]
        if status not in REVIEW_STATUSES:
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: invalid adjudication_status"
            )
        event_start = _optional_float(
            row["adjudicated_event_start_s"],
            field_name="adjudicated_event_start_s",
            row_number=row_number,
        )
        event_end = _optional_float(
            row["adjudicated_event_end_s"],
            field_name="adjudicated_event_end_s",
            row_number=row_number,
        )
        additional_intervals = _parse_additional_intervals(
            row["adjudicated_additional_event_intervals_s"],
            row_number=row_number,
            clip_start_s=a.task.clip_start_s,
            clip_end_s=a.task.clip_end_s,
        )
        confidence = _optional_float(
            row["adjudicated_confidence"],
            field_name="adjudicated_confidence",
            row_number=row_number,
        )
        sawtooth_time = _optional_float(
            row["adjudicated_sawtooth_time_s"],
            field_name="adjudicated_sawtooth_time_s",
            row_number=row_number,
        )
        if status == "unreviewed":
            response_fields = (
                "adjudicator_id",
                "adjudicated_label",
                "adjudicated_event_start_s",
                "adjudicated_event_end_s",
                "adjudicated_additional_event_intervals_s",
                "adjudicated_confidence",
                "adjudicated_signal_quality",
                "adjudicated_sawtooth_relation",
                "adjudicated_sawtooth_evidence_source",
                "adjudicated_sawtooth_time_s",
                "adjudicated_utc",
                "adjudicated_notes",
            )
            if any(row[field] for field in response_fields):
                raise ReviewWorkflowError(
                    f"adjudication row {row_number}: unreviewed response fields must be blank"
                )
            if require_complete:
                raise ReviewWorkflowError(
                    f"adjudication row {row_number}: adjudication is incomplete"
                )
            output.append(
                AdjudicationRecord(
                    a.task,
                    status,
                    None,
                    None,
                    None,
                    None,
                    (),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    "",
                )
            )
            continue

        adjudicator_id = row["adjudicator_id"]
        if (
            not adjudicator_id.strip()
            or adjudicator_id != adjudicator_id.strip()
            or adjudicator_id in reviewer_ids
        ):
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: adjudicator must be a distinct trimmed identity"
            )
        adjudicators.add(adjudicator_id)
        label = row["adjudicated_label"]
        if label not in LABELS:
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: invalid adjudicated_label"
            )
        if confidence is None or not 0 <= confidence <= 1:
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: confidence must lie in [0, 1]"
            )
        signal_quality = row["adjudicated_signal_quality"]
        if signal_quality not in SIGNAL_QUALITIES:
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: invalid adjudicated_signal_quality"
            )
        if signal_quality == "unusable" and label != "ambiguous":
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: unusable signal must remain ambiguous"
            )
        sawtooth_relation = row["adjudicated_sawtooth_relation"]
        sawtooth_source = row["adjudicated_sawtooth_evidence_source"]
        adjudicated_time = _parse_iso_utc(row["adjudicated_utc"], row_number)
        reviewer_time = max(
            _parse_iso_utc(str(a.reviewed_utc), row_number),
            _parse_iso_utc(str(b.reviewed_utc), row_number),
        )
        if adjudicated_time <= reviewer_time:
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: adjudication timestamp must follow both reviews"
            )
        if a.task.scope == "candidate_event" and label == "snake":
            if event_start is None or event_end is None:
                raise ReviewWorkflowError(
                    f"adjudication row {row_number}: candidate snake requires boundaries"
                )
            if not a.task.clip_start_s <= event_start < event_end <= a.task.clip_end_s:
                raise ReviewWorkflowError(
                    f"adjudication row {row_number}: event must lie within the review clip"
                )
            if additional_intervals and additional_intervals[0][0] < event_end:
                raise ReviewWorkflowError(
                    f"adjudication row {row_number}: event intervals must be sorted and non-overlapping"
                )
        elif event_start is not None or event_end is not None or additional_intervals:
            raise ReviewWorkflowError(
                f"adjudication row {row_number}: boundaries are only valid for candidate snake"
            )
        _validate_sawtooth_assessment(
            task=a.task,
            label=label,
            relation=sawtooth_relation,
            source=sawtooth_source,
            sawtooth_time_s=sawtooth_time,
            event_start_s=event_start,
            event_end_s=event_end,
            context=f"adjudication row {row_number}",
        )
        output.append(
            AdjudicationRecord(
                a.task,
                status,
                adjudicator_id,
                label,
                event_start,
                event_end,
                additional_intervals,
                confidence,
                signal_quality,
                sawtooth_relation,
                sawtooth_source or None,
                sawtooth_time,
                row["adjudicated_utc"],
                row["adjudicated_notes"],
            )
        )

    if len(adjudicators) > 1:
        raise ReviewWorkflowError(
            "one adjudication file must use one stable adjudicator identity"
        )
    if require_complete and rows and len(adjudicators) != 1:
        raise ReviewWorkflowError(
            "completed adjudication has no stable third-party identity"
        )
    return tuple(output)


def _final_decisions(
    records_a: Sequence[ReviewRecord],
    records_b: Sequence[ReviewRecord],
    adjudications: Sequence[AdjudicationRecord],
) -> list[dict[str, Any]]:
    adjudicated = {record.task.task_id: record for record in adjudications}
    decisions: list[dict[str, Any]] = []
    for a, b in zip(records_a, records_b):
        adjudication = adjudicated.get(a.task.task_id)
        if adjudication is not None:
            if adjudication.adjudication_status != "complete":
                raise ReviewWorkflowError("finalization requires completed adjudication")
            label = str(adjudication.label)
            event_start = adjudication.event_start_s
            event_end = adjudication.event_end_s
            additional_intervals = adjudication.additional_event_intervals_s
            basis = "third_party_adjudication"
            adjudicator_id = str(adjudication.adjudicator_id)
            adjudicated_confidence: float | None = adjudication.confidence
            final_signal_quality = str(adjudication.signal_quality)
            final_sawtooth_relation = str(adjudication.sawtooth_relation)
            final_sawtooth_evidence_source = (
                adjudication.sawtooth_evidence_source or ""
            )
            final_sawtooth_time_s = adjudication.sawtooth_time_s
            adjudicated_notes = adjudication.notes
        else:
            if a.label != b.label:
                raise ReviewWorkflowError(
                    f"task {a.task.task_id} has an unadjudicated label disagreement"
                )
            label = str(a.label)
            event_start = a.event_start_s
            event_end = a.event_end_s
            additional_intervals = a.additional_event_intervals_s
            if label == "snake" and a.task.scope == "candidate_event":
                intervals_a = (
                    (float(a.event_start_s), float(a.event_end_s)),
                    *a.additional_event_intervals_s,
                )
                intervals_b = (
                    (float(b.event_start_s), float(b.event_end_s)),
                    *b.additional_event_intervals_s,
                )
                if len(intervals_a) != len(intervals_b) or any(
                    not math.isclose(left[0], right[0], abs_tol=1e-12)
                    or not math.isclose(left[1], right[1], abs_tol=1e-12)
                    for left, right in zip(intervals_a, intervals_b)
                ):
                    raise ReviewWorkflowError(
                        f"task {a.task.task_id} has unadjudicated boundary differences"
                    )
            if a.signal_quality != b.signal_quality:
                raise ReviewWorkflowError(
                    f"task {a.task.task_id} has an unadjudicated signal-quality difference"
                )
            if (
                a.sawtooth_relation != b.sawtooth_relation
                or a.sawtooth_evidence_source != b.sawtooth_evidence_source
                or a.sawtooth_time_s != b.sawtooth_time_s
            ):
                raise ReviewWorkflowError(
                    f"task {a.task.task_id} has an unadjudicated sawtooth-assessment difference"
                )
            basis = "independent_reviewer_consensus"
            adjudicator_id = ""
            adjudicated_confidence = None
            final_signal_quality = str(a.signal_quality)
            final_sawtooth_relation = str(a.sawtooth_relation)
            final_sawtooth_evidence_source = a.sawtooth_evidence_source or ""
            final_sawtooth_time_s = a.sawtooth_time_s
            adjudicated_notes = ""
        notes = " | ".join(
            part
            for part in (
                f"reviewer_a: {a.notes}" if a.notes else "",
                f"reviewer_b: {b.notes}" if b.notes else "",
                f"adjudicator: {adjudicated_notes}" if adjudicated_notes else "",
            )
            if part
        )
        decisions.append(
            {
                "task": a.task,
                "label": label,
                "event_start_s": event_start,
                "event_end_s": event_end,
                "additional_event_intervals_s": additional_intervals,
                "decision_basis": basis,
                "reviewer_a_id": str(a.reviewer_id),
                "reviewer_b_id": str(b.reviewer_id),
                "adjudicator_id": adjudicator_id,
                "reviewer_a_reviewed_utc": str(a.reviewed_utc),
                "reviewer_b_reviewed_utc": str(b.reviewed_utc),
                "adjudicated_utc": (
                    "" if adjudication is None else str(adjudication.adjudicated_utc)
                ),
                "reviewer_a_confidence": a.confidence,
                "reviewer_b_confidence": b.confidence,
                "adjudicated_confidence": adjudicated_confidence,
                "reviewer_a_signal_quality": str(a.signal_quality),
                "reviewer_b_signal_quality": str(b.signal_quality),
                "final_signal_quality": final_signal_quality,
                "reviewer_a_sawtooth_relation": str(a.sawtooth_relation),
                "reviewer_a_sawtooth_evidence_source": (
                    a.sawtooth_evidence_source or ""
                ),
                "reviewer_a_sawtooth_time_s": a.sawtooth_time_s,
                "reviewer_b_sawtooth_relation": str(b.sawtooth_relation),
                "reviewer_b_sawtooth_evidence_source": (
                    b.sawtooth_evidence_source or ""
                ),
                "reviewer_b_sawtooth_time_s": b.sawtooth_time_s,
                "final_sawtooth_relation": final_sawtooth_relation,
                "final_sawtooth_evidence_source": final_sawtooth_evidence_source,
                "final_sawtooth_time_s": final_sawtooth_time_s,
                "notes": notes,
            }
        )
    return decisions


def _coverage_row(
    decision: Mapping[str, Any],
    *,
    finalization_id: str,
    start_s: float,
    end_s: float,
    event_schema: bool = False,
) -> dict[str, Any]:
    task: QueueTask = decision["task"]
    source_decision = {
        "task_id": task.task_id,
        "scope": task.scope,
        "exported_interval_s": [float(start_s), float(end_s)],
        "class": decision["label"],
        "decision_basis": decision["decision_basis"],
        "reviewer_a_id": decision["reviewer_a_id"],
        "reviewer_b_id": decision["reviewer_b_id"],
        "adjudicator_id": decision["adjudicator_id"],
        "reviewer_a_reviewed_utc": decision["reviewer_a_reviewed_utc"],
        "reviewer_b_reviewed_utc": decision["reviewer_b_reviewed_utc"],
        "adjudicated_utc": decision["adjudicated_utc"],
        "reviewer_a_confidence": decision["reviewer_a_confidence"],
        "reviewer_b_confidence": decision["reviewer_b_confidence"],
        "adjudicated_confidence": decision["adjudicated_confidence"],
        "reviewer_a_signal_quality": decision["reviewer_a_signal_quality"],
        "reviewer_b_signal_quality": decision["reviewer_b_signal_quality"],
        "final_signal_quality": decision["final_signal_quality"],
        "reviewer_a_sawtooth_relation": decision[
            "reviewer_a_sawtooth_relation"
        ],
        "reviewer_a_sawtooth_evidence_source": decision[
            "reviewer_a_sawtooth_evidence_source"
        ],
        "reviewer_a_sawtooth_time_s": decision["reviewer_a_sawtooth_time_s"],
        "reviewer_b_sawtooth_relation": decision[
            "reviewer_b_sawtooth_relation"
        ],
        "reviewer_b_sawtooth_evidence_source": decision[
            "reviewer_b_sawtooth_evidence_source"
        ],
        "reviewer_b_sawtooth_time_s": decision["reviewer_b_sawtooth_time_s"],
        "final_sawtooth_relation": decision["final_sawtooth_relation"],
        "final_sawtooth_evidence_source": decision[
            "final_sawtooth_evidence_source"
        ],
        "final_sawtooth_time_s": decision["final_sawtooth_time_s"],
        "sawtooth_assessment_target": (
            "primary_event"
            if decision["final_sawtooth_relation"] in {"before", "during", "after"}
            else "review_scope"
        ),
        "notes": decision["notes"],
    }
    return {
        "schema": FINAL_EVENT_SCHEMA if event_schema else FINAL_COVERAGE_SCHEMA,
        "finalization_id": finalization_id,
        "shot_id": task.shot_id,
        "start_s": _format_time(start_s),
        "end_s": _format_time(end_s),
        "class": decision["label"],
        "source_task_ids": task.task_id,
        "source_scopes": task.scope,
        "decision_basis": decision["decision_basis"],
        "reviewer_a_id": decision["reviewer_a_id"],
        "reviewer_b_id": decision["reviewer_b_id"],
        "adjudicator_id": decision["adjudicator_id"],
        "reviewer_a_reviewed_utc": decision["reviewer_a_reviewed_utc"],
        "reviewer_b_reviewed_utc": decision["reviewer_b_reviewed_utc"],
        "adjudicated_utc": decision["adjudicated_utc"],
        "reviewer_a_confidence": decision["reviewer_a_confidence"],
        "reviewer_b_confidence": decision["reviewer_b_confidence"],
        "adjudicated_confidence": (
            ""
            if decision["adjudicated_confidence"] is None
            else decision["adjudicated_confidence"]
        ),
        "reviewer_a_signal_quality": decision["reviewer_a_signal_quality"],
        "reviewer_b_signal_quality": decision["reviewer_b_signal_quality"],
        "final_signal_quality": decision["final_signal_quality"],
        "reviewer_a_sawtooth_relation": decision["reviewer_a_sawtooth_relation"],
        "reviewer_a_sawtooth_evidence_source": decision[
            "reviewer_a_sawtooth_evidence_source"
        ],
        "reviewer_a_sawtooth_time_s": (
            ""
            if decision["reviewer_a_sawtooth_time_s"] is None
            else _format_time(float(decision["reviewer_a_sawtooth_time_s"]))
        ),
        "reviewer_b_sawtooth_relation": decision["reviewer_b_sawtooth_relation"],
        "reviewer_b_sawtooth_evidence_source": decision[
            "reviewer_b_sawtooth_evidence_source"
        ],
        "reviewer_b_sawtooth_time_s": (
            ""
            if decision["reviewer_b_sawtooth_time_s"] is None
            else _format_time(float(decision["reviewer_b_sawtooth_time_s"]))
        ),
        "final_sawtooth_relation": decision["final_sawtooth_relation"],
        "final_sawtooth_evidence_source": decision[
            "final_sawtooth_evidence_source"
        ],
        "final_sawtooth_time_s": (
            ""
            if decision["final_sawtooth_time_s"] is None
            else _format_time(float(decision["final_sawtooth_time_s"]))
        ),
        "sawtooth_assessment_target": (
            "primary_event"
            if decision["final_sawtooth_relation"] in {"before", "during", "after"}
            else "review_scope"
        ),
        "source_decisions_json": json.dumps(
            [source_decision], sort_keys=True, separators=(",", ":"), allow_nan=False
        ),
        "notes": decision["notes"],
    }


def _deduplicate_exact_coverage(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for source in rows:
        key = (
            str(source["shot_id"]),
            str(source["start_s"]),
            str(source["end_s"]),
            str(source["class"]),
        )
        if key not in grouped:
            grouped[key] = dict(source)
            continue
        target = grouped[key]
        for field_name in ("source_task_ids", "source_scopes", "decision_basis"):
            values = set(str(target[field_name]).split(";")) | set(
                str(source[field_name]).split(";")
            )
            target[field_name] = ";".join(sorted(values))
        combined_decisions = json.loads(str(target["source_decisions_json"])) + json.loads(
            str(source["source_decisions_json"])
        )
        unique_decisions = {
            json.dumps(item, sort_keys=True, separators=(",", ":")): item
            for item in combined_decisions
        }
        target["source_decisions_json"] = json.dumps(
            [unique_decisions[key] for key in sorted(unique_decisions)],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        if source.get("notes"):
            target["notes"] = " | ".join(
                part for part in (target.get("notes", ""), source["notes"]) if part
            )
    return sorted(
        grouped.values(),
        key=lambda row: (row["shot_id"], float(row["start_s"]), float(row["end_s"]), row["class"]),
    )


def _overlap_flags(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1 :]:
            if left["shot_id"] != right["shot_id"]:
                continue
            start = max(float(left["start_s"]), float(right["start_s"]))
            end = min(float(left["end_s"]), float(right["end_s"]))
            if end <= start:
                continue
            same_class = left["class"] == right["class"]
            flags.append(
                {
                    "schema": OVERLAP_SCHEMA,
                    "shot_id": left["shot_id"],
                    "left_source_task_ids": left["source_task_ids"],
                    "right_source_task_ids": right["source_task_ids"],
                    "left_class": left["class"],
                    "right_class": right["class"],
                    "overlap_start_s": _format_time(start),
                    "overlap_end_s": _format_time(end),
                    "flag": "same_class_overlap" if same_class else "class_conflict",
                }
            )
    return flags


def finalize_expert_reviews(
    *,
    queue_path: str | Path,
    reviewer_a_path: str | Path,
    reviewer_b_path: str | Path,
    adjudication_path: str | Path,
    output_dir: str | Path,
    selection_manifest_path: str | Path | None = None,
    figure_manifest_path: str | Path | None = None,
    boundary_iou_threshold: float | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Finalize attributable expert evidence without touching canonical events.csv."""

    queue_path = Path(queue_path).resolve()
    reviewer_a_path = Path(reviewer_a_path).resolve()
    reviewer_b_path = Path(reviewer_b_path).resolve()
    adjudication_path = Path(adjudication_path).resolve()
    output_dir = Path(output_dir).resolve()
    coverage_path = output_dir / "finalized_expert_coverage.csv"
    event_path = output_dir / "finalized_expert_events.csv"
    presence_path = output_dir / "finalized_shot_presence.csv"
    overlap_path = output_dir / "finalized_overlap_flags.csv"
    manifest_path = output_dir / "finalization_manifest.json"
    destinations = (coverage_path, event_path, presence_path, overlap_path, manifest_path)
    canonical = DEFAULT_ANNOTATIONS_PATH.resolve()
    protected_inputs: dict[str, Path] = {
        "review queue": queue_path,
        "reviewer A evidence": reviewer_a_path,
        "reviewer B evidence": reviewer_b_path,
        "adjudication evidence": adjudication_path,
        "adjudication provenance": adjudication_path.with_suffix(
            adjudication_path.suffix + ".manifest.json"
        ),
        "canonical annotations": canonical,
    }
    if selection_manifest_path is not None:
        protected_inputs["selection manifest"] = Path(selection_manifest_path)
    _validate_review_output_paths(
        {
            "finalized coverage": coverage_path,
            "finalized events": event_path,
            "finalized shot presence": presence_path,
            "finalized overlap flags": overlap_path,
            "finalization manifest": manifest_path,
        },
        protected_inputs=protected_inputs,
    )
    if any(path == canonical for path in destinations):
        raise ReviewWorkflowError("finalization may not overwrite annotations/events.csv")
    existing = [path for path in destinations if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite finalized expert evidence: {[str(path) for path in existing]}"
        )

    records_a = validate_review_csv(reviewer_a_path, queue_path, require_complete=True)
    records_b = validate_review_csv(reviewer_b_path, queue_path, require_complete=True)
    adjudications = validate_adjudication_csv(
        adjudication_path,
        queue_path,
        reviewer_a_path,
        reviewer_b_path,
        require_complete=True,
        boundary_iou_threshold=boundary_iou_threshold,
    )
    input_hashes = {
        "queue_sha256": sha256_file(queue_path),
        "reviewer_a_sha256": sha256_file(reviewer_a_path),
        "reviewer_b_sha256": sha256_file(reviewer_b_path),
        "adjudication_sha256": sha256_file(adjudication_path),
        "adjudication_manifest_sha256": sha256_file(
            adjudication_path.with_suffix(adjudication_path.suffix + ".manifest.json")
        ),
        "workflow_sha256": sha256_file(Path(__file__).resolve()),
    }
    selection_payload: dict[str, Any] | None = None
    if selection_manifest_path is not None:
        selection_manifest_path = Path(selection_manifest_path).resolve()
        with selection_manifest_path.open(encoding="utf-8") as handle:
            selection_payload = json.load(handle)
        if selection_payload.get("schema") != MANIFEST_SCHEMA:
            raise ReviewWorkflowError("selection manifest has an incompatible schema")
        if selection_payload.get("queue_sha256") != input_hashes["queue_sha256"]:
            raise ReviewWorkflowError("selection manifest does not match the frozen queue")
        input_hashes["selection_manifest_sha256"] = sha256_file(
            selection_manifest_path
        )
    figure_payload: dict[str, Any] | None = None
    if figure_manifest_path is not None:
        if selection_manifest_path is None:
            raise ReviewWorkflowError(
                "figure provenance requires the matching private selection manifest"
            )
        figure_manifest_path = Path(figure_manifest_path).resolve()
        with figure_manifest_path.open(encoding="utf-8") as handle:
            figure_payload = json.load(handle)
        if figure_payload.get("schema") != RENDER_MANIFEST_SCHEMA:
            raise ReviewWorkflowError("review-figure manifest has an incompatible schema")
        if figure_payload.get("queue_sha256") != input_hashes["queue_sha256"]:
            raise ReviewWorkflowError("review-figure manifest does not match the queue")
        if figure_payload.get("selection_manifest_sha256") != input_hashes.get(
            "selection_manifest_sha256"
        ):
            raise ReviewWorkflowError(
                "review-figure manifest does not match the selection manifest"
            )
        if figure_payload.get("complete_queue_rendered") is not True:
            raise ReviewWorkflowError(
                "review-figure manifest does not cover the complete frozen queue"
            )
        queue_task_ids = {task.task_id for task in records_a}
        figure_rows = figure_payload.get("figures")
        if not isinstance(figure_rows, list) or {
            str(row.get("task_id"))
            for row in figure_rows
            if isinstance(row, Mapping)
        } != queue_task_ids:
            raise ReviewWorkflowError("review-figure task coverage is incomplete")
        for row in figure_rows:
            if not isinstance(row, Mapping):
                raise ReviewWorkflowError("review-figure manifest contains malformed rows")
            figure_path = Path(str(row.get("path", ""))).resolve()
            if not figure_path.is_file() or sha256_file(figure_path) != row.get("sha256"):
                raise ReviewWorkflowError(
                    f"review figure fingerprint changed for task {row.get('task_id')}"
                )
        input_hashes["figure_manifest_sha256"] = sha256_file(
            figure_manifest_path
        )

    finalization_id = "expert_" + hashlib.sha256(
        json.dumps(input_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    decisions = _final_decisions(records_a, records_b, adjudications)
    presence_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    seen_presence_shots: set[str] = set()
    for decision in decisions:
        task: QueueTask = decision["task"]
        label = str(decision["label"])
        if task.scope == "full_shot_presence":
            if task.shot_id in seen_presence_shots:
                raise ReviewWorkflowError(
                    f"multiple full-shot presence tasks exist for {task.shot_id}"
                )
            seen_presence_shots.add(task.shot_id)
            presence_rows.append(
                {
                    "schema": FINAL_PRESENCE_SCHEMA,
                    "finalization_id": finalization_id,
                    "shot_id": task.shot_id,
                    "shot_start_s": _format_time(task.clip_start_s),
                    "shot_end_s": _format_time(task.clip_end_s),
                    "class": label,
                    "source_task_id": task.task_id,
                    "decision_basis": decision["decision_basis"],
                    "reviewer_a_id": decision["reviewer_a_id"],
                    "reviewer_b_id": decision["reviewer_b_id"],
                    "adjudicator_id": decision["adjudicator_id"],
                    "reviewer_a_reviewed_utc": decision[
                        "reviewer_a_reviewed_utc"
                    ],
                    "reviewer_b_reviewed_utc": decision[
                        "reviewer_b_reviewed_utc"
                    ],
                    "adjudicated_utc": decision["adjudicated_utc"],
                    "reviewer_a_confidence": decision["reviewer_a_confidence"],
                    "reviewer_b_confidence": decision["reviewer_b_confidence"],
                    "adjudicated_confidence": (
                        ""
                        if decision["adjudicated_confidence"] is None
                        else decision["adjudicated_confidence"]
                    ),
                    "reviewer_a_signal_quality": decision[
                        "reviewer_a_signal_quality"
                    ],
                    "reviewer_b_signal_quality": decision[
                        "reviewer_b_signal_quality"
                    ],
                    "final_signal_quality": decision["final_signal_quality"],
                    "reviewer_a_sawtooth_relation": decision[
                        "reviewer_a_sawtooth_relation"
                    ],
                    "reviewer_a_sawtooth_evidence_source": decision[
                        "reviewer_a_sawtooth_evidence_source"
                    ],
                    "reviewer_a_sawtooth_time_s": (
                        ""
                        if decision["reviewer_a_sawtooth_time_s"] is None
                        else _format_time(
                            float(decision["reviewer_a_sawtooth_time_s"])
                        )
                    ),
                    "reviewer_b_sawtooth_relation": decision[
                        "reviewer_b_sawtooth_relation"
                    ],
                    "reviewer_b_sawtooth_evidence_source": decision[
                        "reviewer_b_sawtooth_evidence_source"
                    ],
                    "reviewer_b_sawtooth_time_s": (
                        ""
                        if decision["reviewer_b_sawtooth_time_s"] is None
                        else _format_time(
                            float(decision["reviewer_b_sawtooth_time_s"])
                        )
                    ),
                    "final_sawtooth_relation": decision[
                        "final_sawtooth_relation"
                    ],
                    "final_sawtooth_evidence_source": decision[
                        "final_sawtooth_evidence_source"
                    ],
                    "final_sawtooth_time_s": (
                        ""
                        if decision["final_sawtooth_time_s"] is None
                        else _format_time(float(decision["final_sawtooth_time_s"]))
                    ),
                    "sawtooth_assessment_target": "review_scope",
                    "notes": decision["notes"],
                }
            )
            # A positive full-shot screen establishes presence only. Without
            # expert boundaries it cannot become a positive sample interval.
            if label in {"snake", "ambiguous"}:
                continue
            coverage_rows.append(
                _coverage_row(
                    decision,
                    finalization_id=finalization_id,
                    start_s=task.clip_start_s,
                    end_s=task.clip_end_s,
                )
            )
        elif label == "snake":
            assert decision["event_start_s"] is not None
            assert decision["event_end_s"] is not None
            coverage_rows.append(
                _coverage_row(
                    decision,
                    finalization_id=finalization_id,
                    start_s=float(decision["event_start_s"]),
                    end_s=float(decision["event_end_s"]),
                )
            )
            for additional_start, additional_end in decision[
                "additional_event_intervals_s"
            ]:
                coverage_rows.append(
                    _coverage_row(
                        decision,
                        finalization_id=finalization_id,
                        start_s=float(additional_start),
                        end_s=float(additional_end),
                    )
                )
        else:
            coverage_rows.append(
                _coverage_row(
                    decision,
                    finalization_id=finalization_id,
                    start_s=task.clip_start_s,
                    end_s=task.clip_end_s,
                )
            )

    coverage_rows = _deduplicate_exact_coverage(coverage_rows)
    overlap_rows = _overlap_flags(coverage_rows)
    unsafe_overlaps = [
        row
        for row in overlap_rows
        if row["flag"] == "class_conflict" or row["left_class"] == "snake"
    ]
    if unsafe_overlaps:
        raise ReviewWorkflowError(
            f"finalized evidence contains {len(unsafe_overlaps)} unsafe cross-task "
            "overlap(s): a class conflict or partially overlapping positive event; "
            "no finalized output was written; tasks require explicit cross-task "
            "adjudication or corrected non-overlapping event boundaries: "
            + json.dumps(unsafe_overlaps[:10], sort_keys=True)
        )

    event_rows = []
    for row in coverage_rows:
        if row["class"] == "snake":
            event = dict(row)
            event["schema"] = FINAL_EVENT_SCHEMA
            event_rows.append(event)
    presence_rows.sort(key=lambda row: row["shot_id"])
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_csv(coverage_rows, FINAL_COVERAGE_COLUMNS, coverage_path)
    _atomic_csv(event_rows, FINAL_EVENT_COLUMNS, event_path)
    _atomic_csv(presence_rows, FINAL_PRESENCE_COLUMNS, presence_path)
    _atomic_csv(overlap_rows, OVERLAP_COLUMNS, overlap_path)

    outputs = {
        "coverage_csv": str(coverage_path),
        "coverage_sha256": sha256_file(coverage_path),
        "events_csv": str(event_path),
        "events_sha256": sha256_file(event_path),
        "shot_presence_csv": str(presence_path),
        "shot_presence_sha256": sha256_file(presence_path),
        "overlap_flags_csv": str(overlap_path),
        "overlap_flags_sha256": sha256_file(overlap_path),
    }
    manifest = {
        "schema": FINALIZATION_MANIFEST_SCHEMA,
        "finalization_id": finalization_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input_paths": {
            "queue": str(queue_path),
            "reviewer_a": str(reviewer_a_path),
            "reviewer_b": str(reviewer_b_path),
            "adjudication": str(adjudication_path),
            "selection_manifest": (
                None
                if selection_manifest_path is None
                else str(selection_manifest_path)
            ),
            "figure_manifest": (
                None if figure_manifest_path is None else str(figure_manifest_path)
            ),
        },
        "input_sha256": input_hashes,
        "outputs": outputs,
        "counts": {
            "shot_presence": len(presence_rows),
            "coverage_intervals": len(coverage_rows),
            "snake_event_intervals": len(event_rows),
            "explicit_no_snake_intervals": sum(
                row["class"] == "no_snake" for row in coverage_rows
            ),
            "ambiguous_intervals": sum(
                row["class"] == "ambiguous" for row in coverage_rows
            ),
            "overlap_flags": len(overlap_rows),
        },
        "semantics": {
            "unknown_outside_coverage_is_negative": False,
            "full_shot_snake_without_boundaries_exported_as_event": False,
            "full_shot_ambiguous_exported_as_interval_coverage": False,
            "weak_or_cnn_labels_promoted": False,
            "signal_quality_and_sawtooth_assessments_preserved": True,
            "exact_duplicate_intervals_deduplicated_with_all_task_ids_retained": True,
            "cross_class_or_positive_event_partial_overlaps_rejected": True,
            "redundant_same_class_non_event_overlaps_flagged": True,
        },
        "canonical_annotations_file_modified": False,
        "canonical_annotations_path": str(canonical),
        "selection_provenance_embedded": selection_payload is not None,
        "review_figure_provenance_embedded": figure_payload is not None,
    }
    _atomic_json(manifest, manifest_path)
    return {"manifest_path": str(manifest_path), **manifest}


def expert_window_labels(
    time_s: np.ndarray,
    centre_indices: np.ndarray,
    intervals: Sequence[tuple[float, float, str]],
    *,
    label_support_ms: float = 1.0,
) -> np.ndarray:
    """Assign only fully expert-covered windows; unknown remains ``-1``.

    Return codes are ``1`` snake, ``0`` explicit no-snake, ``2`` ambiguous, and
    ``-1`` unknown or a support window crossing a coverage boundary. Conflicting
    interval classes raise instead of applying a hidden precedence rule.
    """

    time_s = np.asarray(time_s, dtype=np.float64)
    centres = np.asarray(centre_indices, dtype=np.int64)
    if time_s.ndim != 1 or len(time_s) < 2 or np.any(np.diff(time_s) <= 0):
        raise ReviewWorkflowError("expert label time axis must be strictly increasing")
    if centres.ndim != 1 or np.any(centres < 0) or np.any(centres >= len(time_s)):
        raise ReviewWorkflowError("centre_indices are outside the expert label time axis")
    if label_support_ms <= 0:
        raise ValueError("label_support_ms must be positive")
    sample_codes = np.full(len(time_s), -1, dtype=np.int8)
    class_code = {"no_snake": 0, "snake": 1, "ambiguous": 2}
    for start, end, label in intervals:
        if label not in class_code or not np.isfinite(start) or not np.isfinite(end) or start >= end:
            raise ReviewWorkflowError("invalid finalized expert coverage interval")
        selected = (time_s >= start) & (time_s < end)
        code = class_code[label]
        conflict = selected & (sample_codes >= 0) & (sample_codes != code)
        if conflict.any():
            raise ReviewWorkflowError(
                "conflicting finalized expert classes overlap on the resampled time axis"
            )
        sample_codes[selected] = code

    sample_rate = 1.0 / float(np.median(np.diff(time_s)))
    support_n = max(1, int(round(label_support_ms * 1e-3 * sample_rate)))
    left_n = support_n // 2
    right_n = support_n - left_n
    lo = np.clip(centres - left_n, 0, len(time_s))
    hi = np.clip(centres + right_n, 0, len(time_s))
    support_len = hi - lo
    result = np.full(len(centres), -1, dtype=np.int8)
    for code in (0, 1, 2):
        prefix = np.concatenate(([0], np.cumsum(sample_codes == code, dtype=np.int64)))
        count = prefix[hi] - prefix[lo]
        result[count == support_len] = code
    return result


def expert_feature_window_labels(
    time_s: np.ndarray,
    start_indices: np.ndarray,
    feature_window_n: int,
    intervals: Sequence[tuple[float, float, str]],
) -> np.ndarray:
    """Require every sample in the actual CNN feature window to have one class."""

    time_s = np.asarray(time_s, dtype=np.float64)
    starts = np.asarray(start_indices, dtype=np.int64)
    if time_s.ndim != 1 or len(time_s) < 2 or np.any(np.diff(time_s) <= 0):
        raise ReviewWorkflowError("expert feature-label time axis must be increasing")
    if feature_window_n < 1:
        raise ValueError("feature_window_n must be positive")
    if starts.ndim != 1 or np.any(starts < 0) or np.any(
        starts + feature_window_n > len(time_s)
    ):
        raise ReviewWorkflowError("feature windows extend outside the expert time axis")
    # Use the same validated sample-code construction as the centre-support API.
    sample_codes = np.full(len(time_s), -1, dtype=np.int8)
    class_code = {"no_snake": 0, "snake": 1, "ambiguous": 2}
    for start, end, label in intervals:
        if label not in class_code or not np.isfinite(start) or not np.isfinite(end) or start >= end:
            raise ReviewWorkflowError("invalid finalized expert coverage interval")
        selected = (time_s >= start) & (time_s < end)
        code = class_code[label]
        conflict = selected & (sample_codes >= 0) & (sample_codes != code)
        if conflict.any():
            raise ReviewWorkflowError(
                "conflicting finalized expert classes overlap on the resampled time axis"
            )
        sample_codes[selected] = code
    ends = starts + feature_window_n
    result = np.full(len(starts), -1, dtype=np.int8)
    for code in (0, 1, 2):
        prefix = np.concatenate(([0], np.cumsum(sample_codes == code, dtype=np.int64)))
        count = prefix[ends] - prefix[starts]
        result[count == feature_window_n] = code
    return result


def _load_finalization_manifest(
    manifest_path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    manifest_path = Path(manifest_path).resolve()
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema") != FINALIZATION_MANIFEST_SCHEMA:
        raise ReviewWorkflowError("expert finalization manifest has an incompatible schema")
    coverage_path = Path(manifest["outputs"]["coverage_csv"])
    if sha256_file(coverage_path) != manifest["outputs"]["coverage_sha256"]:
        raise ReviewWorkflowError("finalized expert coverage fingerprint changed")
    with coverage_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FINAL_COVERAGE_COLUMNS:
            raise ReviewWorkflowError("finalized coverage has an invalid header")
        rows = list(reader)
    for row_number, row in enumerate(rows, start=2):
        if row["schema"] != FINAL_COVERAGE_SCHEMA:
            raise ReviewWorkflowError(f"coverage row {row_number}: invalid schema")
        if row["finalization_id"] != manifest["finalization_id"]:
            raise ReviewWorkflowError(f"coverage row {row_number}: finalization id mismatch")
        if row["class"] not in LABELS:
            raise ReviewWorkflowError(f"coverage row {row_number}: invalid class")
        try:
            start, end = float(row["start_s"]), float(row["end_s"])
        except ValueError as exc:
            raise ReviewWorkflowError(f"coverage row {row_number}: invalid times") from exc
        if not np.isfinite(start) or not np.isfinite(end) or start >= end:
            raise ReviewWorkflowError(f"coverage row {row_number}: invalid interval")
    return manifest, rows


def _load_verified_finalization_outputs(
    manifest_path: str | Path,
) -> tuple[dict[str, Any], dict[str, tuple[Path, list[dict[str, str]]]]]:
    """Load a finalization only after verifying its complete output contract."""

    manifest_path = Path(manifest_path).resolve()
    try:
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewWorkflowError(
            f"cannot read expert finalization manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != FINALIZATION_MANIFEST_SCHEMA:
        raise ReviewWorkflowError("expert finalization manifest has an incompatible schema")
    finalization_id = manifest.get("finalization_id")
    if not isinstance(finalization_id, str) or not finalization_id.strip():
        raise ReviewWorkflowError("expert finalization manifest has no finalization id")

    # A schema-versioned manifest has a closed output set. Requiring the complete
    # set prevents an exporter from validating only the convenient event table
    # while silently ignoring a changed coverage, presence, or overlap file.
    contracts: dict[
        str, tuple[str, Sequence[str], str, str]
    ] = {
        "coverage_csv": (
            "coverage_sha256",
            FINAL_COVERAGE_COLUMNS,
            FINAL_COVERAGE_SCHEMA,
            "coverage_intervals",
        ),
        "events_csv": (
            "events_sha256",
            FINAL_EVENT_COLUMNS,
            FINAL_EVENT_SCHEMA,
            "snake_event_intervals",
        ),
        "shot_presence_csv": (
            "shot_presence_sha256",
            FINAL_PRESENCE_COLUMNS,
            FINAL_PRESENCE_SCHEMA,
            "shot_presence",
        ),
        "overlap_flags_csv": (
            "overlap_flags_sha256",
            OVERLAP_COLUMNS,
            OVERLAP_SCHEMA,
            "overlap_flags",
        ),
    }
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ReviewWorkflowError("expert finalization manifest has no output table")
    required_output_keys = {
        item
        for path_key, (hash_key, _columns, _schema, _count_key) in contracts.items()
        for item in (path_key, hash_key)
    }
    if set(outputs) != required_output_keys:
        raise ReviewWorkflowError(
            "expert finalization manifest output contract is incomplete or unexpected"
        )
    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise ReviewWorkflowError("expert finalization manifest has no output counts")

    verified: dict[str, tuple[Path, list[dict[str, str]]]] = {}
    resolved_paths: set[Path] = set()
    for path_key, (hash_key, columns, row_schema, count_key) in contracts.items():
        raw_path = outputs[path_key]
        expected_hash = outputs[hash_key]
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ReviewWorkflowError(f"finalized output {path_key} has an invalid path")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or any(character not in "0123456789abcdef" for character in expected_hash)
        ):
            raise ReviewWorkflowError(f"finalized output {path_key} has an invalid SHA-256")
        path = Path(raw_path)
        if not path.is_absolute():
            path = manifest_path.parent / path
        path = path.resolve()
        if path in resolved_paths:
            raise ReviewWorkflowError("finalized output paths must be distinct")
        resolved_paths.add(path)
        try:
            actual_hash = sha256_file(path)
        except OSError as exc:
            raise ReviewWorkflowError(f"cannot read finalized output {path}: {exc}") from exc
        if actual_hash != expected_hash:
            raise ReviewWorkflowError(f"finalized output {path_key} fingerprint changed")

        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if tuple(reader.fieldnames or ()) != tuple(columns):
                    raise ReviewWorkflowError(
                        f"finalized output {path_key} has an invalid header"
                    )
                rows = list(reader)
        except OSError as exc:
            raise ReviewWorkflowError(f"cannot read finalized output {path}: {exc}") from exc
        for row_number, row in enumerate(rows, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ReviewWorkflowError(
                    f"finalized output {path_key} row {row_number} has the wrong field count"
                )
            if row["schema"] != row_schema:
                raise ReviewWorkflowError(
                    f"finalized output {path_key} row {row_number} has an invalid schema"
                )
            if "finalization_id" in row and row["finalization_id"] != finalization_id:
                raise ReviewWorkflowError(
                    f"finalized output {path_key} row {row_number} has a finalization id mismatch"
                )
        expected_count = counts.get(count_key)
        if isinstance(expected_count, bool) or not isinstance(expected_count, int):
            raise ReviewWorkflowError(
                f"expert finalization manifest count {count_key} is invalid"
            )
        if expected_count != len(rows):
            raise ReviewWorkflowError(
                f"finalized output {path_key} does not match manifest count {count_key}"
            )
        verified[path_key] = (path, rows)

    event_rows = verified["events_csv"][1]
    for row_number, row in enumerate(event_rows, start=2):
        if row["class"] != EventClass.SNAKE.value:
            raise ReviewWorkflowError(
                "finalized event output must contain only bounded snake events; "
                f"row {row_number} is {row['class']!r}"
            )
    return manifest, verified


def export_canonical_candidate(
    *,
    finalization_manifest_path: str | Path,
    output_path: str | Path,
    overwrite: bool,
) -> dict[str, Any]:
    """Export finalized snake intervals as a separate canonical-schema candidate.

    This is intentionally a one-way export. It never modifies or replaces the
    canonical ``annotations/events.csv`` file; a human must review and merge the
    candidate in a separately validated change.
    """

    manifest_path = Path(finalization_manifest_path).resolve()
    output_path = Path(output_path).resolve()
    canonical_path = DEFAULT_ANNOTATIONS_PATH.resolve()
    if output_path == canonical_path:
        raise ReviewWorkflowError(
            "canonical-candidate export may not overwrite annotations/events.csv"
        )
    if output_path == manifest_path:
        raise ReviewWorkflowError("canonical-candidate output must be a separate file")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite canonical-candidate export: {output_path}"
        )

    manifest, verified = _load_verified_finalization_outputs(manifest_path)
    _validate_review_output_paths(
        {"canonical candidate": output_path},
        protected_inputs={
            "finalization manifest": manifest_path,
            "canonical annotations": canonical_path,
            **{
                f"finalized evidence {name}": path
                for name, (path, _rows) in verified.items()
            },
        },
    )

    finalization_id = str(manifest["finalization_id"])
    manifest_sha256 = sha256_file(manifest_path)
    annotations: list[EventAnnotation] = []
    for row_number, row in enumerate(verified["events_csv"][1], start=2):
        try:
            source_decisions = json.loads(row["source_decisions_json"])
        except json.JSONDecodeError as exc:
            raise ReviewWorkflowError(
                f"finalized event row {row_number} has invalid source decisions"
            ) from exc
        if not isinstance(source_decisions, list) or not source_decisions or not all(
            isinstance(decision, dict) for decision in source_decisions
        ):
            raise ReviewWorkflowError(
                f"finalized event row {row_number} has invalid source decisions"
            )

        reviewer_ids = sorted(
            {
                str(decision.get(field_name, "")).strip()
                for decision in source_decisions
                for field_name in ("reviewer_a_id", "reviewer_b_id")
                if str(decision.get(field_name, "")).strip()
            }
        )
        adjudicator_ids = sorted(
            {
                str(decision.get("adjudicator_id", "")).strip()
                for decision in source_decisions
                if str(decision.get("adjudicator_id", "")).strip()
            }
        )
        if not reviewer_ids:
            raise ReviewWorkflowError(
                f"finalized event row {row_number} has no reviewer provenance"
            )
        annotator = "reviewers=" + "+".join(reviewer_ids)
        if adjudicator_ids:
            annotator += ";adjudicators=" + "+".join(adjudicator_ids)

        source_task_ids = sorted(
            task_id for task_id in row["source_task_ids"].split(";") if task_id
        )
        decision_bases = sorted(
            basis for basis in row["decision_basis"].split(";") if basis
        )
        if not source_task_ids or not decision_bases:
            raise ReviewWorkflowError(
                f"finalized event row {row_number} has incomplete decision provenance"
            )
        source = (
            f"expert_finalization:{finalization_id};"
            f"tasks={'+'.join(source_task_ids)};basis={'+'.join(decision_bases)}"
        )
        provenance_notes = json.dumps(
            {
                "evidence_tier": "B_FIR_expert",
                "evidence_tier_definition": (
                    "Independent expert judgment of FIR morphology; not a "
                    "multi-diagnostic m/n=1/1 confirmation."
                ),
                "finalization_id": finalization_id,
                "finalization_manifest_sha256": manifest_sha256,
                "final_signal_quality": row["final_signal_quality"],
                "final_sawtooth_relation": row["final_sawtooth_relation"],
                "final_sawtooth_evidence_source": row[
                    "final_sawtooth_evidence_source"
                ],
                "final_sawtooth_time_s": row["final_sawtooth_time_s"],
                "finalized_notes": row["notes"],
                "source_decisions": source_decisions,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        confidence_raw = row["adjudicated_confidence"].strip()
        try:
            confidence = None if confidence_raw == "" else float(confidence_raw)
            annotation = EventAnnotation(
                schema_version=ANNOTATION_SCHEMA_VERSION,
                shot_id=row["shot_id"],
                start_s=float(row["start_s"]),
                end_s=float(row["end_s"]),
                event_class=EventClass.SNAKE,
                confidence=confidence,
                source=source,
                annotator=annotator,
                notes=provenance_notes,
            )
        except (TypeError, ValueError) as exc:
            raise ReviewWorkflowError(
                f"finalized event row {row_number} cannot be converted to the annotation schema"
            ) from exc
        annotations.append(annotation)

    annotations.sort(key=lambda event: (event.shot_id, event.start_s, event.end_s))
    try:
        validated = validate_annotations(annotations)
    except ValueError as exc:
        raise ReviewWorkflowError(
            f"canonical-candidate events are incompatible with the annotation schema: {exc}"
        ) from exc
    export_rows = [
        {
            "schema_version": event.schema_version,
            "shot_id": event.shot_id,
            "start_s": _format_time(event.start_s),
            "end_s": _format_time(event.end_s),
            "class": event.event_class.value,
            "confidence": "" if event.confidence is None else event.confidence,
            "source": event.source,
            "annotator": event.annotator,
            "notes": event.notes,
        }
        for event in validated
    ]
    _atomic_csv(export_rows, ANNOTATION_EVENT_COLUMNS, output_path)
    return {
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "event_count": len(export_rows),
        "finalization_id": finalization_id,
        "finalization_manifest": str(manifest_path),
        "finalization_manifest_sha256": manifest_sha256,
        "canonical_annotations_modified": False,
        "canonical_annotations_path": str(canonical_path),
    }


def build_expert_cnn_dataset(
    *,
    finalization_manifest_path: str | Path,
    data_dir: str | Path,
    output_path: str | Path,
    sample_rate_hz: float = 20_000.0,
    window_ms: float = 6.0,
    stride_ms: float = 0.25,
    min_positive_shots: int = 3,
    min_negative_shots: int = 3,
    overwrite: bool = False,
) -> tuple[ExpertDatasetBundle, dict[str, Any]]:
    """Build a CNN corpus only from finalized, fully covered expert support."""

    if min_positive_shots < 1 or min_negative_shots < 1:
        raise ValueError("minimum positive/negative shot counts must be at least one")
    finalization_manifest = Path(finalization_manifest_path).resolve()
    manifest, coverage_rows = _load_finalization_manifest(
        finalization_manifest
    )
    output_path = Path(output_path).resolve()
    dataset_manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    protected_inputs: dict[str, Path] = {
        "finalization manifest": finalization_manifest,
        "canonical annotations": DEFAULT_ANNOTATIONS_PATH,
        **{
            f"FIR input {path.name}": path
            for path in sorted(Path(data_dir).resolve().glob("*.hdf5"))
        },
    }
    for key in (
        "coverage_csv",
        "events_csv",
        "shot_presence_csv",
        "overlap_flags_csv",
    ):
        raw_path = manifest.get("outputs", {}).get(key)
        if isinstance(raw_path, str) and raw_path.strip():
            finalized_path = Path(raw_path)
            if not finalized_path.is_absolute():
                finalized_path = finalization_manifest.parent / finalized_path
            protected_inputs[f"finalized evidence {key}"] = finalized_path
    selection_path_raw = manifest.get("input_paths", {}).get("selection_manifest")
    if selection_path_raw:
        selection_input = Path(selection_path_raw)
        if not selection_input.is_absolute():
            selection_input = finalization_manifest.parent / selection_input
        protected_inputs["selection manifest"] = selection_input
    _validate_review_output_paths(
        {
            "expert CNN dataset": output_path,
            "expert CNN dataset manifest": dataset_manifest_path,
        },
        protected_inputs=protected_inputs,
    )
    if (output_path.exists() or dataset_manifest_path.exists()) and not overwrite:
        raise FileExistsError("refusing to overwrite an existing expert CNN dataset")

    expected_shot_hashes: dict[str, str] = {}
    if selection_path_raw:
        selection_path = protected_inputs["selection manifest"].resolve()
        expected_selection_hash = manifest["input_sha256"].get(
            "selection_manifest_sha256"
        )
        if sha256_file(selection_path) != expected_selection_hash:
            raise ReviewWorkflowError("selection provenance fingerprint changed")
        with selection_path.open(encoding="utf-8") as handle:
            selection = json.load(handle)
        expected_shot_hashes = dict(
            selection.get("provenance", {}).get("shot_content_sha256", {})
        )

    rows_by_shot: dict[str, list[tuple[float, float, str]]] = {}
    for row in coverage_rows:
        rows_by_shot.setdefault(row["shot_id"], []).append(
            (float(row["start_s"]), float(row["end_s"]), row["class"])
        )
    features_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    shots_all: list[np.ndarray] = []
    times_all: list[np.ndarray] = []
    preprocessing: dict[str, Any] = {}
    excluded_unknown_or_ambiguous = 0
    for shot_id in sorted(rows_by_shot):
        raw_time, raw_data = load_fir_hdf5(Path(data_dir) / f"{shot_id}.hdf5")
        if shot_id in expected_shot_hashes:
            actual_hash = _sha256_arrays(raw_time, raw_data)
            if actual_hash != expected_shot_hashes[shot_id]:
                raise ReviewWorkflowError(
                    f"raw FIR numerical fingerprint changed for {shot_id}"
                )
        time_s, data, effective_rate = resample_fir(
            raw_time, raw_data, sample_rate_hz
        )
        density, _, prep = preprocess_fir_shot(time_s, data)
        features, windows = build_inference_windows(
            density, time_s, window_ms=window_ms, stride_ms=stride_ms
        )
        codes = expert_feature_window_labels(
            time_s,
            windows.start_indices,
            features.shape[2],
            rows_by_shot[shot_id],
        )
        keep = (codes == 0) | (codes == 1)
        excluded_unknown_or_ambiguous += int((~keep).sum())
        if keep.any():
            features_all.append(features[keep])
            labels_all.append(codes[keep].astype(np.float32))
            shots_all.append(np.full(int(keep.sum()), shot_id, dtype=object))
            times_all.append(windows.centre_times[keep])
        preprocessing[shot_id] = {
            "effective_sample_rate_hz": float(effective_rate),
            "baseline": prep.baseline.tolist(),
            "density_scale": prep.density_scale,
            "accepted_windows": int(keep.sum()),
            "positive_windows": int((codes == 1).sum()),
            "negative_windows": int((codes == 0).sum()),
            "ambiguous_or_unknown_windows_excluded": int((~keep).sum()),
        }
    if not features_all:
        raise ReviewWorkflowError("finalized coverage yields no binary CNN windows")
    bundle = ExpertDatasetBundle(
        features=np.concatenate(features_all),
        labels=np.concatenate(labels_all),
        shot_ids=np.concatenate(shots_all),
        centre_times_s=np.concatenate(times_all),
    )
    positive_shots = sorted(
        set(bundle.shot_ids[bundle.labels == 1].astype(str).tolist())
    )
    negative_shots = sorted(
        set(bundle.shot_ids[bundle.labels == 0].astype(str).tolist())
    )
    if len(positive_shots) < min_positive_shots or len(negative_shots) < min_negative_shots:
        raise ReviewWorkflowError(
            "expert corpus is too small for training: "
            f"positive_shots={len(positive_shots)} (need {min_positive_shots}), "
            f"negative_shots={len(negative_shots)} (need {min_negative_shots})"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        features=bundle.features,
        labels=bundle.labels,
        shot_ids=bundle.shot_ids.astype(str),
        centre_times_s=bundle.centre_times_s,
    )
    os.replace(temporary, output_path)
    dataset_manifest = {
        "schema": EXPERT_DATASET_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "finalization_manifest": str(Path(finalization_manifest_path).resolve()),
        "finalization_manifest_sha256": sha256_file(finalization_manifest_path),
        "dataset_path": str(output_path),
        "dataset_sha256": sha256_file(output_path),
        "shape": list(bundle.features.shape),
        "windows": len(bundle.labels),
        "positive_windows": int((bundle.labels == 1).sum()),
        "negative_windows": int((bundle.labels == 0).sum()),
        "positive_shots": positive_shots,
        "negative_shots": negative_shots,
        "unknown_or_ambiguous_windows_excluded": excluded_unknown_or_ambiguous,
        "window_config": {
            "sample_rate_hz": sample_rate_hz,
            "window_ms": window_ms,
            "stride_ms": stride_ms,
            "required_coverage_ms": window_ms,
            "entire_feature_window_expert_coverage_required": True,
        },
        "preprocessing": preprocessing,
        "semantics": {
            "unknown_converted_to_negative": False,
            "ambiguous_used_for_binary_training": False,
            "shot_presence_without_event_bounds_used_as_positive_windows": False,
        },
    }
    _atomic_json(dataset_manifest, dataset_manifest_path)
    return bundle, dataset_manifest


def render_blinded_review_figures(
    queue_path: str | Path,
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    selection_manifest_path: str | Path | None = None,
    figure_manifest_path: str | Path | None = None,
    task_ids: Sequence[str] | None = None,
    sample_rate_hz: float = 20_000.0,
    dpi: int = 150,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Render raw-signal figures with no CNN or weak-teacher evidence.

    The figures are safe for the algorithm-evidence-blind review: they contain only the task
    identity, baseline-subtracted FIR density, and all eleven nominal chord
    traces.  They intentionally omit probabilities, selection reasons, teacher
    intervals, split membership, and existing annotations.
    """

    if sample_rate_hz <= 5_000:
        raise ValueError("review rendering sample_rate_hz must exceed 5 kHz")
    if dpi < 72:
        raise ValueError("dpi must be at least 72")
    queue_path = Path(queue_path).resolve()
    all_tasks = load_review_queue(queue_path)
    selection_path = (
        queue_path.parent
        / "review_queue_SELECTION_MANIFEST_DO_NOT_SHOW_REVIEWERS.json"
        if selection_manifest_path is None
        else Path(selection_manifest_path).resolve()
    )
    if not selection_path.is_file():
        raise ReviewWorkflowError(
            "rendering requires the private selection manifest for FIR integrity checks"
        )
    with selection_path.open(encoding="utf-8") as handle:
        selection = json.load(handle)
    if selection.get("schema") != MANIFEST_SCHEMA:
        raise ReviewWorkflowError("selection manifest has an incompatible schema")
    queue_hash = sha256_file(queue_path)
    if selection.get("queue_sha256") != queue_hash:
        raise ReviewWorkflowError("selection manifest does not match the review queue")
    if selection.get("queue_id") != all_tasks[0].queue_id:
        raise ReviewWorkflowError("selection manifest queue identity is inconsistent")
    expected_shot_hashes = selection.get("provenance", {}).get(
        "shot_content_sha256"
    )
    if not isinstance(expected_shot_hashes, Mapping) or not expected_shot_hashes:
        raise ReviewWorkflowError("selection manifest lacks frozen FIR fingerprints")
    frozen_sample_rate = float(
        selection.get("selection_config", {}).get("sample_rate_hz", math.nan)
    )
    if not math.isfinite(frozen_sample_rate) or not math.isclose(
        sample_rate_hz, frozen_sample_rate, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ReviewWorkflowError(
            "review rendering sample rate must match the frozen selection manifest"
        )

    tasks = all_tasks
    requested = None if task_ids is None else set(task_ids)
    if requested is not None:
        known = {task.task_id for task in tasks}
        unknown = sorted(requested - known)
        if unknown:
            raise ReviewWorkflowError(f"unknown review task ids: {unknown}")
        tasks = tuple(task for task in tasks if task.task_id in requested)
    if not tasks:
        raise ReviewWorkflowError("no review tasks selected for rendering")

    output_dir = Path(output_dir).resolve()
    render_manifest = (
        output_dir / "render_manifest.json"
        if figure_manifest_path is None
        else Path(figure_manifest_path).resolve()
    )
    destinations = {
        task.task_id: output_dir
        / f"{task.display_order:03d}_{task.task_id}_{task.scope}.png"
        for task in tasks
    }
    _validate_review_output_paths(
        {
            "review-figure manifest": render_manifest,
            **{
                f"review figure {task_id}": path
                for task_id, path in destinations.items()
            },
        },
        protected_inputs={
            "review queue": queue_path,
            "private selection manifest": selection_path,
            **{
                f"FIR input {shot_id}": Path(data_dir) / f"{shot_id}.hdf5"
                for shot_id in {task.shot_id for task in tasks}
            },
        },
    )
    existing = [path for path in (*destinations.values(), render_manifest) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "refusing to overwrite existing blinded figures; use --force only for the "
            f"same frozen queue: {[str(path) for path in existing[:5]]}"
        )

    # Lazy import keeps queue validation usable on systems without a plotting
    # backend.  Agg makes this deterministic and headless on the lab workstation.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    radii = np.asarray(DEFAULT_CHORD_RADII_M, dtype=np.float64)
    completed: list[Path] = []
    by_shot: dict[str, list[QueueTask]] = {}
    for task in tasks:
        by_shot.setdefault(task.shot_id, []).append(task)

    for shot_id, shot_tasks in by_shot.items():
        raw_time, raw_data = load_fir_hdf5(Path(data_dir) / f"{shot_id}.hdf5")
        actual_shot_hash = _sha256_arrays(raw_time, raw_data)
        if actual_shot_hash != expected_shot_hashes.get(shot_id):
            raise ReviewWorkflowError(
                f"raw FIR numerical fingerprint changed for {shot_id}"
            )
        time_s, data, _ = resample_fir(raw_time, raw_data, sample_rate_hz)
        baseline_mask = time_s < 0.0
        if baseline_mask.sum() < 8:
            baseline_mask = np.arange(len(time_s)) < max(8, int(0.05 * len(time_s)))
        baseline = np.median(data[baseline_mask], axis=0)
        corrected = data - baseline[None, :]

        for task in shot_tasks:
            selected = (time_s >= task.clip_start_s) & (time_s <= task.clip_end_s)
            if selected.sum() < 8:
                raise ReviewWorkflowError(
                    f"task {task.task_id} clip contains too few resampled points"
                )
            clip_time_ms = 1e3 * time_s[selected]
            clip = corrected[selected]
            low, high = np.percentile(clip, [1.0, 99.0])
            if not np.isfinite(low) or not np.isfinite(high):
                raise ReviewWorkflowError(f"task {task.task_id} contains non-finite FIR data")
            if high <= low:
                high = low + max(1e-6, abs(float(low)) * 0.01)
            scale = float(np.percentile(np.abs(clip), 95.0))
            if scale <= np.finfo(float).eps:
                scale = 1.0

            fig, axes = plt.subplots(
                2,
                1,
                figsize=(14, 8),
                sharex=True,
                gridspec_kw={"height_ratios": [1.45, 1.0]},
                constrained_layout=True,
            )
            try:
                image = axes[0].imshow(
                    clip.T,
                    aspect="auto",
                    origin="lower",
                    extent=[
                        float(clip_time_ms[0]),
                        float(clip_time_ms[-1]),
                        float(radii[0]),
                        float(radii[-1]),
                    ],
                    cmap="viridis",
                    vmin=float(low),
                    vmax=float(high),
                    interpolation="nearest",
                )
                fig.colorbar(
                    image,
                    ax=axes[0],
                    pad=0.01,
                    label="baseline-subtracted FIR density [input units]",
                )
                axes[0].set_ylabel("nominal major radius R [m] (assumed spacing)")
                axes[0].set_yticks(radii[::2])
                axes[0].set_title(
                    "Eleven-chord FIR density (raw diagnostic, resampled for display)",
                    loc="left",
                )

                offsets = np.arange(11, dtype=np.float64) * 2.5
                for chord in range(11):
                    axes[1].plot(
                        clip_time_ms,
                        clip[:, chord] / scale + offsets[chord],
                        linewidth=0.7,
                    )
                axes[1].set_yticks(offsets)
                axes[1].set_yticklabels(
                    [f"nominal R={radius:.3f}" for radius in radii]
                )
                axes[1].set_ylabel("FIR chord (shared scale + offset)")
                axes[1].set_xlabel("time [ms]")
                axes[1].grid(axis="x", alpha=0.2)
                axes[1].set_title(
                    "Chord traces; one shared amplitude scale preserves relative calibration",
                    loc="left",
                )
                fig.suptitle(
                    f"Blinded task {task.display_order:03d} | {task.task_id} | "
                    f"{task.shot_id} | {task.scope}",
                    fontsize=13,
                    fontweight="bold",
                )
                destination = destinations[task.task_id]
                temporary = destination.with_name(destination.name + ".tmp")
                fig.savefig(
                    temporary,
                    format="png",
                    dpi=dpi,
                    bbox_inches="tight",
                    metadata={
                        "Title": f"Blinded MST density-snake review {task.task_id}",
                        "Description": (
                            "Raw FIR evidence only; no CNN, weak-teacher, split, or selection "
                            "information is displayed."
                        ),
                    },
                )
                os.replace(temporary, destination)
                completed.append(destination)
            finally:
                plt.close(fig)
    completed = sorted(completed)
    rendered_ids = {task.task_id for task in tasks}
    render_payload = {
        "schema": RENDER_MANIFEST_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "queue": str(queue_path),
        "queue_sha256": queue_hash,
        "queue_id": all_tasks[0].queue_id,
        "selection_manifest": str(selection_path),
        "selection_manifest_sha256": sha256_file(selection_path),
        "render_config": {
            "sample_rate_hz": float(sample_rate_hz),
            "dpi": int(dpi),
            "raw_fir_only": True,
        },
        "complete_queue_rendered": rendered_ids == {task.task_id for task in all_tasks},
        "task_count": len(completed),
        "figures": [
            {
                "task_id": task.task_id,
                "path": str(destinations[task.task_id]),
                "sha256": sha256_file(destinations[task.task_id]),
            }
            for task in tasks
        ],
    }
    _atomic_json(render_payload, render_manifest)
    return tuple(completed)


def generate_real_review_queue(
    *,
    data_dir: str | Path,
    weak_cache: str | Path,
    checkpoint: str | Path,
    training_report: str | Path | None = None,
    output_dir: str | Path,
    config: SelectionConfig = SelectionConfig(),
    device: str = "auto",
    batch_size: int = 256,
    verbose: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run all 53 shots and write a real blinded review package."""

    output_dir = Path(output_dir).resolve()
    queue_path = output_dir / "review_queue_BLINDED.csv"
    manifest_path = output_dir / "review_queue_SELECTION_MANIFEST_DO_NOT_SHOW_REVIEWERS.json"
    reviewer_a_path = output_dir / "reviewer_A_BLINDED.csv"
    reviewer_b_path = output_dir / "reviewer_B_BLINDED.csv"
    data_root = Path(data_dir).resolve()
    protected_inputs: dict[str, Path] = {
        "weak-teacher cache": Path(weak_cache),
        "frozen checkpoint": Path(checkpoint),
        "canonical annotations": DEFAULT_ANNOTATIONS_PATH,
        **{
            f"FIR input {path.name}": path
            for path in sorted(data_root.glob("*.hdf5"))
        },
    }
    if training_report is not None:
        protected_inputs["frozen training report"] = Path(training_report)
    _validate_review_output_paths(
        {
            "review queue": queue_path,
            "selection manifest": manifest_path,
            "reviewer A template": reviewer_a_path,
            "reviewer B template": reviewer_b_path,
        },
        protected_inputs=protected_inputs,
    )
    existing = [
        path
        for path in (queue_path, manifest_path, reviewer_a_path, reviewer_b_path)
        if path.exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            "refusing to overwrite an existing review package (which may contain expert "
            f"work): {[str(path) for path in existing]}; use --force only after preserving it"
        )

    weak_cache = Path(weak_cache).resolve()
    checkpoint = Path(checkpoint).resolve()
    if training_report is None:
        raise ReviewWorkflowError(
            "review-queue generation requires a bound training report"
        )
    report_path = Path(training_report).resolve()
    weak_payload = load_weak_teacher_cache(weak_cache)
    model, threshold, metadata, resolved_device = load_v3_model(
        checkpoint, report_path, device=device
    )
    expert_annotations = load_annotations(DEFAULT_ANNOTATIONS_PATH)
    workflow_path = Path(__file__).resolve()
    report_payload: dict[str, Any]
    with report_path.open(encoding="utf-8") as handle:
        report_payload = json.load(handle)
    if report_payload.get("schema") != TRAINING_REPORT_SCHEMA:
        raise ReviewWorkflowError("training report has an incompatible schema")
    config = _bind_frozen_inference_selection_config(
        config, report_payload, metadata
    )
    if not math.isclose(
        float(report_payload.get("decision_threshold", math.nan)),
        threshold,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ReviewWorkflowError(
            "training report threshold does not match the checkpoint threshold"
        )
    recorded_cache_hash = metadata.get("preprocessing_config", {}).get(
        "weak_teacher_cache_sha256"
    )
    if recorded_cache_hash != sha256_file(weak_cache):
        raise ReviewWorkflowError(
            "checkpoint-bound weak-cache fingerprint does not match the selected cache"
        )
    if report_payload.get("weak_teacher", {}).get("cache_sha256") != recorded_cache_hash:
        raise ReviewWorkflowError(
            "training report weak-cache summary disagrees with checkpoint provenance"
        )
    reference_provenance = metadata.get("reference_provenance")
    if not isinstance(reference_provenance, Mapping):
        raise ReviewWorkflowError("checkpoint lacks frozen annotation provenance")
    expected_annotations_hash = reference_provenance.get(
        "canonical_annotations_sha256"
    )
    actual_annotations_hash = sha256_file(DEFAULT_ANNOTATIONS_PATH)
    if expected_annotations_hash != actual_annotations_hash:
        raise ReviewWorkflowError(
            "canonical expert annotations changed since checkpoint freezing"
        )
    identity = {
        "queue_schema": QUEUE_SCHEMA,
        "workflow_sha256": sha256_file(workflow_path),
        "expert_annotations_sha256": sha256_file(DEFAULT_ANNOTATIONS_PATH),
        "weak_cache_sha256": sha256_file(weak_cache),
        "checkpoint_sha256": sha256_file(checkpoint),
        "training_report_sha256": sha256_file(report_path),
        "selection_config": asdict(config),
        "selection_runtime": {
            "resolved_device": str(resolved_device),
            "batch_size": int(batch_size),
        },
    }
    queue_id = "rq_" + hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    shots = infer_all_shots(
        data_dir=data_dir,
        weak_payload=weak_payload,
        model=model,
        threshold=threshold,
        checkpoint_metadata=metadata,
        config=config,
        batch_size=batch_size,
        verbose=verbose,
    )
    build = build_review_queue(
        shots,
        threshold=threshold,
        config=config,
        queue_id=queue_id,
        expert_annotations=expert_annotations,
    )
    provenance = {
        "workflow_source": str(workflow_path),
        "workflow_source_sha256": identity["workflow_sha256"],
        "canonical_expert_annotations": str(DEFAULT_ANNOTATIONS_PATH.resolve()),
        "canonical_expert_annotations_sha256": identity[
            "expert_annotations_sha256"
        ],
        "canonical_expert_annotation_rows": [
            {
                "shot_id": annotation.shot_id,
                "start_s": annotation.start_s,
                "end_s": annotation.end_s,
                "class": annotation.event_class.value,
                "source": annotation.source,
                "annotator": annotation.annotator,
            }
            for annotation in expert_annotations
        ],
        "weak_teacher_cache": str(weak_cache),
        "weak_teacher_cache_sha256": identity["weak_cache_sha256"],
        "weak_teacher_schema": weak_payload["schema"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "checkpoint_model_class": metadata["model_class"],
        "checkpoint_decision_threshold": threshold,
        "checkpoint_split_shot_names": metadata.get("split_shot_names"),
        "training_report": str(report_path),
        "training_report_sha256": identity["training_report_sha256"],
        "training_report_scientific_status": (
            report_payload.get("scientific_status")
        ),
        "training_report_limitations": (
            report_payload.get("limitations")
        ),
        "resolved_device": str(resolved_device),
        "selection_runtime": dict(identity["selection_runtime"]),
        "shot_content_sha256": {
            record["shot_id"]: record["content_sha256"] for record in weak_payload["shots"]
        },
    }
    queue_path, manifest_path, queue_hash = write_queue_and_manifest(
        build,
        queue_path=queue_path,
        manifest_path=manifest_path,
        provenance=provenance,
        config=config,
    )
    reviewer_a = write_review_template(
        queue_path, reviewer_a_path, overwrite=overwrite
    )
    reviewer_b = write_review_template(
        queue_path, reviewer_b_path, overwrite=overwrite
    )
    return {
        "queue_id": queue_id,
        "queue_path": str(queue_path),
        "queue_sha256": queue_hash,
        "selection_manifest_path": str(manifest_path),
        "reviewer_a_template": str(reviewer_a),
        "reviewer_b_template": str(reviewer_b),
        "shots": len(shots),
        "tasks": len(build.tasks),
        "full_shot_presence_tasks": sum(task.scope == "full_shot_presence" for task in build.tasks),
        "candidate_event_tasks": sum(task.scope == "candidate_event" for task in build.tasks),
    }


def _defaults() -> tuple[Path, Path, Path, Path, Path]:
    root = Path(__file__).resolve().parent
    return (
        root.parent / "fir_snakes",
        root / "results" / "v3" / "weak_teacher_events.json",
        root / "checkpoints" / "v3_best_model.pt",
        root / "results" / "v3" / "training_report.json",
        root / "results" / "v3" / "expert_review",
    )


def _parser() -> argparse.ArgumentParser:
    data, cache, checkpoint, report, output = _defaults()
    defaults = SelectionConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Build the blinded 53-shot review package")
    build.add_argument("--data-dir", type=Path, default=data)
    build.add_argument("--weak-cache", type=Path, default=cache)
    build.add_argument("--checkpoint", type=Path, default=checkpoint)
    build.add_argument("--training-report", type=Path, default=report)
    build.add_argument("--output-dir", type=Path, default=output)
    build.add_argument("--seed", type=int, default=defaults.seed)
    build.add_argument("--max-active-candidates", type=int, default=defaults.max_active_candidates)
    build.add_argument("--device", default="auto")
    build.add_argument("--batch-size", type=int, default=256)
    build.add_argument("--quiet", action="store_true")
    build.add_argument(
        "--force",
        action="store_true",
        help="replace an existing package, including reviewer CSVs",
    )

    template = subparsers.add_parser("template", help="Create another blank reviewer file")
    template.add_argument("queue", type=Path)
    template.add_argument("output", type=Path)
    template.add_argument(
        "--force", action="store_true", help="replace an existing reviewer CSV"
    )

    render = subparsers.add_parser(
        "render", help="Render blinded raw-FIR figures for queue tasks"
    )
    render.add_argument("queue", type=Path)
    render.add_argument("--data-dir", type=Path, default=data)
    render.add_argument("--output-dir", type=Path, default=None)
    render.add_argument("--selection-manifest", type=Path, default=None)
    render.add_argument("--figure-manifest", type=Path, default=None)
    render.add_argument(
        "--task-id",
        action="append",
        default=None,
        help="render one task (repeatable); omit to render the complete queue",
    )
    render.add_argument("--sample-rate-hz", type=float, default=20_000.0)
    render.add_argument("--dpi", type=int, default=150)
    render.add_argument("--force", action="store_true")

    validate = subparsers.add_parser("validate", help="Validate an independent review CSV")
    validate.add_argument("queue", type=Path)
    validate.add_argument("review", type=Path)
    validate.add_argument("--require-complete", action="store_true")

    agreement = subparsers.add_parser("agreement", help="Compare two completed independent reviews")
    agreement.add_argument("queue", type=Path)
    agreement.add_argument("reviewer_a", type=Path)
    agreement.add_argument("reviewer_b", type=Path)
    agreement.add_argument("--output", type=Path)
    agreement.add_argument("--adjudication-output", type=Path)
    agreement.add_argument("--boundary-iou-threshold", type=float, default=0.50)
    agreement.add_argument(
        "--force",
        action="store_true",
        help="replace an existing adjudication CSV/provenance",
    )

    validate_adjudication = subparsers.add_parser(
        "validate-adjudication", help="Validate completed third-party adjudication"
    )
    validate_adjudication.add_argument("queue", type=Path)
    validate_adjudication.add_argument("reviewer_a", type=Path)
    validate_adjudication.add_argument("reviewer_b", type=Path)
    validate_adjudication.add_argument("adjudication", type=Path)
    validate_adjudication.add_argument("--require-complete", action="store_true")

    finalize = subparsers.add_parser(
        "finalize", help="Finalize expert evidence after independent adjudication"
    )
    finalize.add_argument("queue", type=Path)
    finalize.add_argument("reviewer_a", type=Path)
    finalize.add_argument("reviewer_b", type=Path)
    finalize.add_argument("adjudication", type=Path)
    finalize.add_argument("--selection-manifest", type=Path, default=None)
    finalize.add_argument("--figure-manifest", type=Path, default=None)
    finalize.add_argument("--output-dir", type=Path, default=None)
    finalize.add_argument("--force", action="store_true")

    expert_dataset = subparsers.add_parser(
        "build-expert-dataset",
        help="Build CNN windows only from finalized expert-covered intervals",
    )
    expert_dataset.add_argument("finalization_manifest", type=Path)
    expert_dataset.add_argument("--data-dir", type=Path, default=data)
    expert_dataset.add_argument("--output", type=Path, default=None)
    expert_dataset.add_argument("--min-positive-shots", type=int, default=3)
    expert_dataset.add_argument("--min-negative-shots", type=int, default=3)
    expert_dataset.add_argument("--force", action="store_true")

    canonical_candidate = subparsers.add_parser(
        "export-canonical-candidate",
        help="Export hash-verified finalized snake events in annotation CSV format",
    )
    canonical_candidate.add_argument("finalization_manifest", type=Path)
    canonical_candidate.add_argument(
        "output",
        type=Path,
        help="explicit candidate path (annotations/events.csv is always refused)",
    )
    canonical_candidate.add_argument(
        "--force", action="store_true", help="replace only the candidate output file"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "build":
        config = SelectionConfig(
            seed=args.seed, max_active_candidates=args.max_active_candidates
        )
        summary = generate_real_review_queue(
            data_dir=args.data_dir,
            weak_cache=args.weak_cache,
            checkpoint=args.checkpoint,
            training_report=args.training_report,
            output_dir=args.output_dir,
            config=config,
            device=args.device,
            batch_size=args.batch_size,
            verbose=not args.quiet,
            overwrite=args.force,
        )
        print(json.dumps(summary, indent=2))
        print("Keep the selection manifest hidden from both reviewers until reviews are frozen.")
        return 0
    if args.command == "template":
        print(
            write_review_template(
                args.queue, args.output, overwrite=args.force
            )
        )
        return 0
    if args.command == "render":
        output_dir = (
            args.queue.resolve().parent / "reviewer_figures"
            if args.output_dir is None
            else args.output_dir
        )
        outputs = render_blinded_review_figures(
            args.queue,
            data_dir=args.data_dir,
            output_dir=output_dir,
            selection_manifest_path=args.selection_manifest,
            figure_manifest_path=args.figure_manifest,
            task_ids=args.task_id,
            sample_rate_hz=args.sample_rate_hz,
            dpi=args.dpi,
            overwrite=args.force,
        )
        print(json.dumps({"rendered": len(outputs), "output_dir": str(Path(output_dir).resolve())}, indent=2))
        return 0
    if args.command == "validate":
        records = validate_review_csv(
            args.review, args.queue, require_complete=args.require_complete
        )
        completed = sum(record.review_status == "complete" for record in records)
        print(json.dumps({"valid": True, "tasks": len(records), "completed": completed}, indent=2))
        return 0
    if args.command == "agreement":
        agreement_outputs: dict[str, Path] = {}
        if args.output is not None:
            agreement_outputs["agreement diagnostics"] = args.output
        if args.adjudication_output is not None:
            agreement_outputs["adjudication template"] = args.adjudication_output
            agreement_outputs["adjudication provenance"] = (
                args.adjudication_output.with_suffix(
                    args.adjudication_output.suffix + ".manifest.json"
                )
            )
        if agreement_outputs:
            _validate_review_output_paths(
                agreement_outputs,
                protected_inputs={
                    "review queue": args.queue,
                    "reviewer A evidence": args.reviewer_a,
                    "reviewer B evidence": args.reviewer_b,
                },
            )
        left = validate_review_csv(args.reviewer_a, args.queue, require_complete=True)
        right = validate_review_csv(args.reviewer_b, args.queue, require_complete=True)
        diagnostics = reviewer_agreement(
            left, right, boundary_iou_threshold=args.boundary_iou_threshold
        )
        if args.output:
            _atomic_json(diagnostics, args.output.resolve())
        if args.adjudication_output:
            write_adjudication_template(
                left,
                right,
                diagnostics,
                args.adjudication_output,
                reviewer_a_sha256=sha256_file(args.reviewer_a),
                reviewer_b_sha256=sha256_file(args.reviewer_b),
                overwrite=args.force,
            )
        print(json.dumps(diagnostics, indent=2))
        return 0
    if args.command == "validate-adjudication":
        records = validate_adjudication_csv(
            args.adjudication,
            args.queue,
            args.reviewer_a,
            args.reviewer_b,
            require_complete=args.require_complete,
        )
        print(
            json.dumps(
                {
                    "valid": True,
                    "tasks": len(records),
                    "completed": sum(
                        record.adjudication_status == "complete" for record in records
                    ),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "finalize":
        output_dir = (
            args.queue.resolve().parent / "finalized"
            if args.output_dir is None
            else args.output_dir
        )
        selection_manifest = args.selection_manifest
        if selection_manifest is None:
            candidate = (
                args.queue.resolve().parent
                / "review_queue_SELECTION_MANIFEST_DO_NOT_SHOW_REVIEWERS.json"
            )
            selection_manifest = candidate if candidate.exists() else None
        figure_manifest = args.figure_manifest
        if figure_manifest is None:
            candidate = args.queue.resolve().parent / "reviewer_figures" / "render_manifest.json"
            figure_manifest = candidate if candidate.exists() else None
        result = finalize_expert_reviews(
            queue_path=args.queue,
            reviewer_a_path=args.reviewer_a,
            reviewer_b_path=args.reviewer_b,
            adjudication_path=args.adjudication,
            output_dir=output_dir,
            selection_manifest_path=selection_manifest,
            figure_manifest_path=figure_manifest,
            overwrite=args.force,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "build-expert-dataset":
        output = (
            args.finalization_manifest.resolve().parent / "expert_cnn_windows.npz"
            if args.output is None
            else args.output
        )
        bundle, dataset_manifest = build_expert_cnn_dataset(
            finalization_manifest_path=args.finalization_manifest,
            data_dir=args.data_dir,
            output_path=output,
            min_positive_shots=args.min_positive_shots,
            min_negative_shots=args.min_negative_shots,
            overwrite=args.force,
        )
        print(
            json.dumps(
                {
                    "dataset": str(Path(output).resolve()),
                    "shape": list(bundle.features.shape),
                    "positive_shots": dataset_manifest["positive_shots"],
                    "negative_shots": dataset_manifest["negative_shots"],
                },
                indent=2,
            )
        )
        return 0
    if args.command == "export-canonical-candidate":
        result = export_canonical_candidate(
            finalization_manifest_path=args.finalization_manifest,
            output_path=args.output,
            overwrite=args.force,
        )
        print(json.dumps(result, indent=2))
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


__all__: Sequence[str] = (
    "QUEUE_SCHEMA",
    "MANIFEST_SCHEMA",
    "RENDER_MANIFEST_SCHEMA",
    "REVIEW_SCHEMA",
    "AGREEMENT_SCHEMA",
    "ADJUDICATION_SCHEMA",
    "FINALIZATION_MANIFEST_SCHEMA",
    "FINAL_COVERAGE_SCHEMA",
    "FINAL_EVENT_SCHEMA",
    "FINAL_PRESENCE_SCHEMA",
    "OVERLAP_SCHEMA",
    "EXPERT_DATASET_SCHEMA",
    "QUEUE_COLUMNS",
    "REVIEW_COLUMNS",
    "ADJUDICATION_COLUMNS",
    "FINAL_COVERAGE_COLUMNS",
    "FINAL_EVENT_COLUMNS",
    "FINAL_PRESENCE_COLUMNS",
    "SCOPES",
    "REVIEW_STATUSES",
    "LABELS",
    "SIGNAL_QUALITIES",
    "SAWTOOTH_RELATIONS",
    "ReviewWorkflowError",
    "SelectionConfig",
    "QueueTask",
    "ReviewRecord",
    "AdjudicationRecord",
    "ExpertDatasetBundle",
    "ShotInference",
    "QueueBuildResult",
    "sha256_file",
    "load_v3_model",
    "infer_all_shots",
    "collect_active_candidates",
    "select_diverse_candidates",
    "build_review_queue",
    "write_queue_and_manifest",
    "load_review_queue",
    "write_review_template",
    "validate_review_csv",
    "reviewer_agreement",
    "write_adjudication_template",
    "validate_adjudication_csv",
    "finalize_expert_reviews",
    "export_canonical_candidate",
    "expert_window_labels",
    "build_expert_cnn_dataset",
    "render_blinded_review_figures",
    "generate_real_review_queue",
    "main",
)


if __name__ == "__main__":
    raise SystemExit(main())
