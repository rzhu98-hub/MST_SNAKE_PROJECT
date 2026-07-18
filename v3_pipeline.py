"""Reproducible data orchestration for the paper-aligned v3 pipeline.

The expensive weak-teacher pass is cached as readable JSON with detector settings
and SHA-256 fingerprints.  CNN windows are then rebuilt from the calibrated HDF5
signals and contiguous event intervals; no positional pickle cache is trusted.

This module deliberately calls the contour detector a *weak teacher*.  Its events
are suitable for model development and prioritising expert review, not for final
scientific performance claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from annotations import DEFAULT_ANNOTATIONS_PATH, EventClass, load_annotations
from artifact_binding_v3 import (
    atomic_torch_save,
    build_report_artifact_binding,
    validate_artifact_output_paths,
)
from cnn_v3 import (
    build_cnn_windows,
    build_inference_windows,
    count_trainable_parameters,
    preprocess_fir_shot,
)
from paper_detector import (
    DetectorConfig,
    detect_density_snakes,
    events_as_dicts,
    load_fir_hdf5,
    resample_fir,
)
from training_v3 import (
    ShotSplit,
    TrainingConfig,
    calibrated_probabilities_from_logits,
    event_metrics_by_shot,
    interval_iou,
    intervals_from_centre_predictions,
    make_grouped_dataloaders,
    metrics_from_probabilities,
    train_cnn_v3,
)


WEAK_LABEL_SCHEMA = "mst-snake-weak-teacher-v3/1"
TRAINING_REPORT_SCHEMA = "mst-snake-training-report-v3/2"
PUBLICATION_ANCHOR_SHOT = "fir_1201103019"
FROZEN_SOURCE_NAMES = (
    "annotations.py",
    "artifact_binding_v3.py",
    "cnn_v3.py",
    "paper_detector.py",
    "predict_v3.py",
    "training_v3.py",
    "v3_pipeline.py",
    "visualize_v3.py",
)


@dataclass(frozen=True)
class V3DatasetBundle:
    """In-memory CNN windows with shot-level provenance."""

    features: np.ndarray
    labels: np.ndarray
    shot_ids: np.ndarray
    centre_times_s: np.ndarray
    support_fraction: np.ndarray
    plasma_on: np.ndarray

    def subset(self, mask: np.ndarray) -> "V3DatasetBundle":
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != self.labels.shape:
            raise ValueError("subset mask must have shape (N,)")
        return V3DatasetBundle(
            features=self.features[selected],
            labels=self.labels[selected],
            shot_ids=self.shot_ids[selected],
            centre_times_s=self.centre_times_s[selected],
            support_fraction=self.support_fraction[selected],
            plasma_on=self.plasma_on[selected],
        )


def _sha256_arrays(time_s: np.ndarray, data: np.ndarray) -> str:
    """Hash numerical content and shape, independent of HDF5 container metadata."""

    digest = hashlib.sha256()
    for array in (np.asarray(time_s), np.asarray(data)):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _atomic_json_dump(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _bind_publication_evaluation_to_checkpoint(
    checkpoint_path: str | Path,
    publication_evaluation: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Atomically bind the post-training anchor evaluation into checkpoint metadata."""

    path = Path(checkpoint_path).resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("metadata"), dict
    ):
        raise ValueError("Cannot bind publication evaluation to malformed checkpoint")
    metadata = dict(checkpoint["metadata"])
    metadata["publication_positive_evaluation"] = publication_evaluation
    checkpoint["metadata"] = metadata
    atomic_torch_save(checkpoint, path)
    return metadata, build_report_artifact_binding(path, checkpoint)


def generate_weak_teacher_cache(
    data_dir: str | Path,
    output_path: str | Path,
    *,
    detector_config: DetectorConfig = DetectorConfig(),
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the paper detector on every HDF5 shot and write a versioned cache."""

    directory = Path(data_dir).resolve()
    files = sorted(directory.glob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No HDF5 shots found under {directory}")

    records: list[dict[str, Any]] = []
    for index, path in enumerate(files, start=1):
        time_s, data = load_fir_hdf5(path)
        result = detect_density_snakes(time_s, data, detector_config)
        record = {
            "shot_id": path.stem,
            "file_name": path.name,
            "content_sha256": _sha256_arrays(time_s, data),
            "n_raw_samples": int(len(time_s)),
            "working_sample_rate_hz": float(result.sample_rate_hz),
            "candidate_windows": int(result.candidate_mask.sum()),
            "events": events_as_dicts(result.events),
        }
        records.append(record)
        if verbose:
            print(
                f"[{index:02d}/{len(files):02d}] {path.stem}: "
                f"{len(result.events)} event(s)"
            )

    payload: dict[str, Any] = {
        "schema": WEAK_LABEL_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(directory),
        "detector": {
            "name": "Schmall-2025 contour weak teacher",
            "config": asdict(detector_config),
        },
        "shots": records,
    }
    _atomic_json_dump(payload, Path(output_path).resolve())
    return payload


def load_weak_teacher_cache(path: str | Path) -> dict[str, Any]:
    """Load and structurally validate a v3 weak-teacher cache."""

    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema") != WEAK_LABEL_SCHEMA:
        raise ValueError(
            f"Unsupported weak-label schema {payload.get('schema')!r}; "
            f"expected {WEAK_LABEL_SCHEMA!r}"
        )
    shots = payload.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("Weak-label cache must contain a non-empty shots list")
    required = {"shot_id", "file_name", "content_sha256", "events"}
    seen: set[str] = set()
    for record in shots:
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError("A weak-label shot record is missing required fields")
        shot_id = str(record["shot_id"])
        if shot_id in seen:
            raise ValueError(f"Duplicate weak-label shot id: {shot_id}")
        seen.add(shot_id)
        previous_start = -np.inf
        for event in record["events"]:
            start = float(event["start_time_s"])
            end = float(event["end_time_s"])
            if not np.isfinite(start) or not np.isfinite(end) or end <= start:
                raise ValueError(f"Invalid event interval for {shot_id}: {start}, {end}")
            # The published algorithm can fragment one physical snake across a
            # short disturbance.  Half-window padding may then make adjacent
            # weak-teacher intervals overlap slightly.  Preserve those auditable
            # fragments and union them only when creating a sample mask.
            if start < previous_start:
                raise ValueError(f"Unsorted weak events for {shot_id}")
            previous_start = start
    return payload


def summarize_weak_teacher(payload: dict[str, Any]) -> dict[str, float | int]:
    records = payload["shots"]
    events = [event for record in records for event in record["events"]]
    durations = np.asarray(
        [float(event["end_time_s"]) - float(event["start_time_s"]) for event in events]
    )
    frequencies = np.asarray([float(event["frequency_hz"]) for event in events])
    return {
        "shots": len(records),
        "positive_shots": sum(bool(record["events"]) for record in records),
        "events": len(events),
        "median_duration_ms": float(1e3 * np.median(durations)) if len(events) else 0.0,
        "median_frequency_hz": float(np.median(frequencies)) if len(events) else 0.0,
    }


def _event_mask(time_s: np.ndarray, events: Iterable[dict[str, Any]]) -> np.ndarray:
    mask = np.zeros(len(time_s), dtype=bool)
    for event in events:
        start = float(event["start_time_s"])
        end = float(event["end_time_s"])
        mask |= (time_s >= start) & (time_s < end)
    return mask


def build_v3_dataset(
    payload: dict[str, Any],
    data_dir: str | Path,
    *,
    cnn_sample_rate_hz: float = 20_000.0,
    window_ms: float = 6.0,
    stride_ms: float = 0.25,
    label_support_ms: float = 1.0,
    positive_support: float = 0.5,
    boundary_exclusion_ms: float = 0.5,
    verify_hashes: bool = True,
    verbose: bool = True,
) -> tuple[V3DatasetBundle, dict[str, dict[str, Any]]]:
    """Rebuild CNN windows from calibrated shots and cached event intervals."""

    if payload.get("schema") != WEAK_LABEL_SCHEMA:
        raise ValueError("Call load_weak_teacher_cache or provide a compatible payload")
    directory = Path(data_dir).resolve()

    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    shot_ids: list[np.ndarray] = []
    centre_times: list[np.ndarray] = []
    support: list[np.ndarray] = []
    plasma_windows: list[np.ndarray] = []
    preprocessing: dict[str, dict[str, Any]] = {}

    for record in payload["shots"]:
        path = directory / record["file_name"]
        time_raw, data_raw = load_fir_hdf5(path)
        if verify_hashes:
            actual_hash = _sha256_arrays(time_raw, data_raw)
            if actual_hash != record["content_sha256"]:
                raise ValueError(f"Data hash mismatch for {record['shot_id']}")

        time_s, data, effective_rate = resample_fir(
            time_raw, data_raw, cnn_sample_rate_hz
        )
        density, plasma_on, prep = preprocess_fir_shot(time_s, data)
        teacher_mask = _event_mask(time_s, record["events"])
        x, y, metadata = build_cnn_windows(
            density,
            time_s,
            teacher_mask,
            window_ms=window_ms,
            stride_ms=stride_ms,
            label_support_ms=label_support_ms,
            positive_support=positive_support,
            boundary_exclusion_ms=boundary_exclusion_ms,
            plasma_on=plasma_on,
        )

        features.append(x)
        labels.append(y)
        shot_ids.append(np.full(len(y), record["shot_id"], dtype=object))
        centre_times.append(metadata.centre_times)
        support.append(metadata.support_fraction)
        plasma_windows.append(plasma_on[metadata.centre_indices])
        preprocessing[record["shot_id"]] = {
            "effective_sample_rate_hz": float(effective_rate),
            "baseline": prep.baseline.tolist(),
            "density_scale": prep.density_scale,
            "plasma_threshold_fraction": prep.plasma_threshold,
            "windows": int(len(y)),
            "positive_windows": int(y.sum()),
        }
        if verbose:
            print(
                f"{record['shot_id']}: {len(y)} windows, "
                f"{int(y.sum())} positive"
            )

    bundle = V3DatasetBundle(
        features=np.concatenate(features, axis=0),
        labels=np.concatenate(labels, axis=0),
        shot_ids=np.concatenate(shot_ids, axis=0),
        centre_times_s=np.concatenate(centre_times, axis=0),
        support_fraction=np.concatenate(support, axis=0),
        plasma_on=np.concatenate(plasma_windows, axis=0),
    )
    return bundle, preprocessing


def build_continuous_v3_dataset(
    payload: dict[str, Any],
    data_dir: str | Path,
    shot_ids: Sequence[str],
    *,
    cnn_sample_rate_hz: float = 20_000.0,
    window_ms: float = 6.0,
    stride_ms: float = 0.25,
    verify_hashes: bool = True,
    verbose: bool = True,
) -> tuple[V3DatasetBundle, dict[str, dict[str, Any]]]:
    """Build every valid deployment-stride window for selected shots.

    Unlike :func:`build_v3_dataset`, this path performs no boundary exclusion
    and no negative thinning. It is therefore the only admissible calibration
    and test distribution for a continuously deployed frozen detector.
    """

    if payload.get("schema") != WEAK_LABEL_SCHEMA:
        raise ValueError("Call load_weak_teacher_cache or provide a compatible payload")
    records = {str(record["shot_id"]): record for record in payload["shots"]}
    requested = tuple(str(shot_id) for shot_id in shot_ids)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("shot_ids must be a non-empty unique sequence")
    unknown = sorted(set(requested) - set(records))
    if unknown:
        raise ValueError(f"Continuous dataset shots absent from cache: {unknown}")

    directory = Path(data_dir).resolve()
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    output_shots: list[np.ndarray] = []
    centre_times: list[np.ndarray] = []
    support: list[np.ndarray] = []
    plasma_windows: list[np.ndarray] = []
    preprocessing: dict[str, dict[str, Any]] = {}
    for shot_id in requested:
        record = records[shot_id]
        path = directory / str(record["file_name"])
        time_raw, data_raw = load_fir_hdf5(path)
        if verify_hashes and _sha256_arrays(time_raw, data_raw) != record["content_sha256"]:
            raise ValueError(f"Data hash mismatch for {shot_id}")
        time_s, data, effective_rate = resample_fir(
            time_raw, data_raw, cnn_sample_rate_hz
        )
        density, plasma_on, prep = preprocess_fir_shot(time_s, data)
        x, metadata = build_inference_windows(
            density, time_s, window_ms=window_ms, stride_ms=stride_ms
        )
        teacher_mask = _event_mask(time_s, record["events"])
        y = teacher_mask[metadata.centre_indices].astype(np.float32)
        features.append(x)
        labels.append(y)
        output_shots.append(np.full(len(y), shot_id, dtype=object))
        centre_times.append(metadata.centre_times)
        support.append(y.copy())
        plasma_windows.append(plasma_on[metadata.centre_indices])
        preprocessing[shot_id] = {
            "effective_sample_rate_hz": float(effective_rate),
            "baseline": prep.baseline.tolist(),
            "density_scale": prep.density_scale,
            "plasma_threshold_fraction": prep.plasma_threshold,
            "windows": int(len(y)),
            "positive_windows": int(y.sum()),
            "plasma_on_windows": int(plasma_on[metadata.centre_indices].sum()),
            "sampling": "every_valid_deployment_stride",
        }
        if verbose:
            print(f"{shot_id}: {len(y)} continuous windows, {int(y.sum())} positive")

    return (
        V3DatasetBundle(
            features=np.concatenate(features, axis=0),
            labels=np.concatenate(labels, axis=0),
            shot_ids=np.concatenate(output_shots, axis=0),
            centre_times_s=np.concatenate(centre_times, axis=0),
            support_fraction=np.concatenate(support, axis=0),
            plasma_on=np.concatenate(plasma_windows, axis=0),
        ),
        preprocessing,
    )


def stratified_weak_teacher_split(
    payload: dict[str, Any],
    *,
    seed: int = 42,
    anchor_test_shot: str | None = PUBLICATION_ANCHOR_SHOT,
    train_fraction: float = 0.70,
    calibration_fraction: float = 0.15,
) -> ShotSplit:
    """Create a deterministic shot split stratified by weak-event presence.

    The strata are used only to avoid a degenerate calibration or test set.  No
    windows are split, and the publication anchor is held out from CNN fitting,
    early stopping, and thresholding.  It is not blind: the published event was
    already used to validate the paper detector and inform project design.
    """

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must lie strictly between zero and one")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must lie strictly between zero and one")
    if train_fraction + calibration_fraction >= 1.0:
        raise ValueError("train + calibration fractions must leave a test fraction")

    records = payload.get("shots")
    if not isinstance(records, list) or len(records) < 6:
        raise ValueError("At least six weak-teacher shots are required")
    status = {str(record["shot_id"]): bool(record["events"]) for record in records}
    if len(status) != len(records):
        raise ValueError("Weak-teacher shot ids must be unique")
    if anchor_test_shot is not None and anchor_test_shot not in status:
        raise ValueError(f"Anchor test shot {anchor_test_shot!r} is absent")

    n_total = len(status)
    n_train = min(n_total - 2, max(1, int(np.floor(n_total * train_fraction))))
    n_calibration = min(
        n_total - n_train - 1,
        max(1, int(np.floor(n_total * calibration_fraction))),
    )
    capacities = (n_train, n_calibration, n_total - n_train - n_calibration)
    positives = sorted(name for name, has_events in status.items() if has_events)
    negatives = sorted(name for name, has_events in status.items() if not has_events)
    if len(positives) < 3 or len(negatives) < 3:
        raise ValueError(
            "Stratified train/calibration/test requires at least three positive "
            "and three all-negative weak-teacher shots"
        )

    # Enumerate the small integer allocation problem.  This guarantees exact
    # global split sizes and at least one member of each stratum per split while
    # staying as close as possible to the requested proportions.
    expected_positive = np.asarray(capacities, dtype=np.float64) * (
        len(positives) / n_total
    )
    candidates: list[tuple[float, tuple[int, int, int]]] = []
    for positive_train in range(1, capacities[0]):
        for positive_calibration in range(1, capacities[1]):
            positive_test = len(positives) - positive_train - positive_calibration
            positive_counts = (
                positive_train,
                positive_calibration,
                positive_test,
            )
            if positive_test < 1 or positive_test >= capacities[2]:
                continue
            if anchor_test_shot is not None:
                anchor_is_positive = status[anchor_test_shot]
                if anchor_is_positive and positive_test < 1:
                    continue
                if not anchor_is_positive and capacities[2] - positive_test < 1:
                    continue
            score = float(
                np.sum((np.asarray(positive_counts) - expected_positive) ** 2)
            )
            candidates.append((score, positive_counts))
    if not candidates:
        raise ValueError("Could not construct a non-degenerate stratified split")
    _, positive_counts = min(candidates, key=lambda item: (item[0], item[1]))
    negative_counts = tuple(
        capacity - positive
        for capacity, positive in zip(capacities, positive_counts, strict=True)
    )

    rng = np.random.default_rng(int(seed))
    assigned: dict[str, list[str]] = {
        "train": [],
        "calibration": [],
        "test": [],
    }
    group_names = ("train", "calibration", "test")
    for members, counts in ((positives, positive_counts), (negatives, negative_counts)):
        pool = [name for name in members if name != anchor_test_shot]
        rng.shuffle(pool)
        remaining_counts = list(counts)
        if anchor_test_shot in members:
            assigned["test"].append(anchor_test_shot)
            remaining_counts[2] -= 1
        cursor = 0
        for group_name, count in zip(group_names, remaining_counts, strict=True):
            assigned[group_name].extend(pool[cursor : cursor + count])
            cursor += count
        if cursor != len(pool):
            raise AssertionError("Stratum allocation did not consume every shot")

    split = ShotSplit(
        train=tuple(sorted(assigned["train"])),
        calibration=tuple(sorted(assigned["calibration"])),
        test=tuple(sorted(assigned["test"])),
    )
    split.validate()
    return split


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_provenance(root: Path) -> dict[str, Any]:
    """Fingerprint executable sources and capture the surrounding git state."""

    missing = [name for name in FROZEN_SOURCE_NAMES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot freeze incomplete source provenance: " + ", ".join(missing)
        )
    hashes = {name: _file_sha256(root / name) for name in FROZEN_SOURCE_NAMES}
    git: dict[str, Any]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        git = {
            "commit": commit,
            "dirty": bool(status),
            "status_short": status,
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        git = {"available": False, "error": type(exc).__name__}
    return {"source_sha256": hashes, "git": git}


def _preflight_frozen_training_paths(
    *,
    data_dir: str | Path,
    cache_path: str | Path,
    checkpoint_path: str | Path,
    report_path: str | Path,
) -> dict[str, Path]:
    """Protect every training input before replacing either frozen artifact."""

    source_root = Path(__file__).resolve().parent
    data_root = Path(data_dir).expanduser().resolve()
    protected: dict[str, Path] = {
        "weak-teacher cache": Path(cache_path),
        "canonical annotations": DEFAULT_ANNOTATIONS_PATH,
        **{
            f"training source {name}": source_root / name
            for name in FROZEN_SOURCE_NAMES
        },
        **{
            f"FIR input {path.name}": path
            for path in sorted(data_root.glob("*.hdf5"))
        },
    }
    return validate_artifact_output_paths(
        {"checkpoint": checkpoint_path, "training report": report_path},
        protected_inputs=protected,
    )


def _predict_probabilities(
    model: torch.nn.Module,
    features: np.ndarray,
    *,
    batch_size: int,
    score_slope: float,
    score_intercept: float,
) -> np.ndarray:
    device = next(model.parameters()).device
    logits: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(
                device, non_blocking=True
            )
            logits.append(model(batch).cpu().numpy())
    return calibrated_probabilities_from_logits(
        np.concatenate(logits).astype(np.float64),
        slope=score_slope,
        intercept=score_intercept,
    )


def evaluate_publication_anchor(
    model: torch.nn.Module,
    *,
    data_dir: str | Path,
    shot_id: str,
    threshold: float,
    sample_rate_hz: float,
    window_ms: float,
    stride_ms: float,
    batch_size: int,
    min_event_duration_ms: float,
    score_slope: float,
    score_intercept: float,
    expected_numerical_sha256: str,
) -> dict[str, Any]:
    """Evaluate timing on the publication-positive interval without inventing negatives."""

    publication_events = [
        event
        for event in load_annotations()
        if event.shot_id == shot_id and event.event_class is EventClass.SNAKE
    ]
    if len(publication_events) != 1:
        raise ValueError(
            f"Expected exactly one publication snake interval for {shot_id}; "
            f"found {len(publication_events)}"
        )
    publication = publication_events[0]
    time_raw, data_raw = load_fir_hdf5(Path(data_dir) / f"{shot_id}.hdf5")
    actual_numerical_sha256 = _sha256_arrays(time_raw, data_raw)
    if actual_numerical_sha256 != expected_numerical_sha256:
        raise ValueError(
            "Publication-anchor FIR numerical content changed after weak-cache freezing"
        )
    time_s, data, _ = resample_fir(time_raw, data_raw, sample_rate_hz)
    density, _, _ = preprocess_fir_shot(time_s, data)
    features, metadata = build_inference_windows(
        density, time_s, window_ms=window_ms, stride_ms=stride_ms
    )
    probabilities = _predict_probabilities(
        model,
        features,
        batch_size=batch_size,
        score_slope=score_slope,
        score_intercept=score_intercept,
    )
    decisions = probabilities >= threshold
    step_s = stride_ms * 1e-3
    predicted_intervals = intervals_from_centre_predictions(
        metadata.centre_times,
        decisions,
        centre_step_s=step_s,
        min_duration_s=min_event_duration_ms * 1e-3,
    )
    reference_interval = (float(publication.start_s), float(publication.end_s))
    overlaps = [interval_iou(interval, reference_interval) for interval in predicted_intervals]
    best_index = int(np.argmax(overlaps)) if overlaps else None
    best_interval = predicted_intervals[best_index] if best_index is not None else None
    inside = (metadata.centre_times >= publication.start_s) & (
        metadata.centre_times < publication.end_s
    )
    if not inside.any():
        raise ValueError("No inference centres fall inside the publication interval")

    return {
        "shot_id": shot_id,
        "reference_source": publication.source,
        "fir_numerical_sha256": actual_numerical_sha256,
        "fir_numerical_hash_verified": True,
        "reference_interval_s": list(reference_interval),
        "reference_duration_ms": 1e3 * (publication.end_s - publication.start_s),
        "reference_positive_windows": int(inside.sum()),
        "positive_interval_window_recall": float(decisions[inside].mean()),
        "positive_interval_mean_probability": float(probabilities[inside].mean()),
        "positive_interval_min_probability": float(probabilities[inside].min()),
        "predicted_intervals_s": [list(interval) for interval in predicted_intervals],
        "best_matching_interval_s": None if best_interval is None else list(best_interval),
        "best_temporal_iou": 0.0 if best_index is None else float(overlaps[best_index]),
        "best_onset_error_ms": (
            None
            if best_interval is None
            else 1e3 * abs(best_interval[0] - publication.start_s)
        ),
        "decision_threshold": float(threshold),
        "minimum_predicted_event_duration_ms": float(min_event_duration_ms),
        "expert_negative_coverage": False,
        "precision_or_false_positive_rate_estimable": False,
        "interpretation": (
            "Only the cited positive interval is expert-supported. Time outside it is "
            "unannotated, so predicted intervals outside it are not counted as false positives."
        ),
    }


def evaluate_continuous_weak_teacher_test(
    model: torch.nn.Module,
    *,
    payload: dict[str, Any],
    data_dir: str | Path,
    shot_ids: Sequence[str],
    threshold: float,
    sample_rate_hz: float,
    window_ms: float,
    stride_ms: float,
    batch_size: int,
    min_event_duration_ms: float,
    score_slope: float,
    score_intercept: float,
    event_iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate every stride position on held-out shots, including easy negatives.

    The training dataset intentionally omits uncertain teacher boundaries and
    thins off-plasma negatives.  This deployment-style pass does neither, so event
    fragmentation and false triggers are measured on continuous probability traces.
    """

    records = {str(record["shot_id"]): record for record in payload["shots"]}
    unknown = sorted(set(shot_ids) - set(records))
    if unknown:
        raise ValueError(f"Continuous evaluation shots absent from cache: {unknown}")

    probabilities_all: list[np.ndarray] = []
    truth_all: list[np.ndarray] = []
    times_all: list[np.ndarray] = []
    shots_all: list[np.ndarray] = []
    plasma_all: list[np.ndarray] = []
    per_shot_counts: dict[str, dict[str, int]] = {}
    for shot_id in shot_ids:
        record = records[shot_id]
        time_raw, data_raw = load_fir_hdf5(Path(data_dir) / record["file_name"])
        time_s, data, _ = resample_fir(time_raw, data_raw, sample_rate_hz)
        density, plasma_on, _ = preprocess_fir_shot(time_s, data)
        features, metadata = build_inference_windows(
            density, time_s, window_ms=window_ms, stride_ms=stride_ms
        )
        probabilities = _predict_probabilities(
            model,
            features,
            batch_size=batch_size,
            score_slope=score_slope,
            score_intercept=score_intercept,
        )
        teacher_mask = _event_mask(time_s, record["events"])
        truth = teacher_mask[metadata.centre_indices]
        centre_plasma = plasma_on[metadata.centre_indices]

        probabilities_all.append(probabilities)
        truth_all.append(truth)
        times_all.append(metadata.centre_times)
        shots_all.append(np.full(len(truth), shot_id, dtype=object))
        plasma_all.append(centre_plasma)
        per_shot_counts[shot_id] = {
            "windows": int(len(truth)),
            "positive_centres": int(truth.sum()),
            "plasma_on_centres": int(centre_plasma.sum()),
        }

    probabilities = np.concatenate(probabilities_all)
    truth = np.concatenate(truth_all)
    centre_times = np.concatenate(times_all)
    shot_names = np.concatenate(shots_all)
    plasma_on = np.concatenate(plasma_all)
    decisions = probabilities >= threshold
    all_window_metrics = metrics_from_probabilities(
        probabilities, truth, threshold=threshold
    )
    plasma_window_metrics = metrics_from_probabilities(
        probabilities[plasma_on], truth[plasma_on], threshold=threshold
    )
    event_metrics = event_metrics_by_shot(
        centre_times,
        decisions,
        truth,
        shot_names,
        centre_step_s=stride_ms * 1e-3,
        min_duration_s=min_event_duration_ms * 1e-3,
        iou_threshold=event_iou_threshold,
    )
    event_metrics["iou_sensitivity_curve"] = {
        f"{iou_threshold:.2f}": event_metrics_by_shot(
            centre_times,
            decisions,
            truth,
            shot_names,
            centre_step_s=stride_ms * 1e-3,
            min_duration_s=min_event_duration_ms * 1e-3,
            iou_threshold=iou_threshold,
        )["aggregate"]
        for iou_threshold in (0.10, 0.30, 0.50, 0.70)
    }
    return {
        "all_window_metrics": all_window_metrics,
        "plasma_on_window_metrics": plasma_window_metrics,
        "event_metrics": event_metrics,
        "per_shot_counts": per_shot_counts,
        "evaluation_windows": int(len(truth)),
        "plasma_on_windows": int(plasma_on.sum()),
        "method": (
            "Every valid stride position was inferred; no weak-boundary exclusion "
            "or off-plasma thinning was applied."
        ),
    }


def _default_paths() -> tuple[Path, Path, Path, Path]:
    root = Path(__file__).resolve().parent
    return (
        root.parent / "fir_snakes",
        root / "results" / "v3" / "weak_teacher_events.json",
        root / "checkpoints" / "v3_best_model.pt",
        root / "results" / "v3" / "training_report.json",
    )


def _parser() -> argparse.ArgumentParser:
    data_default, cache_default, checkpoint_default, report_default = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    label = subparsers.add_parser("label", help="generate the paper weak-teacher cache")
    label.add_argument("--data-dir", type=Path, default=data_default)
    label.add_argument("--output", type=Path, default=cache_default)

    summary = subparsers.add_parser("summarize", help="summarize a weak-teacher cache")
    summary.add_argument("--cache", type=Path, default=cache_default)

    train = subparsers.add_parser(
        "train",
        help="train and evaluate the leakage-resistant detection-only CNN",
    )
    train.add_argument("--data-dir", type=Path, default=data_default)
    train.add_argument("--cache", type=Path, default=cache_default)
    train.add_argument("--checkpoint", type=Path, default=checkpoint_default)
    train.add_argument("--report", type=Path, default=report_default)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--anchor-test-shot", default=PUBLICATION_ANCHOR_SHOT)
    train.add_argument("--sample-rate-hz", type=float, default=20_000.0)
    train.add_argument("--window-ms", type=float, default=6.0)
    train.add_argument("--stride-ms", type=float, default=0.25)
    train.add_argument("--label-support-ms", type=float, default=1.0)
    train.add_argument("--positive-support", type=float, default=0.5)
    train.add_argument("--boundary-exclusion-ms", type=float, default=0.5)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--max-epochs", type=int, default=80)
    train.add_argument("--patience", type=int, default=12)
    train.add_argument("--learning-rate", type=float, default=5e-4)
    train.add_argument("--weight-decay", type=float, default=5e-4)
    train.add_argument("--minimum-precision", type=float)
    train.add_argument("--event-min-duration-ms", type=float, default=1.0)
    train.add_argument("--test-bootstrap-replicates", type=int, default=500)
    train.add_argument("--device", default="auto")
    train.add_argument(
        "--verify-hashes", action=argparse.BooleanOptionalAction, default=True
    )
    train.add_argument(
        "--augment-train", action=argparse.BooleanOptionalAction, default=True
    )
    train.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=True
    )

    predict = subparsers.add_parser(
        "predict",
        help="run a frozen checkpoint/report pair on unseen HDF5 shots",
    )
    predict.add_argument("inputs", nargs="+", type=Path, help="one or more FIR HDF5 files")
    predict.add_argument("--checkpoint", type=Path, default=checkpoint_default)
    predict.add_argument("--report", type=Path, default=report_default)
    predict.add_argument("--output", type=Path, required=True, help="atomic JSON result")
    predict.add_argument(
        "--probabilities",
        type=Path,
        help="optional atomic NPZ probability timeline",
    )
    predict.add_argument("--device", default="auto")
    predict.add_argument("--batch-size", type=int, default=256)
    # These options exist only to turn an attempted scientific override into an
    # explicit frozen-protocol error instead of an unrecognized or ignored flag.
    predict.add_argument("--threshold", type=float, help=argparse.SUPPRESS)
    predict.add_argument("--sample-rate-hz", type=float, help=argparse.SUPPRESS)
    predict.add_argument("--window-ms", type=float, help=argparse.SUPPRESS)
    predict.add_argument("--stride-ms", type=float, help=argparse.SUPPRESS)
    predict.add_argument(
        "--minimum-duration-ms",
        "--event-min-duration-ms",
        dest="minimum_duration_ms",
        type=float,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "label":
        payload = generate_weak_teacher_cache(args.data_dir, args.output)
        print(json.dumps(summarize_weak_teacher(payload), indent=2))
        print(f"Saved: {args.output.resolve()}")
        return 0
    if args.command == "summarize":
        payload = load_weak_teacher_cache(args.cache)
        print(json.dumps(summarize_weak_teacher(payload), indent=2))
        return 0
    if args.command == "predict":
        from predict_v3 import predict_hdf5_files

        result = predict_hdf5_files(
            args.inputs,
            checkpoint_path=args.checkpoint,
            report_path=args.report,
            output_path=args.output,
            probability_output_path=args.probabilities,
            device=args.device,
            batch_size=args.batch_size,
            threshold_override=args.threshold,
            sample_rate_hz_override=args.sample_rate_hz,
            window_ms_override=args.window_ms,
            stride_ms_override=args.stride_ms,
            minimum_duration_ms_override=args.minimum_duration_ms,
        )
        print(
            json.dumps(
                {
                    "prediction_count": result["prediction_count"],
                    "candidate_counts": {
                        row["shot_id"]: row["candidate_count"]
                        for row in result["predictions"]
                    },
                    "output": str(args.output.resolve()),
                    "probabilities": (
                        None
                        if args.probabilities is None
                        else str(args.probabilities.resolve())
                    ),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "train":
        if not args.verify_hashes:
            raise ValueError(
                "Frozen supervised artifact generation requires --verify-hashes"
            )
        _preflight_frozen_training_paths(
            data_dir=args.data_dir,
            cache_path=args.cache,
            checkpoint_path=args.checkpoint,
            report_path=args.report,
        )
        cache_path = args.cache.resolve()
        payload = load_weak_teacher_cache(cache_path)
        print("Rebuilding windows from hash-verified FIR shots...")
        bundle, preprocessing = build_v3_dataset(
            payload,
            args.data_dir,
            cnn_sample_rate_hz=args.sample_rate_hz,
            window_ms=args.window_ms,
            stride_ms=args.stride_ms,
            label_support_ms=args.label_support_ms,
            positive_support=args.positive_support,
            boundary_exclusion_ms=args.boundary_exclusion_ms,
            verify_hashes=args.verify_hashes,
        )
        split = stratified_weak_teacher_split(
            payload,
            seed=args.seed,
            anchor_test_shot=args.anchor_test_shot,
        )
        accepted_train = bundle.subset(np.isin(bundle.shot_ids, split.train))
        continuous_evaluation, continuous_preprocessing = build_continuous_v3_dataset(
            payload,
            args.data_dir,
            (*split.calibration, *split.test),
            cnn_sample_rate_hz=args.sample_rate_hz,
            window_ms=args.window_ms,
            stride_ms=args.stride_ms,
            verify_hashes=args.verify_hashes,
        )
        loader_bundle = V3DatasetBundle(
            features=np.concatenate(
                (accepted_train.features, continuous_evaluation.features), axis=0
            ),
            labels=np.concatenate(
                (accepted_train.labels, continuous_evaluation.labels), axis=0
            ),
            shot_ids=np.concatenate(
                (accepted_train.shot_ids, continuous_evaluation.shot_ids), axis=0
            ),
            centre_times_s=np.concatenate(
                (
                    accepted_train.centre_times_s,
                    continuous_evaluation.centre_times_s,
                ),
                axis=0,
            ),
            support_fraction=np.concatenate(
                (
                    accepted_train.support_fraction,
                    continuous_evaluation.support_fraction,
                ),
                axis=0,
            ),
            plasma_on=np.concatenate(
                (accepted_train.plasma_on, continuous_evaluation.plasma_on), axis=0
            ),
        )
        loaders = make_grouped_dataloaders(
            loader_bundle.features,
            loader_bundle.labels,
            loader_bundle.shot_ids,
            split,
            centre_times=loader_bundle.centre_times_s,
            plasma_on=loader_bundle.plasma_on,
            batch_size=args.batch_size,
            seed=args.seed,
            num_workers=args.num_workers,
            pin_memory=args.device in {"auto", "cuda"} and torch.cuda.is_available(),
            augment_train=args.augment_train,
        )
        window_config = {
            "sample_rate_hz": args.sample_rate_hz,
            "window_ms": args.window_ms,
            "stride_ms": args.stride_ms,
            "label_support_ms": args.label_support_ms,
            "positive_support": args.positive_support,
            "boundary_exclusion_ms": args.boundary_exclusion_ms,
            "off_plasma_negative_thinning": 4,
        }
        preprocessing_config = {
            "method": "pre-plasma chord baselines plus one robust shot scale",
            "baseline_end_s": 0.0,
            "scale_percentile": 95.0,
            "plasma_fraction": 0.15,
            "clip_range": [-0.5, 3.0],
            "weak_teacher_schema": payload["schema"],
            "weak_teacher_cache_sha256": _file_sha256(cache_path),
            "per_shot_fitted_values": preprocessing,
        }
        training_config = TrainingConfig(
            seed=args.seed,
            max_epochs=args.max_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            patience=args.patience,
            calibration_monitor="auprc",
            threshold_objective="f1",
            minimum_precision=args.minimum_precision,
            event_min_duration_s=args.event_min_duration_ms * 1e-3,
            test_bootstrap_replicates=args.test_bootstrap_replicates,
            device=args.device,
            deterministic=args.deterministic,
        )
        source_provenance = _source_provenance(Path(__file__).resolve().parent)
        source_provenance["data_hashes_verified"] = True
        reference_events = [
            event
            for event in load_annotations(DEFAULT_ANNOTATIONS_PATH)
            if event.shot_id == args.anchor_test_shot
            and event.event_class is EventClass.SNAKE
        ]
        if len(reference_events) != 1:
            raise ValueError(
                "Training requires exactly one frozen publication anchor interval"
            )
        reference_event = reference_events[0]
        reference_records = [
            record
            for record in payload["shots"]
            if str(record.get("shot_id")) == reference_event.shot_id
        ]
        if len(reference_records) != 1:
            raise ValueError("Training requires one weak-cache record for the anchor shot")
        reference_fir_hash = str(reference_records[0].get("content_sha256", ""))
        if len(reference_fir_hash) != 64:
            raise ValueError("Publication-anchor FIR numerical fingerprint is malformed")
        reference_provenance = {
            "canonical_annotations_path_at_training": str(
                DEFAULT_ANNOTATIONS_PATH.resolve()
            ),
            "canonical_annotations_sha256": _file_sha256(
                DEFAULT_ANNOTATIONS_PATH.resolve()
            ),
            "publication_anchor": {
                "shot_id": reference_event.shot_id,
                "start_s": float(reference_event.start_s),
                "end_s": float(reference_event.end_s),
                "class": reference_event.event_class.value,
                "source": reference_event.source,
                "annotator": reference_event.annotator,
                "fir_numerical_sha256": reference_fir_hash,
            },
        }
        print(
            f"Training on {loaders.counts['train']['windows']} windows from "
            f"{len(split.train)} shots; calibration and test remain shot-disjoint."
        )
        result = train_cnn_v3(
            loaders,
            preprocessing_config=preprocessing_config,
            window_config=window_config,
            training_config=training_config,
            checkpoint_path=args.checkpoint.resolve(),
            source_provenance=source_provenance,
            reference_provenance=reference_provenance,
            verbose=True,
        )
        publication_evaluation = evaluate_publication_anchor(
            result.model,
            data_dir=args.data_dir,
            shot_id=args.anchor_test_shot,
            threshold=result.threshold,
            sample_rate_hz=args.sample_rate_hz,
            window_ms=args.window_ms,
            stride_ms=args.stride_ms,
            batch_size=args.batch_size,
            min_event_duration_ms=args.event_min_duration_ms,
            score_slope=float(result.score_calibration["slope"]),
            score_intercept=float(result.score_calibration["intercept"]),
            expected_numerical_sha256=reference_fir_hash,
        )
        (
            result.checkpoint_metadata,
            result.checkpoint_artifact_binding,
        ) = _bind_publication_evaluation_to_checkpoint(
            args.checkpoint.resolve(), publication_evaluation
        )
        if result.checkpoint_artifact_binding is None:
            raise RuntimeError("Training did not produce a bound checkpoint artifact")
        report: dict[str, Any] = {
            "schema": TRAINING_REPORT_SCHEMA,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "scientific_status": (
                "Held-out weak-teacher benchmark plus one publication-positive timing "
                "check; not an expert-labeled sensitivity/specificity estimate."
            ),
            "weak_teacher": {
                "cache_path": str(cache_path),
                "cache_sha256": _file_sha256(cache_path),
                "summary": summarize_weak_teacher(payload),
            },
            "dataset": {
                "accepted_training_windows": {
                    "features_shape": list(accepted_train.features.shape),
                    "windows": int(len(accepted_train.labels)),
                    "positive_windows": int(accepted_train.labels.sum()),
                    "positive_fraction": float(accepted_train.labels.mean()),
                    "shots": int(len(np.unique(accepted_train.shot_ids))),
                    "boundary_exclusion_and_negative_thinning": True,
                },
                "continuous_calibration_and_test_windows": {
                    "features_shape": list(continuous_evaluation.features.shape),
                    "windows": int(len(continuous_evaluation.labels)),
                    "positive_windows": int(continuous_evaluation.labels.sum()),
                    "positive_fraction": float(continuous_evaluation.labels.mean()),
                    "shots": int(len(np.unique(continuous_evaluation.shot_ids))),
                    "plasma_on_windows": int(continuous_evaluation.plasma_on.sum()),
                    "boundary_exclusion_and_negative_thinning": False,
                    "per_shot_preprocessing": continuous_preprocessing,
                },
            },
            "split": split.as_dict(),
            "split_counts": loaders.counts,
            "anchor_held_out_from_cnn_selection": args.anchor_test_shot,
            "model": {
                "class": type(result.model).__name__,
                "constructor_config": result.checkpoint_metadata[
                    "model_constructor_config"
                ],
                "trainable_parameters": count_trainable_parameters(result.model),
                "checkpoint_path": str(args.checkpoint.resolve()),
                "best_epoch": result.best_epoch,
                "checkpoint_sha256": result.checkpoint_artifact_binding[
                    "checkpoint_sha256"
                ],
                "model_state_sha256": result.checkpoint_artifact_binding[
                    "model_state_sha256"
                ],
            },
            "artifact_binding": result.checkpoint_artifact_binding,
            "decision_threshold": result.threshold,
            "score_calibration": result.score_calibration,
            "calibration_continuous_weak_teacher_metrics": result.calibration_metrics,
            "test_continuous_weak_teacher_metrics": result.test_metrics,
            "test_continuous_event_metrics": result.test_event_metrics,
            "publication_positive_evaluation": publication_evaluation,
            "window_config": window_config,
            "training_config": asdict(training_config),
            "feature_schema": result.checkpoint_metadata["feature_schema"],
            "postprocessing_config": result.checkpoint_metadata[
                "postprocessing_config"
            ],
            "evaluation_scope_contract": result.checkpoint_metadata[
                "evaluation_scope_contract"
            ],
            "runtime_provenance": result.checkpoint_metadata[
                "runtime_provenance"
            ],
            "source_provenance": result.checkpoint_metadata[
                "source_provenance"
            ],
            "reference_provenance": result.checkpoint_metadata[
                "reference_provenance"
            ],
            "limitations": [
                "Weak-teacher agreement is not agreement with independent expert truth.",
                "Only one publication-positive interval is currently expert-backed.",
                "No expert-negative intervals exist, so scientific precision, specificity, "
                "and false-positive rate are not yet estimable.",
                "Uncertainty across campaigns requires more adjudicated shots and grouped "
                "cross-validation.",
            ],
        }
        _atomic_json_dump(report, args.report.resolve())
        print("\nFrozen evaluation")
        print(json.dumps({
            "best_epoch": result.best_epoch,
            "threshold": result.threshold,
            "calibration_f1": result.calibration_metrics["f1"],
            "test_f1_vs_weak_teacher": result.test_metrics["f1"],
            "test_auprc_vs_weak_teacher": result.test_metrics["auprc"],
            "continuous_test_event_f1_vs_weak_teacher": result.test_event_metrics[
                "aggregate"
            ]["event_f1"],
            "publication_positive_window_recall": publication_evaluation[
                "positive_interval_window_recall"
            ],
            "publication_best_temporal_iou": publication_evaluation[
                "best_temporal_iou"
            ],
        }, indent=2))
        print(f"Checkpoint: {args.checkpoint.resolve()}")
        print(f"Report: {args.report.resolve()}")
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
