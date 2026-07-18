"""Frozen, cache-independent inference for unseen eleven-chord FIR shots."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from artifact_binding_v3 import (
    VerifiedCheckpointReport,
    load_verified_checkpoint_report,
    sha256_file,
)
from cnn_v3 import SnakeCNNV3, build_inference_windows, preprocess_fir_shot
from paper_detector import load_fir_hdf5, resample_fir
from training_v3 import (
    calibrated_probabilities_from_logits,
    intervals_from_centre_predictions,
)


TRAINING_REPORT_SCHEMA = "mst-snake-training-report-v3/2"
PREDICTION_SCHEMA = "mst-snake-frozen-prediction-v3/2"
PROBABILITY_TRACE_SCHEMA = "mst-snake-probability-trace-v3/2"
SCIENTIFIC_CAVEAT = (
    "CNN outputs are weak-teacher-calibrated density-snake candidate scores learned "
    "from a correlated "
    "weak teacher. They are not confirmed density snakes, physical subtype labels, "
    "or independently validated precision estimates."
)
INFERENCE_SOURCE_NAMES = (
    "artifact_binding_v3.py",
    "cnn_v3.py",
    "paper_detector.py",
    "predict_v3.py",
    "training_v3.py",
    "v3_pipeline.py",
)


@dataclass(frozen=True, slots=True)
class FrozenPredictConfig:
    threshold: float
    sample_rate_hz: float
    window_ms: float
    stride_ms: float
    minimum_duration_s: float
    baseline_end_s: float
    scale_percentile: float
    plasma_fraction: float
    clip_range: tuple[float, float]
    model_constructor_config: dict[str, Any]
    feature_schema: dict[str, Any]
    postprocessing_config: dict[str, Any]
    score_calibration_slope: float
    score_calibration_intercept: float
    score_calibration: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LoadedFrozenPredictor:
    model: SnakeCNNV3
    config: FrozenPredictConfig
    artifacts: VerifiedCheckpointReport
    source_verification: dict[str, Any]
    requested_device: str
    resolved_device: str


def _finite_number(mapping: Mapping[str, Any], key: str, *, context: str) -> float:
    try:
        value = float(mapping[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{context} lacks finite numeric field {key!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{context}.{key} must be finite")
    return value


def parse_frozen_predict_config(
    report: Mapping[str, Any], metadata: Mapping[str, Any]
) -> FrozenPredictConfig:
    """Extract only checkpoint-bound settings; publication fields are irrelevant."""

    if report.get("schema") != TRAINING_REPORT_SCHEMA:
        raise ValueError("Unsupported frozen training report schema")
    if metadata.get("schema_version") != 2:
        raise ValueError("Frozen prediction requires checkpoint metadata schema_version=2")
    if metadata.get("model_class") != "SnakeCNNV3":
        raise ValueError("Checkpoint does not describe SnakeCNNV3")
    constructor = metadata.get("model_constructor_config")
    if not isinstance(constructor, Mapping):
        raise ValueError("Checkpoint lacks model_constructor_config")
    feature_schema = metadata.get("feature_schema")
    postprocessing = metadata.get("postprocessing_config")
    if not isinstance(feature_schema, Mapping) or not isinstance(
        postprocessing, Mapping
    ):
        raise ValueError("Checkpoint lacks frozen feature/postprocessing schema")
    expected_feature_schema = {
        "features": ["shot_relative_density", "window_mean_subtracted_density"],
        "input_layout": "N,2,time,chord",
        "chords": 11,
    }
    if dict(feature_schema) != expected_feature_schema:
        raise ValueError("Unsupported frozen feature schema")
    score_calibration = metadata.get("score_calibration")
    if not isinstance(score_calibration, Mapping):
        raise ValueError("Checkpoint lacks frozen score calibration")
    if score_calibration.get("method") != "platt_sigmoid_v1":
        raise ValueError("Unsupported frozen score-calibration method")
    score_slope = _finite_number(
        score_calibration, "slope", context="score calibration"
    )
    score_intercept = _finite_number(
        score_calibration, "intercept", context="score calibration"
    )
    if score_slope <= 0.0:
        raise ValueError("Frozen score-calibration slope must be positive")
    if score_calibration.get("fit_split") != "continuous_calibration":
        raise ValueError("Score calibration was not fitted on continuous calibration")
    if score_calibration.get("target") != "weak_teacher_window_label":
        raise ValueError("Unsupported score-calibration target")

    threshold = _finite_number(metadata, "decision_threshold", context="checkpoint metadata")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Frozen decision threshold must lie in [0, 1]")
    window = metadata.get("window_config")
    preprocessing = metadata.get("preprocessing_config")
    training = metadata.get("training_config")
    if not all(isinstance(value, Mapping) for value in (window, preprocessing, training)):
        raise ValueError("Checkpoint lacks frozen window, preprocessing, or training config")
    assert isinstance(window, Mapping)
    assert isinstance(preprocessing, Mapping)
    assert isinstance(training, Mapping)
    sample_rate = _finite_number(window, "sample_rate_hz", context="window config")
    window_ms = _finite_number(window, "window_ms", context="window config")
    stride_ms = _finite_number(window, "stride_ms", context="window config")
    minimum_duration = _finite_number(
        training, "event_min_duration_s", context="training config"
    )
    post_minimum_duration = _finite_number(
        postprocessing,
        "minimum_event_duration_s",
        context="postprocessing config",
    )
    baseline_end = _finite_number(
        preprocessing, "baseline_end_s", context="preprocessing config"
    )
    scale_percentile = _finite_number(
        preprocessing, "scale_percentile", context="preprocessing config"
    )
    plasma_fraction = _finite_number(
        preprocessing, "plasma_fraction", context="preprocessing config"
    )
    clip_raw = preprocessing.get("clip_range")
    if not isinstance(clip_raw, (list, tuple)) or len(clip_raw) != 2:
        raise ValueError("preprocessing config clip_range must contain two values")
    clip_range = (float(clip_raw[0]), float(clip_raw[1]))
    if not all(math.isfinite(value) for value in clip_range) or clip_range[0] >= clip_range[1]:
        raise ValueError("Frozen clip_range must contain increasing finite values")
    if sample_rate <= 0 or window_ms <= 0 or stride_ms <= 0:
        raise ValueError("Frozen sampling and window settings must be positive")
    if minimum_duration < 0:
        raise ValueError("Frozen minimum event duration must be non-negative")
    if not math.isclose(
        minimum_duration, post_minimum_duration, rel_tol=0.0, abs_tol=1e-15
    ):
        raise ValueError("Training and postprocessing minimum durations disagree")
    expected_postprocessing = {
        "threshold_comparison": ">=",
        "minimum_event_duration_s": minimum_duration,
        "maximum_gap_rule": "1.5_times_frozen_centre_step",
        "interval_endpoint_rule": "first_last_centre_plus_minus_half_step",
        "centre_step_source": "window_config.stride_ms",
    }
    if dict(postprocessing) != expected_postprocessing:
        raise ValueError("Unsupported frozen postprocessing contract")
    if not 0.0 < scale_percentile <= 100.0 or plasma_fraction <= 0.0:
        raise ValueError("Frozen preprocessing settings are invalid")
    return FrozenPredictConfig(
        threshold=threshold,
        sample_rate_hz=sample_rate,
        window_ms=window_ms,
        stride_ms=stride_ms,
        minimum_duration_s=minimum_duration,
        baseline_end_s=baseline_end,
        scale_percentile=scale_percentile,
        plasma_fraction=plasma_fraction,
        clip_range=clip_range,
        model_constructor_config=dict(constructor),
        feature_schema=dict(feature_schema),
        postprocessing_config=dict(postprocessing),
        score_calibration_slope=score_slope,
        score_calibration_intercept=score_intercept,
        score_calibration=dict(score_calibration),
    )


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        resolved = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid inference device {requested!r}") from exc
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA inference was requested but CUDA is unavailable")
    return resolved


def load_frozen_predictor(
    checkpoint_path: str | Path,
    report_path: str | Path,
    *,
    device: str = "auto",
) -> LoadedFrozenPredictor:
    """Load an exact bound pair without consulting labels, caches, or annotations."""

    artifacts = load_verified_checkpoint_report(
        checkpoint_path,
        report_path,
        expected_report_schema=TRAINING_REPORT_SCHEMA,
    )
    metadata = artifacts.checkpoint["metadata"]
    config = parse_frozen_predict_config(artifacts.report, metadata)
    source_verification = _source_verification(
        metadata, _current_source_hashes(Path(__file__).resolve().parent)
    )
    resolved = _resolve_device(device)
    try:
        model = SnakeCNNV3(**config.model_constructor_config)
    except TypeError as exc:
        raise ValueError("Unsupported frozen SnakeCNNV3 constructor config") from exc
    model.load_state_dict(artifacts.checkpoint["model_state"], strict=True)
    model.to(resolved).eval()
    return LoadedFrozenPredictor(
        model=model,
        config=config,
        artifacts=artifacts,
        source_verification=source_verification,
        requested_device=device,
        resolved_device=str(resolved),
    )


def numerical_input_sha256(time_s: np.ndarray, data: np.ndarray) -> str:
    """Hash normalized numerical arrays independent of HDF5 orientation/metadata."""

    digest = hashlib.sha256()
    for array in (np.asarray(time_s), np.asarray(data)):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def predict_probabilities_batched(
    model: torch.nn.Module,
    features: np.ndarray,
    *,
    batch_size: int,
    score_slope: float,
    score_intercept: float,
) -> np.ndarray:
    """Return deterministic ordered probabilities, including a valid empty result."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 4:
        raise ValueError("features must have shape (N, channels, time, chord)")
    calibrated_probabilities_from_logits(
        np.empty(0, dtype=np.float64),
        slope=score_slope,
        intercept=score_intercept,
    )
    if len(values) == 0:
        return np.empty(0, dtype=np.float64)
    device = next(model.parameters()).device
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size]).to(device)
            chunks.append(model(batch).detach().cpu().numpy())
    return calibrated_probabilities_from_logits(
        np.concatenate(chunks).reshape(-1),
        slope=score_slope,
        intercept=score_intercept,
    )


def candidate_intervals(
    centre_times_s: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
    stride_s: float,
    minimum_duration_s: float,
) -> list[dict[str, Any]]:
    """Threshold a probability timeline and retain auditable interval summaries."""

    times = np.asarray(centre_times_s, dtype=np.float64).reshape(-1)
    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if times.shape != values.shape or not np.all(np.isfinite(values)):
        raise ValueError("centre times and finite probabilities must align")
    intervals = intervals_from_centre_predictions(
        times,
        values >= threshold,
        centre_step_s=stride_s,
        min_duration_s=minimum_duration_s,
    )
    rows: list[dict[str, Any]] = []
    half_step = 0.5 * stride_s
    for index, (start, end) in enumerate(intervals):
        selected = (times >= start - half_step) & (times <= end + half_step)
        selected &= values >= threshold
        candidate_values = values[selected]
        rows.append(
            {
                "candidate_index": index,
                "start_time_s": float(start),
                "end_time_s": float(end),
                "duration_ms": 1e3 * float(end - start),
                "positive_centres": int(selected.sum()),
                "probability_min": float(candidate_values.min()),
                "probability_mean": float(candidate_values.mean()),
                "probability_max": float(candidate_values.max()),
            }
        )
    return rows


def _probability_summary(probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    if len(probabilities) == 0:
        return {
            "count": 0,
            "above_threshold_count": 0,
            "minimum": None,
            "mean": None,
            "median": None,
            "maximum": None,
        }
    return {
        "count": int(len(probabilities)),
        "above_threshold_count": int(np.sum(probabilities >= threshold)),
        "minimum": float(np.min(probabilities)),
        "mean": float(np.mean(probabilities)),
        "median": float(np.median(probabilities)),
        "maximum": float(np.max(probabilities)),
    }


def _edge_coverage(
    time_s: np.ndarray, centre_times_s: np.ndarray, *, centre_step_s: float
) -> dict[str, Any]:
    shot_start, shot_end = float(time_s[0]), float(time_s[-1])
    if len(centre_times_s) == 0:
        return {
            "has_scored_centres": False,
            "shot_time_range_s": [shot_start, shot_end],
            "scored_centre_range_s": None,
            "scored_decision_support_range_s": None,
            "unscored_prefix_to_first_centre_ms": None,
            "unscored_suffix_from_last_centre_ms": None,
            "unscored_edge_intervals_s": [[shot_start, shot_end]],
            "warning": "The shot is shorter than one frozen model window; no centre was scored.",
        }
    first, last = float(centre_times_s[0]), float(centre_times_s[-1])
    half_step = 0.5 * centre_step_s
    support_start = max(shot_start, first - half_step)
    support_end = min(shot_end, last + half_step)
    edges = []
    if first > shot_start:
        edges.append([shot_start, first])
    if last < shot_end:
        edges.append([last, shot_end])
    return {
        "has_scored_centres": True,
        "shot_time_range_s": [shot_start, shot_end],
        "scored_centre_range_s": [first, last],
        "scored_decision_support_range_s": [support_start, support_end],
        "unscored_prefix_to_first_centre_ms": 1e3 * (first - shot_start),
        "unscored_suffix_from_last_centre_ms": 1e3 * (shot_end - last),
        "unscored_edge_intervals_s": edges,
        "warning": (
            "No centre probability exists near either record edge because a complete "
            "frozen model window is required (approximately half a window per edge)."
        ),
    }


def _hdf_orientation(path: Path) -> tuple[str, list[int], list[int]]:
    import h5py

    with h5py.File(path, "r") as handle:
        if "time" not in handle or "data" not in handle:
            raise KeyError(f"{path} must contain 'time' and 'data' datasets")
        time_shape = tuple(handle["time"].shape)
        data_shape = tuple(handle["data"].shape)
    if len(time_shape) != 1 or len(data_shape) != 2:
        raise ValueError("HDF5 time/data datasets must be one- and two-dimensional")
    n_time = time_shape[0]
    time_major = data_shape == (n_time, 11)
    chord_major = data_shape == (11, n_time)
    if time_major and chord_major:
        raise ValueError("Ambiguous 11x11 FIR orientation is not accepted")
    if not (time_major or chord_major):
        raise ValueError(
            f"FIR data must have shape ({n_time}, 11) or (11, {n_time}), got {data_shape}"
        )
    return (
        "time_by_chord" if time_major else "chord_by_time",
        list(time_shape),
        list(data_shape),
    )


def _current_source_hashes(root: Path) -> dict[str, str]:
    missing = [name for name in INFERENCE_SOURCE_NAMES if not (root / name).is_file()]
    if missing:
        raise ValueError(
            "Frozen inference source files are missing: " + ", ".join(missing)
        )
    return {name: sha256_file(root / name) for name in INFERENCE_SOURCE_NAMES}


def _source_verification(
    metadata: Mapping[str, Any], current: Mapping[str, str]
) -> dict[str, Any]:
    provenance = metadata.get("source_provenance")
    recorded = (
        provenance.get("source_sha256", {})
        if isinstance(provenance, Mapping)
        else {}
    )
    if not isinstance(recorded, Mapping):
        raise ValueError("Checkpoint source provenance is malformed")
    comparison: dict[str, Any] = {}
    mismatches: list[str] = []
    unrecorded: list[str] = []
    for name, current_hash in current.items():
        recorded_hash = recorded.get(name)
        matches = None if recorded_hash is None else recorded_hash == current_hash
        comparison[name] = {
            "recorded_sha256": recorded_hash,
            "current_sha256": current_hash,
            "matches_frozen_source": matches,
        }
        if matches is False:
            mismatches.append(name)
        elif matches is None:
            unrecorded.append(name)
    if mismatches or unrecorded:
        details = []
        if mismatches:
            details.append("changed=" + ",".join(sorted(mismatches)))
        if unrecorded:
            details.append("unrecorded=" + ",".join(sorted(unrecorded)))
        raise ValueError(
            "Current inference source is not the complete frozen checkpoint source: "
            + "; ".join(details)
        )
    return {
        "strict_recorded_hashes_verified": True,
        "files": comparison,
        "unrecorded_current_sources": [],
    }


def _atomic_json(payload: Mapping[str, Any], destination: Path) -> None:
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


def _atomic_probability_trace(
    destination: Path,
    shot_ids: Sequence[str],
    traces: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    arrays: dict[str, np.ndarray] = {
        "schema": np.asarray(PROBABILITY_TRACE_SCHEMA),
        "shot_ids": np.asarray(list(shot_ids), dtype=str),
    }
    keys: list[dict[str, str]] = []
    for index, (times, probabilities) in enumerate(traces):
        time_key = f"shot_{index:03d}_centre_times_s"
        probability_key = f"shot_{index:03d}_probabilities"
        arrays[time_key] = np.asarray(times, dtype=np.float64)
        arrays[probability_key] = np.asarray(probabilities, dtype=np.float64)
        keys.append(
            {
                "shot_id": str(shot_ids[index]),
                "centre_times_key": time_key,
                "probabilities_key": probability_key,
            }
        )
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "schema": PROBABILITY_TRACE_SCHEMA,
        "format": "npz",
        "path": str(destination),
        "sha256": sha256_file(destination),
        "arrays": keys,
    }


def _reject_frozen_overrides(overrides: Mapping[str, Any]) -> None:
    selected = sorted(name for name, value in overrides.items() if value is not None)
    if selected:
        raise ValueError(
            "Frozen inference does not permit threshold/window/duration overrides: "
            + ", ".join(selected)
        )


def predict_hdf5_files(
    input_paths: Sequence[str | Path],
    *,
    checkpoint_path: str | Path,
    report_path: str | Path,
    output_path: str | Path | None = None,
    probability_output_path: str | Path | None = None,
    device: str = "auto",
    batch_size: int = 256,
    threshold_override: float | None = None,
    sample_rate_hz_override: float | None = None,
    window_ms_override: float | None = None,
    stride_ms_override: float | None = None,
    minimum_duration_ms_override: float | None = None,
) -> dict[str, Any]:
    """Predict unseen HDF5 shots using only one bound checkpoint/report pair."""

    _reject_frozen_overrides(
        {
            "threshold": threshold_override,
            "sample_rate_hz": sample_rate_hz_override,
            "window_ms": window_ms_override,
            "stride_ms": stride_ms_override,
            "minimum_duration_ms": minimum_duration_ms_override,
        }
    )
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    inputs = [Path(path).resolve() for path in input_paths]
    if not inputs:
        raise ValueError("At least one HDF5 input is required")
    if len(set(inputs)) != len(inputs):
        raise ValueError("Duplicate HDF5 input paths are not allowed")
    input_shot_ids = [path.stem for path in inputs]
    if len(set(input_shot_ids)) != len(input_shot_ids):
        raise ValueError(
            "HDF5 input basenames must be unique so shot IDs and probability traces "
            "remain unambiguous"
        )
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    checkpoint_file = Path(checkpoint_path).resolve()
    report_file = Path(report_path).resolve()
    output_file = None if output_path is None else Path(output_path).resolve()
    probability_file = (
        None
        if probability_output_path is None
        else Path(probability_output_path).resolve()
    )
    protected = set(inputs) | {checkpoint_file, report_file}
    if output_file in protected or probability_file in protected:
        raise ValueError("Output paths may not overwrite input/model artifacts")
    if output_file is not None and output_file == probability_file:
        raise ValueError("JSON and probability outputs must be different files")

    loaded = load_frozen_predictor(
        checkpoint_file, report_file, device=device
    )
    config = loaded.config
    predictions: list[dict[str, Any]] = []
    traces: list[tuple[np.ndarray, np.ndarray]] = []
    shot_ids: list[str] = []
    for input_path in inputs:
        input_file_hash = sha256_file(input_path)
        orientation, time_shape, data_shape = _hdf_orientation(input_path)
        raw_time, raw_data = load_fir_hdf5(input_path)
        if not np.all(np.isfinite(raw_time)):
            raise ValueError(f"{input_path}: time contains NaN or infinity")
        if not np.all(np.isfinite(raw_data)):
            raise ValueError(f"{input_path}: FIR data contain NaN or infinity")
        time_s, data, effective_rate = resample_fir(
            raw_time, raw_data, config.sample_rate_hz
        )
        relative_rate_error = abs(effective_rate - config.sample_rate_hz) / config.sample_rate_hz
        if relative_rate_error > 0.02:
            raise ValueError(
                f"{input_path}: effective sample rate {effective_rate:.6g} Hz is "
                f"incompatible with frozen {config.sample_rate_hz:.6g} Hz"
            )
        density, plasma_on, preprocessing = preprocess_fir_shot(
            time_s,
            data,
            baseline_end_s=config.baseline_end_s,
            scale_percentile=config.scale_percentile,
            plasma_fraction=config.plasma_fraction,
            clip_range=config.clip_range,
        )
        features, windows = build_inference_windows(
            density,
            time_s,
            window_ms=config.window_ms,
            stride_ms=config.stride_ms,
        )
        probabilities = predict_probabilities_batched(
            loaded.model,
            features,
            batch_size=batch_size,
            score_slope=config.score_calibration_slope,
            score_intercept=config.score_calibration_intercept,
        )
        candidates = candidate_intervals(
            windows.centre_times,
            probabilities,
            threshold=config.threshold,
            stride_s=config.stride_ms * 1e-3,
            minimum_duration_s=config.minimum_duration_s,
        )
        if sha256_file(input_path) != input_file_hash:
            raise ValueError(f"{input_path}: input file changed during inference")
        centre_plasma = plasma_on[windows.centre_indices]
        actual_stride_samples = (
            None
            if len(windows.start_indices) < 2
            else int(np.median(np.diff(windows.start_indices)))
        )
        actual_centre_step_s = (
            None
            if len(windows.centre_times) < 2
            else float(np.median(np.diff(windows.centre_times)))
        )
        shot_id = input_path.stem
        shot_ids.append(shot_id)
        traces.append((windows.centre_times.copy(), probabilities.copy()))
        predictions.append(
            {
                "shot_id": shot_id,
                "input_path": str(input_path),
                "input_file_sha256": input_file_hash,
                "input_numerical_sha256": numerical_input_sha256(raw_time, raw_data),
                "hdf5_orientation": orientation,
                "hdf5_time_shape": time_shape,
                "hdf5_data_shape": data_shape,
                "normalized_data_shape": list(raw_data.shape),
                "raw_samples": int(len(raw_time)),
                "resampled_samples": int(len(time_s)),
                "effective_sample_rate_hz": float(effective_rate),
                "preprocessing_fitted_values": {
                    "baseline": preprocessing.baseline.tolist(),
                    "density_scale": float(preprocessing.density_scale),
                    "plasma_threshold_fraction": float(
                        preprocessing.plasma_threshold
                    ),
                },
                "inference_windows": int(len(probabilities)),
                "model_window_samples": int(features.shape[2]),
                "stride_samples": actual_stride_samples,
                "nominal_frozen_centre_step_s": config.stride_ms * 1e-3,
                "actual_median_centre_step_s": actual_centre_step_s,
                "plasma_on_centres": int(centre_plasma.sum()),
                "probability_summary": _probability_summary(
                    probabilities, config.threshold
                ),
                "candidate_count": len(candidates),
                "candidate_intervals": candidates,
                "prediction_status": (
                    "scored" if len(probabilities) else "insufficient_duration"
                ),
                "edge_coverage": _edge_coverage(
                    time_s,
                    windows.centre_times,
                    centre_step_s=config.stride_ms * 1e-3,
                ),
            }
        )

    result: dict[str, Any] = {
        "schema": PREDICTION_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": SCIENTIFIC_CAVEAT,
        "frozen_config": {
            **asdict(config),
            "minimum_duration_ms": 1e3 * config.minimum_duration_s,
            "configuration_overrides_applied": False,
        },
        "artifact_provenance": {
            "checkpoint_path": str(checkpoint_file),
            "checkpoint_sha256": loaded.artifacts.checkpoint_sha256,
            "model_state_sha256": loaded.artifacts.model_state_sha256,
            "checkpoint_metadata_sha256": (
                loaded.artifacts.checkpoint_metadata_sha256
            ),
            "training_report_path": str(report_file),
            "training_report_sha256": loaded.artifacts.report_sha256,
            "artifact_binding_verified": True,
            "frozen_source_verification": loaded.source_verification,
            "training_source_provenance": loaded.artifacts.checkpoint[
                "metadata"
            ].get("source_provenance"),
        },
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "torch_version": str(torch.__version__),
            "requested_device": loaded.requested_device,
            "resolved_device": loaded.resolved_device,
            "batch_size": int(batch_size),
            "cuda_device_name": (
                torch.cuda.get_device_name(torch.device(loaded.resolved_device))
                if loaded.resolved_device.startswith("cuda")
                else None
            ),
        },
        "prediction_count": len(predictions),
        "predictions": predictions,
    }
    if probability_file is not None:
        result["probability_trace"] = _atomic_probability_trace(
            probability_file, shot_ids, traces
        )
    if output_file is not None:
        _atomic_json(result, output_file)
    return result


__all__ = (
    "FrozenPredictConfig",
    "LoadedFrozenPredictor",
    "PREDICTION_SCHEMA",
    "PROBABILITY_TRACE_SCHEMA",
    "SCIENTIFIC_CAVEAT",
    "candidate_intervals",
    "load_frozen_predictor",
    "numerical_input_sha256",
    "parse_frozen_predict_config",
    "predict_hdf5_files",
    "predict_probabilities_batched",
)
