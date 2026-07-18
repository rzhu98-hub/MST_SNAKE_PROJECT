"""Headless canonical-shot diagnostic for a frozen v3 model and report.

The figure keeps provenance visually explicit: green intervals are expert-backed
publication annotations, while orange intervals come from the Schmall-2025
paper-algorithm weak teacher and are not treated as ground truth.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from annotations import (
    DEFAULT_ANNOTATIONS_PATH,
    EventAnnotation,
    EventClass,
    load_annotations,
)
from cnn_v3 import SnakeCNNV3, build_inference_windows, preprocess_fir_shot
from paper_detector import load_fir_hdf5, resample_fir
from predict_v3 import load_frozen_predictor
from v3_pipeline import (
    TRAINING_REPORT_SCHEMA,
    WEAK_LABEL_SCHEMA,
    _default_paths,
    _file_sha256,
    _predict_probabilities,
    _sha256_arrays,
    load_weak_teacher_cache,
)


(
    DEFAULT_DATA_DIR,
    DEFAULT_WEAK_TEACHER_CACHE,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_REPORT_PATH,
) = _default_paths()
DEFAULT_OUTPUT_PATH = DEFAULT_REPORT_PATH.parent / "canonical_shot_diagnostic.png"

EXPERT_COLOR = "#2b8c59"
WEAK_COLOR = "#e67e22"
MODEL_COLOR = "#225ea8"


@dataclass(frozen=True, slots=True)
class FrozenInferenceConfig:
    """Inference settings cross-checked between report and checkpoint."""

    shot_id: str
    threshold: float
    sample_rate_hz: float
    window_ms: float
    stride_ms: float
    minimum_event_duration_s: float
    baseline_end_s: float
    scale_percentile: float
    plasma_fraction: float
    clip_range: tuple[float, float]
    score_calibration_slope: float
    score_calibration_intercept: float
    canonical_annotations_sha256: str
    canonical_fir_numerical_sha256: str

    @property
    def score_calibration(self) -> dict[str, float]:
        """JSON-ready frozen calibration parameters for downstream reports."""

        return {
            "slope": self.score_calibration_slope,
            "intercept": self.score_calibration_intercept,
        }


@dataclass(frozen=True, slots=True)
class WeakTeacherInterval:
    """One auditable interval from the paper-algorithm weak teacher."""

    start_s: float
    end_s: float
    frequency_hz: float | None = None
    quality_score: float | None = None


@dataclass(slots=True)
class LoadedV3:
    """Frozen model plus the provenance required for diagnostic inference."""

    model: SnakeCNNV3 = field(repr=False)
    config: FrozenInferenceConfig
    report: dict[str, Any] = field(repr=False)
    checkpoint_metadata: dict[str, Any] = field(repr=False)
    artifact_binding: dict[str, Any] = field(repr=False)


def _finite_number(mapping: Mapping[str, Any], key: str, *, context: str) -> float:
    if key not in mapping:
        raise ValueError(f"{context} is missing {key!r}")
    try:
        value = float(mapping[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}.{key} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{context}.{key} must be finite")
    return value


def _same_number(first: float, second: float) -> bool:
    return math.isclose(first, second, rel_tol=0.0, abs_tol=1.0e-12)


def parse_frozen_inference_config(
    report: Mapping[str, Any], checkpoint_metadata: Mapping[str, Any]
) -> FrozenInferenceConfig:
    """Validate and extract settings that must remain frozen at inference.

    A diagnostic must not quietly substitute a new candidate-score threshold,
    resampling rate, window definition, or preprocessing recipe.
    """

    if report.get("schema") != TRAINING_REPORT_SCHEMA:
        raise ValueError(
            f"Unsupported training report schema {report.get('schema')!r}; "
            f"expected {TRAINING_REPORT_SCHEMA!r}"
        )
    if checkpoint_metadata.get("schema_version") != 2:
        raise ValueError("Unsupported or missing v3 checkpoint metadata schema_version")
    if checkpoint_metadata.get("model_class") != "SnakeCNNV3":
        raise ValueError("Checkpoint metadata does not describe SnakeCNNV3")
    report_model = report.get("model")
    if not isinstance(report_model, Mapping) or report_model.get("class") != "SnakeCNNV3":
        raise ValueError("Training report does not describe SnakeCNNV3")

    threshold = _finite_number(report, "decision_threshold", context="report")
    checkpoint_threshold = _finite_number(
        checkpoint_metadata, "decision_threshold", context="checkpoint.metadata"
    )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Frozen decision threshold must lie in [0, 1]")
    if not _same_number(threshold, checkpoint_threshold):
        raise ValueError(
            "Report and checkpoint decision thresholds disagree; refusing to plot"
        )

    reference_provenance = checkpoint_metadata.get("reference_provenance")
    if not isinstance(reference_provenance, Mapping):
        raise ValueError("Checkpoint metadata lacks reference_provenance")
    anchor = reference_provenance.get("publication_anchor")
    if not isinstance(anchor, Mapping):
        raise ValueError("Checkpoint reference provenance lacks publication anchor")
    shot_id = str(anchor.get("shot_id", ""))
    canonical_fir_hash = str(anchor.get("fir_numerical_sha256", ""))
    annotations_hash = str(
        reference_provenance.get("canonical_annotations_sha256", "")
    )
    if not shot_id or len(annotations_hash) != 64 or len(canonical_fir_hash) != 64:
        raise ValueError("Checkpoint publication/annotation identity is malformed")

    publication = report.get("publication_positive_evaluation")
    if not isinstance(publication, Mapping):
        raise ValueError("Training report lacks publication_positive_evaluation")
    if str(publication.get("shot_id", "")) != shot_id:
        raise ValueError("Publication evaluation disagrees with checkpoint anchor")
    publication_threshold = _finite_number(
        publication, "decision_threshold", context="publication_positive_evaluation"
    )
    if not _same_number(threshold, publication_threshold):
        raise ValueError("Publication evaluation used a different decision threshold")

    report_window = report.get("window_config")
    checkpoint_window = checkpoint_metadata.get("window_config")
    if not isinstance(report_window, Mapping) or not isinstance(
        checkpoint_window, Mapping
    ):
        raise ValueError("Report and checkpoint must both contain window_config")
    window_values: dict[str, float] = {}
    for key in ("sample_rate_hz", "window_ms", "stride_ms"):
        report_value = _finite_number(report_window, key, context="report.window_config")
        checkpoint_value = _finite_number(
            checkpoint_window, key, context="checkpoint.metadata.window_config"
        )
        if not _same_number(report_value, checkpoint_value):
            raise ValueError(f"Report and checkpoint window setting {key!r} disagree")
        if report_value <= 0:
            raise ValueError(f"Frozen window setting {key!r} must be positive")
        window_values[key] = report_value

    preprocessing = checkpoint_metadata.get("preprocessing_config")
    if not isinstance(preprocessing, Mapping):
        raise ValueError("Checkpoint metadata lacks preprocessing_config")
    baseline_end_s = _finite_number(
        preprocessing, "baseline_end_s", context="checkpoint.preprocessing_config"
    )
    scale_percentile = _finite_number(
        preprocessing, "scale_percentile", context="checkpoint.preprocessing_config"
    )
    plasma_fraction = _finite_number(
        preprocessing, "plasma_fraction", context="checkpoint.preprocessing_config"
    )
    clip_raw = preprocessing.get("clip_range")
    if not isinstance(clip_raw, (list, tuple)) or len(clip_raw) != 2:
        raise ValueError("checkpoint.preprocessing_config.clip_range must have two values")
    clip_range = (float(clip_raw[0]), float(clip_raw[1]))
    if not all(math.isfinite(value) for value in clip_range) or clip_range[0] >= clip_range[1]:
        raise ValueError("Frozen clip_range must contain two increasing finite values")
    if not 0.0 < scale_percentile <= 100.0:
        raise ValueError("Frozen scale_percentile must lie in (0, 100]")
    if plasma_fraction <= 0.0:
        raise ValueError("Frozen plasma_fraction must be positive")
    score_calibration = checkpoint_metadata.get("score_calibration")
    if not isinstance(score_calibration, Mapping):
        raise ValueError("Checkpoint metadata lacks score_calibration")
    if score_calibration.get("method") != "platt_sigmoid_v1":
        raise ValueError("Unsupported frozen score calibration")
    score_slope = _finite_number(
        score_calibration, "slope", context="checkpoint.score_calibration"
    )
    score_intercept = _finite_number(
        score_calibration, "intercept", context="checkpoint.score_calibration"
    )
    if score_slope <= 0.0:
        raise ValueError("Frozen score-calibration slope must be positive")

    report_postprocessing = report.get("postprocessing_config")
    checkpoint_postprocessing = checkpoint_metadata.get("postprocessing_config")
    if not isinstance(report_postprocessing, Mapping) or not isinstance(
        checkpoint_postprocessing, Mapping
    ):
        raise ValueError("Report and checkpoint must both contain postprocessing_config")
    report_minimum_duration = _finite_number(
        report_postprocessing,
        "minimum_event_duration_s",
        context="report.postprocessing_config",
    )
    checkpoint_minimum_duration = _finite_number(
        checkpoint_postprocessing,
        "minimum_event_duration_s",
        context="checkpoint.metadata.postprocessing_config",
    )
    if report_minimum_duration < 0.0:
        raise ValueError("Frozen minimum event duration must be non-negative")
    if not _same_number(report_minimum_duration, checkpoint_minimum_duration):
        raise ValueError("Report and checkpoint minimum event durations disagree")

    return FrozenInferenceConfig(
        shot_id=shot_id,
        threshold=threshold,
        sample_rate_hz=window_values["sample_rate_hz"],
        window_ms=window_values["window_ms"],
        stride_ms=window_values["stride_ms"],
        minimum_event_duration_s=report_minimum_duration,
        baseline_end_s=baseline_end_s,
        scale_percentile=scale_percentile,
        plasma_fraction=plasma_fraction,
        clip_range=clip_range,
        score_calibration_slope=score_slope,
        score_calibration_intercept=score_intercept,
        canonical_annotations_sha256=annotations_hash,
        canonical_fir_numerical_sha256=canonical_fir_hash,
    )


def weak_teacher_intervals_for_shot(
    payload: Mapping[str, Any], shot_id: str
) -> tuple[WeakTeacherInterval, ...]:
    """Extract sorted paper weak-teacher intervals for one shot."""

    if payload.get("schema") != WEAK_LABEL_SCHEMA:
        raise ValueError("Payload is not a v3 weak-teacher cache")
    records = payload.get("shots")
    if not isinstance(records, list):
        raise ValueError("Weak-teacher payload lacks a shots list")
    matching = [record for record in records if str(record.get("shot_id")) == shot_id]
    if len(matching) != 1:
        raise ValueError(
            f"Expected exactly one weak-teacher record for {shot_id}; found {len(matching)}"
        )

    intervals: list[WeakTeacherInterval] = []
    previous_start = -math.inf
    for event in matching[0].get("events", []):
        start_s = _finite_number(event, "start_time_s", context=f"weak event {shot_id}")
        end_s = _finite_number(event, "end_time_s", context=f"weak event {shot_id}")
        if end_s <= start_s:
            raise ValueError(f"Invalid weak-teacher interval for {shot_id}")
        if start_s < previous_start:
            raise ValueError(f"Weak-teacher intervals are unsorted for {shot_id}")
        previous_start = start_s
        frequency = event.get("frequency_hz")
        quality = event.get("quality_score")
        intervals.append(
            WeakTeacherInterval(
                start_s=start_s,
                end_s=end_s,
                frequency_hz=None if frequency is None else float(frequency),
                quality_score=None if quality is None else float(quality),
            )
        )
    return tuple(intervals)


def intervals_to_ms_bars(
    intervals_s: Iterable[tuple[float, float]],
    *,
    visible_start_s: float,
    visible_end_s: float,
) -> tuple[tuple[float, float], ...]:
    """Clip second-based intervals and return Matplotlib millisecond bars."""

    if not (
        math.isfinite(visible_start_s)
        and math.isfinite(visible_end_s)
        and visible_start_s < visible_end_s
    ):
        raise ValueError("Visible time range must be finite and increasing")
    bars: list[tuple[float, float]] = []
    for start_s, end_s in intervals_s:
        if not (math.isfinite(start_s) and math.isfinite(end_s) and start_s < end_s):
            raise ValueError("Intervals must contain increasing finite endpoints")
        clipped_start = max(start_s, visible_start_s)
        clipped_end = min(end_s, visible_end_s)
        if clipped_start < clipped_end:
            bars.append((1e3 * clipped_start, 1e3 * (clipped_end - clipped_start)))
    return tuple(bars)


def _publication_intervals(
    annotations: Sequence[EventAnnotation], shot_id: str
) -> tuple[EventAnnotation, ...]:
    events = tuple(
        event
        for event in annotations
        if event.shot_id == shot_id and event.event_class is EventClass.SNAKE
    )
    if not events:
        raise ValueError(f"No expert/publication snake interval exists for {shot_id}")
    return events


def load_v3_checkpoint_report(
    *,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    device: str = "auto",
) -> LoadedV3:
    """Load a v3 checkpoint/report pair and verify frozen inference settings."""

    frozen = load_frozen_predictor(
        checkpoint_path, report_path, device=device
    )
    artifacts = frozen.artifacts
    checkpoint = artifacts.checkpoint
    report = artifacts.report
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("V3 checkpoint lacks metadata")
    config = parse_frozen_inference_config(report, metadata)

    return LoadedV3(
        model=frozen.model,
        config=config,
        report=report,
        checkpoint_metadata=metadata,
        artifact_binding={
            "checkpoint_sha256": artifacts.checkpoint_sha256,
            "report_sha256": artifacts.report_sha256,
            "model_state_sha256": artifacts.model_state_sha256,
            "checkpoint_metadata_sha256": artifacts.checkpoint_metadata_sha256,
            "frozen_source_verification": frozen.source_verification,
        },
    )


def _add_provenance_spans(
    axis: plt.Axes,
    expert_intervals: Sequence[EventAnnotation],
    weak_intervals: Sequence[WeakTeacherInterval],
) -> None:
    for event in weak_intervals:
        axis.axvspan(
            1e3 * event.start_s,
            1e3 * event.end_s,
            facecolor=WEAK_COLOR,
            edgecolor=WEAK_COLOR,
            alpha=0.08,
            hatch="//",
            linewidth=0.0,
            zorder=0,
        )
    for event in expert_intervals:
        axis.axvspan(
            1e3 * event.start_s,
            1e3 * event.end_s,
            color=EXPERT_COLOR,
            alpha=0.16,
            linewidth=0.0,
            zorder=0,
        )


def _robust_limits(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [1.0, 99.0])
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Cannot plot non-finite FIR values")
    if high <= low:
        padding = max(1.0e-6, abs(float(low)) * 0.01)
        return float(low - padding), float(high + padding)
    return float(low), float(high)


def create_canonical_shot_diagnostic(
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    weak_teacher_cache: str | Path = DEFAULT_WEAK_TEACHER_CACHE,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    shot_id: str | None = None,
    device: str = "auto",
    batch_size: int = 256,
    dpi: int = 180,
) -> Path:
    """Run frozen v3 inference and save the canonical diagnostic PNG."""

    if batch_size < 1 or dpi < 72:
        raise ValueError("batch_size must be positive and dpi must be at least 72")
    loaded = load_v3_checkpoint_report(
        checkpoint_path=checkpoint_path, report_path=report_path, device=device
    )
    config = loaded.config
    selected_shot = config.shot_id if shot_id is None else shot_id

    if _file_sha256(DEFAULT_ANNOTATIONS_PATH.resolve()) != config.canonical_annotations_sha256:
        raise ValueError("Canonical annotations changed since checkpoint freezing")
    annotations = load_annotations()
    expert_intervals = _publication_intervals(annotations, selected_shot)
    weak_payload = load_weak_teacher_cache(weak_teacher_cache)
    weak_intervals = weak_teacher_intervals_for_shot(weak_payload, selected_shot)

    expected_cache_hash = loaded.checkpoint_metadata["preprocessing_config"].get(
        "weak_teacher_cache_sha256"
    )
    if expected_cache_hash is not None:
        actual_cache_hash = _file_sha256(Path(weak_teacher_cache))
        if actual_cache_hash != expected_cache_hash:
            raise ValueError(
                "Weak-teacher cache hash differs from checkpoint provenance"
            )

    shot_path = Path(data_dir) / f"{selected_shot}.hdf5"
    raw_time_s, raw_data = load_fir_hdf5(shot_path)
    matching_records = [
        record
        for record in weak_payload["shots"]
        if str(record.get("shot_id")) == selected_shot
    ]
    if len(matching_records) != 1:
        raise ValueError("Weak-teacher cache lacks one canonical-shot record")
    canonical_fir_hash = _sha256_arrays(raw_time_s, raw_data)
    if canonical_fir_hash != matching_records[0].get("content_sha256"):
        raise ValueError("Canonical FIR numerical content changed since cache freezing")
    if canonical_fir_hash != config.canonical_fir_numerical_sha256:
        raise ValueError("Canonical FIR numerical content disagrees with the checkpoint")
    time_s, data_resampled, _ = resample_fir(
        raw_time_s, raw_data, config.sample_rate_hz
    )
    density_relative, _, _ = preprocess_fir_shot(
        time_s,
        data_resampled,
        baseline_end_s=config.baseline_end_s,
        scale_percentile=config.scale_percentile,
        plasma_fraction=config.plasma_fraction,
        clip_range=config.clip_range,
    )
    features, window_metadata = build_inference_windows(
        density_relative,
        time_s,
        window_ms=config.window_ms,
        stride_ms=config.stride_ms,
    )
    if not len(features):
        raise ValueError(f"No inference windows could be built for {selected_shot}")
    probabilities = _predict_probabilities(
        loaded.model,
        features,
        batch_size=batch_size,
        score_slope=config.score_calibration_slope,
        score_intercept=config.score_calibration_intercept,
    )

    output = Path(output_path)
    if output.suffix.lower() != ".png":
        raise ValueError("output_path must end in .png")
    output.parent.mkdir(parents=True, exist_ok=True)

    time_ms = 1e3 * time_s
    centre_ms = 1e3 * window_metadata.centre_times
    extent = [float(time_ms[0]), float(time_ms[-1]), -0.5, 10.5]
    raw_vmin, raw_vmax = _robust_limits(data_resampled)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(15, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 2.2, 1.25, 0.55]},
        constrained_layout=True,
    )
    raw_axis, processed_axis, probability_axis, provenance_axis = axes
    try:
        raw_image = raw_axis.imshow(
            data_resampled.T,
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="viridis",
            vmin=raw_vmin,
            vmax=raw_vmax,
            interpolation="nearest",
        )
        fig.colorbar(raw_image, ax=raw_axis, pad=0.01, label="raw density [input units]")
        raw_axis.set_ylabel("FIR chord")
        raw_axis.set_yticks(range(11))
        raw_axis.set_title("Raw 11-chord FIR density (resampled only)", loc="left")

        processed_image = processed_axis.imshow(
            density_relative.T,
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="magma",
            vmin=config.clip_range[0],
            vmax=config.clip_range[1],
            interpolation="nearest",
        )
        fig.colorbar(
            processed_image,
            ax=processed_axis,
            pad=0.01,
            label="baseline-subtracted / robust shot scale",
        )
        processed_axis.set_ylabel("FIR chord")
        processed_axis.set_yticks(range(11))
        processed_axis.set_title(
            "CNN preprocessing (one shared shot scale; chord amplitudes preserved)",
            loc="left",
        )

        probability_axis.plot(
            centre_ms,
            probabilities,
            color=MODEL_COLOR,
            linewidth=1.4,
            label="v3 weak-teacher-calibrated candidate score",
        )
        probability_axis.axhline(
            config.threshold,
            color="#222222",
            linestyle="--",
            linewidth=1.1,
            label=f"frozen calibration threshold = {config.threshold:.4f}",
        )
        probability_axis.fill_between(
            centre_ms,
            config.threshold,
            probabilities,
            where=probabilities >= config.threshold,
            color=MODEL_COLOR,
            alpha=0.16,
            interpolate=True,
            label="model-positive centres",
        )
        probability_axis.set_ylim(-0.03, 1.03)
        probability_axis.set_ylabel("candidate score")
        probability_axis.grid(axis="y", alpha=0.2)
        probability_axis.set_title(
            "Frozen candidate score (not P(physical snake)); outside expert interval remains unannotated",
            loc="left",
        )

        for axis in (raw_axis, processed_axis, probability_axis):
            _add_provenance_spans(axis, expert_intervals, weak_intervals)

        weak_bars = intervals_to_ms_bars(
            ((event.start_s, event.end_s) for event in weak_intervals),
            visible_start_s=float(time_s[0]),
            visible_end_s=float(time_s[-1]),
        )
        expert_bars = intervals_to_ms_bars(
            ((event.start_s, event.end_s) for event in expert_intervals),
            visible_start_s=float(time_s[0]),
            visible_end_s=float(time_s[-1]),
        )
        if weak_bars:
            provenance_axis.broken_barh(
                weak_bars,
                (0.08, 0.30),
                facecolors=WEAK_COLOR,
                edgecolors="#9c4d09",
                hatch="//",
                linewidth=0.8,
            )
        if expert_bars:
            provenance_axis.broken_barh(
                expert_bars,
                (0.62, 0.30),
                facecolors=EXPERT_COLOR,
                edgecolors="#145a32",
                linewidth=0.8,
            )
        provenance_axis.set_ylim(0.0, 1.0)
        provenance_axis.set_yticks([0.23, 0.77])
        provenance_axis.set_yticklabels(
            ["Paper weak teacher\n(not truth)", "Publication expert\npositive interval"]
        )
        provenance_axis.set_xlabel(
            "Time [ms] | Orange weak-teacher intervals are algorithmic evidence, "
            "not expert truth; unannotated time is not an expert negative.",
            fontsize=9,
            labelpad=8,
        )
        provenance_axis.grid(axis="x", alpha=0.15)

        provenance_handles = [
            Patch(
                facecolor=EXPERT_COLOR,
                alpha=0.65,
                label="EXPERT/PUBLICATION: "
                + "; ".join(sorted({event.source for event in expert_intervals})),
            ),
            Patch(
                facecolor=WEAK_COLOR,
                alpha=0.45,
                hatch="//",
                label="WEAK TEACHER: Schmall-2025 contour algorithm (not truth)",
            ),
        ]
        handles, labels = probability_axis.get_legend_handles_labels()
        probability_axis.legend(
            handles + provenance_handles,
            labels + [handle.get_label() for handle in provenance_handles],
            loc="upper right",
            fontsize=8,
            framealpha=0.95,
        )

        provenance_axis.set_xlim(float(time_ms[0]), float(time_ms[-1]))
        fig.suptitle(
            f"{selected_shot} — canonical v3 diagnostic | "
            f"frozen threshold {config.threshold:.4f}",
            fontsize=14,
            fontweight="bold",
        )
        fig.savefig(
            output,
            dpi=dpi,
            bbox_inches="tight",
            metadata={
                "Title": f"{selected_shot} v3 canonical diagnostic",
                "Description": (
                    "Frozen v3 inference with publication and paper weak-teacher "
                    "interval provenance shown separately."
                ),
            },
        )
    finally:
        plt.close(fig)

    return output.resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--weak-teacher-cache", type=Path, default=DEFAULT_WEAK_TEACHER_CACHE
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--shot-id", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dpi", type=int, default=180)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = create_canonical_shot_diagnostic(
        data_dir=args.data_dir,
        weak_teacher_cache=args.weak_teacher_cache,
        checkpoint_path=args.checkpoint,
        report_path=args.report,
        output_path=args.output,
        shot_id=args.shot_id,
        device=args.device,
        batch_size=args.batch_size,
        dpi=args.dpi,
    )
    print(f"Saved canonical v3 diagnostic: {output}")
    return 0


__all__ = (
    "DEFAULT_CHECKPOINT_PATH",
    "DEFAULT_DATA_DIR",
    "DEFAULT_OUTPUT_PATH",
    "DEFAULT_REPORT_PATH",
    "DEFAULT_WEAK_TEACHER_CACHE",
    "FrozenInferenceConfig",
    "LoadedV3",
    "WeakTeacherInterval",
    "create_canonical_shot_diagnostic",
    "intervals_to_ms_bars",
    "load_v3_checkpoint_report",
    "parse_frozen_inference_config",
    "weak_teacher_intervals_for_shot",
)


if __name__ == "__main__":
    raise SystemExit(main())
