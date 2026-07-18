"""Physics-controlled stress tests for the MST density-snake pipeline.

Synthetic truth is useful for checking software and failure modes, but it is not
experimental ground truth.  The generator below deliberately stays simple: it
creates a calibrated radial equilibrium profile plus an optional localized density
peak whose major-radius centre rotates sinusoidally.  Negative controls include
common-mode oscillation, radial breathing, and crash-like profile relaxation.

The benchmark reports the paper detector and frozen CNN separately.  It must never
be mixed into the expert annotation table or quoted as real-shot accuracy.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from artifact_binding_v3 import sha256_file, validate_artifact_output_paths
from cnn_v3 import build_inference_windows, preprocess_fir_shot
from paper_detector import (
    DEFAULT_CHORD_RADII_M,
    DetectorConfig,
    detect_density_snakes,
    resample_fir,
)
from predict_v3 import predict_probabilities_batched
from training_v3 import interval_iou, intervals_from_centre_predictions
from v3_pipeline import _atomic_json_dump
from visualize_v3 import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_REPORT_PATH,
    load_v3_checkpoint_report,
)


SYNTHETIC_SCHEMA = "mst-snake-synthetic-stress-v1/2"
SYNTHETIC_SOURCE_INPUTS = (
    "artifact_binding_v3.py",
    "cnn_v3.py",
    "paper_detector.py",
    "predict_v3.py",
    "synthetic_benchmark.py",
    "training_v3.py",
    "v3_pipeline.py",
    "visualize_v3.py",
)
PRIMARY_EVENT_IOU_THRESHOLD = 0.5
EVENT_IOU_THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
POSITIVE_SCENARIOS = {
    "snake_clean",
    "snake_short",
    "snake_survives_crash",
    "snake_terminated_by_crash",
    "snake_weak",
}
NEGATIVE_SCENARIOS = {
    "quiet",
    "common_mode_oscillation",
    "out_of_band_moving_peak",
    "radial_breathing",
    "crash_only",
}
AMBIGUOUS_SCENARIOS = {"phase_gradient_wave"}
ALL_SCENARIOS = tuple(
    sorted(POSITIVE_SCENARIOS | NEGATIVE_SCENARIOS | AMBIGUOUS_SCENARIOS)
)


@dataclass(frozen=True, slots=True)
class SyntheticTruth:
    scenario: str
    has_snake: bool | None
    event_start_s: float | None
    event_end_s: float | None
    frequency_hz: float | None
    mean_frequency_hz: float | None
    chirp_hz_per_s: float | None
    radial_amplitude_m: float | None
    peak_width_m: float | None
    crash_times_s: tuple[float, ...]
    survives_crash: bool | None

    @property
    def event_interval(self) -> tuple[float, float] | None:
        if self.event_start_s is None or self.event_end_s is None:
            return None
        return (self.event_start_s, self.event_end_s)


@dataclass(frozen=True, slots=True)
class SyntheticCase:
    time_s: np.ndarray
    density: np.ndarray
    truth: SyntheticTruth
    seed: int


def _smooth_step(values: np.ndarray, centre: float, width: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(values - centre) / width))


def generate_synthetic_case(
    scenario: str,
    *,
    seed: int,
    sample_rate_hz: float = 50_000.0,
    duration_s: float = 0.050,
) -> SyntheticCase:
    """Generate one controlled 11-chord FIR surrogate with known event truth."""

    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"Unknown synthetic scenario {scenario!r}")
    if sample_rate_hz < 20_000.0 or duration_s < 0.025:
        raise ValueError("Synthetic cases require >=20 kHz and >=25 ms")

    rng = np.random.default_rng(int(seed))
    time_s = np.arange(-0.005, duration_s - 0.005, 1.0 / sample_rate_hz)
    radii = np.asarray(DEFAULT_CHORD_RADII_M, dtype=np.float64)
    major_radius = 1.5
    radial = radii - major_radius
    plasma_envelope = _smooth_step(time_s, 0.0, 0.00020) * (
        1.0 - _smooth_step(time_s, duration_s - 0.012, 0.00035)
    )

    # A broad equilibrium profile with small, fixed calibration differences.
    equilibrium = 0.10 + 0.42 * np.exp(-0.5 * (radial / 0.30) ** 2)
    chord_gain = rng.normal(1.0, 0.015, len(radii))
    density = plasma_envelope[:, None] * equilibrium[None, :] * chord_gain[None, :]
    noise_std = 0.010 if scenario == "snake_weak" else 0.0045
    density += rng.normal(0.0, noise_std, density.shape)

    has_snake = (
        True
        if scenario in POSITIVE_SCENARIOS
        else False
        if scenario in NEGATIVE_SCENARIOS
        else None
    )
    event_start = 0.012 if has_snake is True else None
    event_end = 0.026 if has_snake is True else None
    crash_times: tuple[float, ...] = ()
    survives: bool | None = None
    frequency = (
        float(rng.uniform(1_200.0, 1_900.0)) if has_snake is True else None
    )
    chirp = (
        float(rng.uniform(-12_000.0, 12_000.0)) if has_snake is True else None
    )
    amplitude = (
        float(rng.uniform(0.055, 0.105)) if has_snake is True else None
    )
    peak_width = (
        float(rng.uniform(0.11, 0.18)) if has_snake is True else None
    )

    if scenario == "snake_terminated_by_crash":
        crash_times = (0.020,)
        event_end = crash_times[0]
        survives = False
    elif scenario == "snake_survives_crash":
        crash_times = (0.019, 0.024)
        event_end = 0.030
        survives = True
    elif scenario == "crash_only":
        crash_times = (0.019, 0.026)
    elif scenario == "snake_short":
        event_start = 0.016
        event_end = 0.0175
    elif scenario == "snake_weak":
        event_start = 0.013
        event_end = 0.022
        amplitude = float(rng.uniform(0.025, 0.055))
        peak_width = float(rng.uniform(0.10, 0.16))

    if has_snake is True:
        assert event_start is not None and event_end is not None
        assert frequency is not None and chirp is not None
        assert amplitude is not None and peak_width is not None
        active = (time_s >= event_start) & (time_s < event_end)
        tau = time_s - event_start
        phase = 2.0 * np.pi * (frequency * tau + 0.5 * chirp * tau**2)
        centre = major_radius + amplitude * np.sin(phase)
        sigma = peak_width / 2.355
        peak_strength = np.full(
            len(time_s), 0.18 if scenario == "snake_weak" else 0.34,
            dtype=np.float64,
        )
        if scenario == "snake_survives_crash":
            # Each crash changes size/frequency in the real paper.  This surrogate
            # captures a recoverable contrast reduction without asserting MHD truth.
            peak_strength[time_s >= crash_times[0]] *= 0.78
            peak_strength[time_s >= crash_times[1]] *= 0.78
        peak = peak_strength[:, None] * np.exp(
            -0.5 * ((radii[None, :] - centre[:, None]) / sigma) ** 2
        )
        density[active] += peak[active]

    if scenario == "common_mode_oscillation":
        active = (time_s >= 0.012) & (time_s < 0.026)
        density[active] += 0.08 * np.sin(2.0 * np.pi * 1_500.0 * time_s[active, None])
    elif scenario == "radial_breathing":
        active = (time_s >= 0.012) & (time_s < 0.026)
        width = 0.30 + 0.035 * np.sin(2.0 * np.pi * 1_500.0 * time_s[active])
        breathing = 0.10 + 0.42 * np.exp(
            -0.5 * (radial[None, :] / width[:, None]) ** 2
        )
        density[active] = breathing * plasma_envelope[active, None]
    elif scenario == "out_of_band_moving_peak":
        active = (time_s >= 0.012) & (time_s < 0.026)
        nuisance_frequency = 250.0 if seed % 2 == 0 else 6_500.0
        nuisance_centre = major_radius + 0.08 * np.sin(
            2.0 * np.pi * nuisance_frequency * time_s
        )
        nuisance_peak = 0.34 * np.exp(
            -0.5 * ((radii[None, :] - nuisance_centre[:, None]) / 0.055) ** 2
        )
        density[active] += nuisance_peak[active]
    elif scenario == "phase_gradient_wave":
        active = (time_s >= 0.012) & (time_s < 0.026)
        chord_phase = np.linspace(-np.pi, np.pi, len(radii))
        wave = 0.075 * np.sin(
            2.0 * np.pi * 1_500.0 * time_s[:, None] - chord_phase[None, :]
        )
        density[active] += wave[active]

    # Crash-like *density proxies*: a rapid common density loss, radial profile
    # broadening, and a short broadband burst.  They are not a magnetic sawtooth
    # simulation and are intentionally labelled as proxies throughout the project.
    for crash_time in crash_times:
        after = _smooth_step(time_s, crash_time, 0.00006)
        density *= 1.0 - 0.09 * after[:, None]
        burst_envelope = np.exp(-0.5 * ((time_s - crash_time) / 0.00016) ** 2)
        density += burst_envelope[:, None] * rng.normal(0.0, 0.035, density.shape)

    mean_frequency = (
        None
        if frequency is None or chirp is None or event_start is None or event_end is None
        else float(frequency + 0.5 * chirp * (event_end - event_start))
    )
    truth = SyntheticTruth(
        scenario=scenario,
        has_snake=has_snake,
        event_start_s=event_start,
        event_end_s=event_end,
        frequency_hz=frequency,
        mean_frequency_hz=mean_frequency,
        chirp_hz_per_s=chirp,
        radial_amplitude_m=amplitude,
        peak_width_m=peak_width,
        crash_times_s=crash_times,
        survives_crash=survives,
    )
    return SyntheticCase(
        time_s=time_s.astype(np.float64),
        density=density.astype(np.float64),
        truth=truth,
        seed=int(seed),
    )


def _best_overlap(
    predicted: Iterable[tuple[float, float]],
    truth: tuple[float, float] | None,
) -> float:
    if truth is None:
        return 0.0
    return max((interval_iou(interval, truth) for interval in predicted), default=0.0)


def _any_presence_summary(
    rows: Sequence[dict[str, Any]], prefix: str
) -> dict[str, float | int]:
    """Score whether any interval appears, irrespective of temporal alignment."""

    evaluable = [row for row in rows if row["truth_positive"] is not None]
    field = f"{prefix}_any_presence_positive"
    tp = sum(bool(row["truth_positive"]) and bool(row[field]) for row in evaluable)
    fp = sum(not bool(row["truth_positive"]) and bool(row[field]) for row in evaluable)
    fn = sum(bool(row["truth_positive"]) and not bool(row[field]) for row in evaluable)
    tn = sum(not bool(row["truth_positive"]) and not bool(row[field]) for row in evaluable)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_evaluable": len(evaluable),
        "n_ambiguous_excluded": len(rows) - len(evaluable),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _temporal_case_fields(
    predicted: Sequence[tuple[float, float]],
    truth_positive: bool | None,
    truth_interval: tuple[float, float] | None,
    *,
    prefix: str,
) -> dict[str, bool | int | None]:
    """Annotate one case using one-to-one temporal event matching."""

    if truth_positive is None:
        return {
            f"{prefix}_temporal_match_iou_0_5": None,
            f"{prefix}_unmatched_false_intervals_iou_0_5": None,
        }
    if truth_positive and truth_interval is None:
        raise ValueError("A positive synthetic case must have a truth interval")
    best_iou = _best_overlap(predicted, truth_interval)
    matched = bool(truth_positive and best_iou >= PRIMARY_EVENT_IOU_THRESHOLD)
    unmatched = len(predicted) - int(matched)
    return {
        f"{prefix}_temporal_match_iou_0_5": matched,
        f"{prefix}_unmatched_false_intervals_iou_0_5": int(unmatched),
    }


def _temporal_event_summary(
    rows: Sequence[dict[str, Any]],
    prefix: str,
    *,
    iou_threshold: float,
) -> dict[str, Any]:
    """Score predicted intervals against the known synthetic interval.

    Each evaluable positive case contains exactly one injected event.  At most one
    prediction can match it; every other prediction is an unmatched false interval.
    A prediction with insufficient IoU counts as both a false interval and a missed
    true event, unlike the deliberately looser any-presence score.
    """

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between zero and one")
    evaluable = [row for row in rows if row["truth_positive"] is not None]
    true_events = 0
    predicted_intervals = 0
    matched_events = 0
    unmatched_false_intervals = 0
    false_intervals_on_negative_cases = 0
    unmatched_intervals_on_positive_cases = 0
    missed_true_events = 0
    matched_ious: list[float] = []
    for row in evaluable:
        predictions = [
            (float(interval[0]), float(interval[1]))
            for interval in row[f"{prefix}_intervals_s"]
        ]
        predicted_intervals += len(predictions)
        if bool(row["truth_positive"]):
            true_events += 1
            raw_truth = row.get("truth_event_interval_s")
            if raw_truth is None:
                raise ValueError("A positive synthetic row lacks its truth interval")
            truth = (float(raw_truth[0]), float(raw_truth[1]))
            best_iou = _best_overlap(predictions, truth)
            matched = bool(best_iou >= iou_threshold)
            matched_events += int(matched)
            missed_true_events += int(not matched)
            false_count = len(predictions) - int(matched)
            unmatched_intervals_on_positive_cases += false_count
            unmatched_false_intervals += false_count
            if matched:
                matched_ious.append(best_iou)
        else:
            false_intervals_on_negative_cases += len(predictions)
            unmatched_false_intervals += len(predictions)
    precision = (
        matched_events / (matched_events + unmatched_false_intervals)
        if matched_events + unmatched_false_intervals
        else 0.0
    )
    recall = matched_events / true_events if true_events else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "event_iou_threshold": float(iou_threshold),
        "n_evaluable_cases": len(evaluable),
        "n_ambiguous_cases_excluded": len(rows) - len(evaluable),
        "n_true_events": int(true_events),
        "n_predicted_intervals": int(predicted_intervals),
        "n_matched_events": int(matched_events),
        "missed_true_events": int(missed_true_events),
        "unmatched_false_intervals": int(unmatched_false_intervals),
        "false_intervals_on_negative_cases": int(false_intervals_on_negative_cases),
        "unmatched_intervals_on_positive_cases": int(
            unmatched_intervals_on_positive_cases
        ),
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "mean_matched_iou": (
            float(np.mean(matched_ious)) if matched_ious else None
        ),
    }


def _temporal_event_iou_curve(
    rows: Sequence[dict[str, Any]], prefix: str
) -> dict[str, dict[str, Any]]:
    return {
        f"{threshold:.1f}": _temporal_event_summary(
            rows,
            prefix,
            iou_threshold=threshold,
        )
        for threshold in EVENT_IOU_THRESHOLDS
    }


def _scenario_summary(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate failure modes without presenting surrogates as real accuracy."""

    output: dict[str, dict[str, Any]] = {}
    for scenario in sorted({str(row["scenario"]) for row in rows}):
        selected = [row for row in rows if row["scenario"] == scenario]
        summary: dict[str, Any] = {
            "n_cases": len(selected),
            "truth_positive": selected[0]["truth_positive"],
            "teacher_any_presence_detection_rate": float(
                np.mean(
                    [bool(row["teacher_any_presence_positive"]) for row in selected]
                )
            ),
            "teacher_mean_best_iou": float(
                np.mean([float(row["teacher_best_iou"]) for row in selected])
            ),
            "teacher_temporal_match_rate_iou_0_5": (
                float(
                    np.mean(
                        [
                            bool(row["teacher_temporal_match_iou_0_5"])
                            for row in selected
                        ]
                    )
                )
                if selected[0]["truth_positive"] is True
                else None
            ),
            "teacher_mean_unmatched_false_intervals_iou_0_5": (
                float(
                    np.mean(
                        [
                            int(row["teacher_unmatched_false_intervals_iou_0_5"])
                            for row in selected
                        ]
                    )
                )
                if selected[0]["truth_positive"] is not None
                else None
            ),
        }
        if "cnn_any_presence_positive" in selected[0]:
            summary.update(
                {
                    "cnn_any_presence_detection_rate": float(
                        np.mean(
                            [
                                bool(row["cnn_any_presence_positive"])
                                for row in selected
                            ]
                        )
                    ),
                    "cnn_mean_best_iou": float(
                        np.mean([float(row["cnn_best_iou"]) for row in selected])
                    ),
                    "cnn_temporal_match_rate_iou_0_5": (
                        float(
                            np.mean(
                                [
                                    bool(row["cnn_temporal_match_iou_0_5"])
                                    for row in selected
                                ]
                            )
                        )
                        if selected[0]["truth_positive"] is True
                        else None
                    ),
                    "cnn_mean_unmatched_false_intervals_iou_0_5": (
                        float(
                            np.mean(
                                [
                                    int(
                                        row[
                                            "cnn_unmatched_false_intervals_iou_0_5"
                                        ]
                                    )
                                    for row in selected
                                ]
                            )
                        )
                        if selected[0]["truth_positive"] is not None
                        else None
                    ),
                    "cnn_mean_max_probability": float(
                        np.mean(
                            [float(row["cnn_max_probability"]) for row in selected]
                        )
                    ),
                }
            )
        output[scenario] = summary
    return output


def benchmark_cases(
    cases: Sequence[SyntheticCase],
    *,
    detector_config: DetectorConfig = DetectorConfig(),
    model: Any | None = None,
    cnn_threshold: float | None = None,
    cnn_sample_rate_hz: float = 20_000.0,
    cnn_window_ms: float = 6.0,
    cnn_stride_ms: float = 0.25,
    cnn_minimum_event_duration_s: float = 1.0e-3,
    cnn_score_calibration_slope: float = 1.0,
    cnn_score_calibration_intercept: float = 0.0,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Benchmark paper detector and, optionally, a frozen CNN on known surrogates."""

    if not cases:
        raise ValueError("At least one synthetic case is required")
    if (model is None) != (cnn_threshold is None):
        raise ValueError("model and cnn_threshold must be supplied together")
    if not np.isfinite(cnn_minimum_event_duration_s) or cnn_minimum_event_duration_s < 0.0:
        raise ValueError("cnn_minimum_event_duration_s must be finite and non-negative")

    rows: list[dict[str, Any]] = []
    for case in cases:
        detected = detect_density_snakes(case.time_s, case.density, detector_config)
        teacher_intervals = [
            (event.start_time_s, event.end_time_s) for event in detected.events
        ]
        teacher_overlap = _best_overlap(teacher_intervals, case.truth.event_interval)
        row: dict[str, Any] = {
            "seed": case.seed,
            "scenario": case.truth.scenario,
            "truth_positive": case.truth.has_snake,
            "truth": asdict(case.truth),
            "truth_event_interval_s": case.truth.event_interval,
            "teacher_any_presence_positive": bool(teacher_intervals),
            "teacher_intervals_s": teacher_intervals,
            "teacher_best_iou": teacher_overlap,
        }
        row.update(
            _temporal_case_fields(
                teacher_intervals,
                case.truth.has_snake,
                case.truth.event_interval,
                prefix="teacher",
            )
        )
        if case.truth.has_snake is True and detected.events:
            best_event = max(
                detected.events,
                key=lambda event: interval_iou(
                    (event.start_time_s, event.end_time_s),
                    case.truth.event_interval or (0.0, 0.0),
                ),
            )
            row["teacher_frequency_error_hz"] = abs(
                best_event.frequency_hz - float(case.truth.mean_frequency_hz)
            )
            mean_amplitude = 0.5 * (
                best_event.inboard_amplitude_m + best_event.outboard_amplitude_m
            )
            row[
                "teacher_contour_amplitude_minus_injected_peak_excursion_m"
            ] = mean_amplitude - float(case.truth.radial_amplitude_m)
            row["amplitude_comparison_is_parameter_error"] = False

        if model is not None and cnn_threshold is not None:
            time_cnn, data_cnn, _ = resample_fir(
                case.time_s, case.density, cnn_sample_rate_hz
            )
            relative, _, _ = preprocess_fir_shot(time_cnn, data_cnn)
            features, metadata = build_inference_windows(
                relative,
                time_cnn,
                window_ms=cnn_window_ms,
                stride_ms=cnn_stride_ms,
            )
            probabilities = predict_probabilities_batched(
                model,
                features,
                batch_size=batch_size,
                score_slope=cnn_score_calibration_slope,
                score_intercept=cnn_score_calibration_intercept,
            )
            cnn_intervals = intervals_from_centre_predictions(
                metadata.centre_times,
                probabilities >= cnn_threshold,
                centre_step_s=cnn_stride_ms * 1e-3,
                min_duration_s=cnn_minimum_event_duration_s,
            )
            row.update(
                {
                    "cnn_any_presence_positive": bool(cnn_intervals),
                    "cnn_intervals_s": cnn_intervals,
                    "cnn_best_iou": _best_overlap(
                        cnn_intervals, case.truth.event_interval
                    ),
                    "cnn_max_probability": float(probabilities.max()),
                }
            )
            row.update(
                _temporal_case_fields(
                    cnn_intervals,
                    case.truth.has_snake,
                    case.truth.event_interval,
                    prefix="cnn",
                )
            )
        rows.append(row)

    teacher_iou_curve = _temporal_event_iou_curve(rows, "teacher")
    output: dict[str, Any] = {
        "schema": SYNTHETIC_SCHEMA,
        "scientific_status": (
            "Controlled radial-profile surrogate stress test; not experimental "
            "ground truth and not a real-shot accuracy estimate."
        ),
        "ambiguous_scenarios_excluded_from_binary_metrics": sorted(
            AMBIGUOUS_SCENARIOS
        ),
        "ambiguity_note": (
            "The phase-gradient control has no injected localized moving peak, but "
            "FIR alone may not make it an unquestionable physical negative. It is "
            "reported as a confounder and excluded from binary scores."
        ),
        "n_cases": len(rows),
        "primary_temporal_event_iou_threshold": PRIMARY_EVENT_IOU_THRESHOLD,
        "temporal_event_iou_curve_thresholds": list(EVENT_IOU_THRESHOLDS),
        "any_presence_metric_note": (
            "Any-presence detection asks only whether a case contains at least one "
            "predicted interval; it does not require temporal overlap with the injected event."
        ),
        "temporal_event_metric_note": (
            "Temporal event matching is one-to-one. At IoU >= 0.5, at most one "
            "prediction matches the single injected event and every remaining prediction "
            "is counted as an unmatched false interval."
        ),
        "teacher_any_presence_detection": _any_presence_summary(rows, "teacher"),
        "teacher_temporal_event_detection": teacher_iou_curve["0.5"],
        "teacher_temporal_event_iou_curve": teacher_iou_curve,
        "scenario_summary": _scenario_summary(rows),
        "cases": rows,
    }
    if model is not None:
        cnn_iou_curve = _temporal_event_iou_curve(rows, "cnn")
        output["cnn_any_presence_detection"] = _any_presence_summary(rows, "cnn")
        output["cnn_temporal_event_detection"] = cnn_iou_curve["0.5"]
        output["cnn_temporal_event_iou_curve"] = cnn_iou_curve
    return output


def build_default_cases(*, repeats: int, seed: int) -> list[SyntheticCase]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    cases: list[SyntheticCase] = []
    for repeat in range(repeats):
        for scenario_index, scenario in enumerate(ALL_SCENARIOS):
            case_seed = int(seed + 10_000 * repeat + scenario_index)
            cases.append(generate_synthetic_case(scenario, seed=case_seed))
    return cases


def _parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results" / "v3" / "synthetic_stress_report.json",
    )
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--device", default="auto")
    return parser


def _preflight_synthetic_output_path(
    *,
    checkpoint_path: str | Path,
    report_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Ensure the stress-test report cannot replace its model or source inputs."""

    source_root = Path(__file__).resolve().parent
    resolved = validate_artifact_output_paths(
        {"synthetic stress report": output_path},
        protected_inputs={
            "frozen checkpoint": checkpoint_path,
            "frozen training report": report_path,
            **{
                f"synthetic source {name}": source_root / name
                for name in SYNTHETIC_SOURCE_INPUTS
            },
        },
    )
    return resolved["synthetic stress report"]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _preflight_synthetic_output_path(
        checkpoint_path=args.checkpoint,
        report_path=args.report,
        output_path=args.output,
    )
    loaded = load_v3_checkpoint_report(
        checkpoint_path=args.checkpoint,
        report_path=args.report,
        device=args.device,
    )
    detector_config = DetectorConfig()
    cases = build_default_cases(repeats=args.repeats, seed=args.seed)
    result = benchmark_cases(
        cases,
        detector_config=detector_config,
        model=loaded.model,
        cnn_threshold=loaded.config.threshold,
        cnn_sample_rate_hz=loaded.config.sample_rate_hz,
        cnn_window_ms=loaded.config.window_ms,
        cnn_stride_ms=loaded.config.stride_ms,
        cnn_minimum_event_duration_s=loaded.config.minimum_event_duration_s,
        cnn_score_calibration_slope=loaded.config.score_calibration_slope,
        cnn_score_calibration_intercept=loaded.config.score_calibration_intercept,
    )
    source_path = Path(__file__).resolve()
    result.update(
        {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "run_config": {
                "seed": int(args.seed),
                "repeats": int(args.repeats),
                "scenario_order": list(ALL_SCENARIOS),
                "detector_config": asdict(detector_config),
                "frozen_cnn": {
                    "threshold": loaded.config.threshold,
                    "sample_rate_hz": loaded.config.sample_rate_hz,
                    "window_ms": loaded.config.window_ms,
                    "stride_ms": loaded.config.stride_ms,
                    "score_calibration": loaded.config.score_calibration,
                    "minimum_event_duration_s": loaded.config.minimum_event_duration_s,
                },
            },
            "provenance": {
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": loaded.artifact_binding[
                    "checkpoint_sha256"
                ],
                "training_report": str(args.report.resolve()),
                "training_report_sha256": loaded.artifact_binding[
                    "report_sha256"
                ],
                "model_state_sha256": loaded.artifact_binding[
                    "model_state_sha256"
                ],
                "frozen_source_verification": loaded.artifact_binding[
                    "frozen_source_verification"
                ],
                "synthetic_benchmark_source": str(source_path),
                "synthetic_benchmark_source_sha256": sha256_file(source_path),
            },
        }
    )
    _atomic_json_dump(result, args.output.resolve())
    print(json.dumps({
        "n_cases": result["n_cases"],
        "teacher_any_presence_detection": result[
            "teacher_any_presence_detection"
        ],
        "teacher_temporal_event_detection": result[
            "teacher_temporal_event_detection"
        ],
        "cnn_any_presence_detection": result["cnn_any_presence_detection"],
        "cnn_temporal_event_detection": result["cnn_temporal_event_detection"],
    }, indent=2))
    print(f"Saved: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
