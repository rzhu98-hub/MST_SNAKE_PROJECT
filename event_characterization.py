"""Scientist-facing characterization of FIR density-snake candidates.

This module deliberately separates *measurements* from *interpretation*.  The
radial motion descriptors come from the Schmall-2025 85 %-contour weak teacher.
Abrupt decreases in the eleven-chord FIR density signal are named
``density_crash_proxy`` throughout: FIR alone cannot establish that a feature is
a sawtooth crash.  Independent magnetic, temperature, and equilibrium
diagnostics are required before making that physics claim.

The functions are useful independently of the CNN.  In particular, they expose
fit uncertainty, within-event drift, block-bootstrap intervals, and whether this
event's qualifying contour fits are present on both sides of density-crash proxies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from paper_detector import DetectionResult, SnakeEvent


DENSITY_CRASH_PROXY_NAME = "fir_global_density_crash_proxy"
DENSITY_CRASH_PROXY_CAVEAT = (
    "An abrupt FIR line-integrated-density decrease; not a confirmed sawtooth "
    "without independent temperature, magnetic, and equilibrium diagnostics."
)


@dataclass(frozen=True, slots=True)
class CrashProxyConfig:
    """Settings for conservative FIR-only abrupt-density-drop detection."""

    smoothing_s: float = 0.12e-3
    comparison_half_width_s: float = 0.12e-3
    minimum_separation_s: float = 0.35e-3
    minimum_fractional_drop: float = 0.025
    robust_sigma_threshold: float = 4.0
    # A deliberately high density floor and a four-millisecond erosion reject
    # most startup/termination ramps.  This trades recall for a conservative
    # subset suitable only for cross-diagnostic follow-up.
    plasma_fraction: float = 0.50
    plasma_edge_guard_s: float = 4.0e-3
    recovery_fraction: float = 0.90
    recovery_horizon_s: float = 3.0e-3
    stability_match_s: float = 0.25e-3

    def __post_init__(self) -> None:
        positive = (
            self.smoothing_s,
            self.comparison_half_width_s,
            self.minimum_separation_s,
            self.recovery_horizon_s,
            self.stability_match_s,
        )
        if any(value <= 0.0 for value in positive):
            raise ValueError("Crash-proxy time scales must be positive")
        if self.minimum_fractional_drop <= 0.0:
            raise ValueError("minimum_fractional_drop must be positive")
        if self.robust_sigma_threshold <= 0.0:
            raise ValueError("robust_sigma_threshold must be positive")
        if not 0.0 < self.plasma_fraction < 1.0:
            raise ValueError("plasma_fraction must lie in (0, 1)")
        if self.plasma_edge_guard_s < 0.0:
            raise ValueError("plasma_edge_guard_s must be non-negative")
        if not 0.0 < self.recovery_fraction <= 1.0:
            raise ValueError("recovery_fraction must lie in (0, 1]")


@dataclass(frozen=True, slots=True)
class DensityCrashProxy:
    """One FIR-only abrupt-density-drop proxy with detection stability."""

    proxy_index: int
    time_s: float
    fractional_drop: float
    absolute_drop: float
    pre_density: float
    post_density: float
    prominence: float
    detection_threshold: float
    recovery_time_ms: float
    stability_fraction: float
    signal_name: str = DENSITY_CRASH_PROXY_NAME
    interpretation_caveat: str = DENSITY_CRASH_PROXY_CAVEAT


@dataclass(frozen=True, slots=True)
class LinearTrend:
    """Weighted linear location and trend, evaluated about the mean time."""

    value_at_mean_time: float
    value_standard_error: float
    slope_per_s: float
    slope_standard_error_per_s: float
    r_squared: float
    n: int


def _validate_time_signal(time_s: np.ndarray, values: np.ndarray) -> float:
    time = np.asarray(time_s, dtype=float)
    signal = np.asarray(values, dtype=float)
    if time.ndim != 1 or signal.shape[0] != len(time):
        raise ValueError("time_s must be (T,) and values must start with dimension T")
    if len(time) < 3 or not np.all(np.isfinite(time)):
        raise ValueError("time_s must contain at least three finite samples")
    delta = np.diff(time)
    if not np.all(delta > 0.0):
        raise ValueError("time_s must be strictly increasing")
    return float(1.0 / np.median(delta))


def weighted_linear_trend(
    time_s: np.ndarray,
    values: np.ndarray,
    uncertainties: np.ndarray | None = None,
) -> LinearTrend:
    """Fit a centered straight line and report covariance-aware uncertainty."""

    time = np.asarray(time_s, dtype=float)
    y = np.asarray(values, dtype=float)
    if time.shape != y.shape:
        raise ValueError("time_s and values must have identical one-dimensional shapes")
    finite = np.isfinite(time) & np.isfinite(y)
    if uncertainties is None:
        sigma = np.ones_like(y)
    else:
        sigma = np.asarray(uncertainties, dtype=float)
        if sigma.shape != y.shape:
            raise ValueError("uncertainties must match values")
        finite &= np.isfinite(sigma) & (sigma > 0.0)
    time = time[finite]
    y = y[finite]
    sigma = sigma[finite]
    if len(y) < 2:
        return LinearTrend(*(float("nan"),) * 5, n=len(y))

    weights = 1.0 / np.maximum(sigma, np.finfo(float).eps) ** 2
    center = float(np.sum(weights * time) / np.sum(weights))
    design = np.column_stack((np.ones(len(time)), time - center))
    normal = design.T @ (weights[:, None] * design)
    beta = np.linalg.pinv(normal) @ (design.T @ (weights * y))
    fitted = design @ beta
    residual = y - fitted
    weighted_rss = float(np.sum(weights * residual**2))
    dof = max(1, len(y) - 2)
    covariance = np.linalg.pinv(normal) * (weighted_rss / dof)
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    total = float(np.sum(weights * (y - np.average(y, weights=weights)) ** 2))
    r_squared = 1.0 - weighted_rss / total if total > 0.0 else float("nan")
    return LinearTrend(
        value_at_mean_time=float(beta[0]),
        value_standard_error=float(standard_errors[0]),
        slope_per_s=float(beta[1]),
        slope_standard_error_per_s=float(standard_errors[1]),
        r_squared=float(r_squared),
        n=len(y),
    )


def block_bootstrap_trend(
    time_s: np.ndarray,
    values: np.ndarray,
    uncertainties: np.ndarray | None = None,
    *,
    n_bootstrap: int = 300,
    seed: int = 0,
    block_length: int | None = None,
) -> dict[str, float | int]:
    """Residual moving-block bootstrap for correlated sliding-window fits."""

    time = np.asarray(time_s, dtype=float)
    y = np.asarray(values, dtype=float)
    finite = np.isfinite(time) & np.isfinite(y)
    if uncertainties is not None:
        sigma_all = np.asarray(uncertainties, dtype=float)
        if sigma_all.shape != y.shape:
            raise ValueError("uncertainties must match values")
        finite &= np.isfinite(sigma_all) & (sigma_all > 0.0)
        sigma = sigma_all[finite]
    else:
        sigma = None
    time = time[finite]
    y = y[finite]
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    fitted = weighted_linear_trend(time, y, sigma)
    if len(y) < 4:
        return {
            "bootstrap_samples": 0,
            "bootstrap_block_windows": 0,
            "mean_ci_low": float("nan"),
            "mean_ci_high": float("nan"),
            "slope_ci_low_per_s": float("nan"),
            "slope_ci_high_per_s": float("nan"),
        }

    center = float(np.average(time))
    baseline = fitted.value_at_mean_time + fitted.slope_per_s * (time - center)
    # Re-center to the actual fit convention.  The intercept location does not
    # affect the bootstrapped slope, while using the observed mean prevents a
    # numerical offset for sub-millisecond time ranges.
    baseline += float(np.mean(y - baseline))
    residual = y - baseline
    block = (
        max(2, int(round(np.sqrt(len(y)))))
        if block_length is None
        else int(block_length)
    )
    block = min(len(y), block)
    if block < 1:
        raise ValueError("block_length must be positive")
    if len(y) < 2 * block:
        return {
            "bootstrap_samples": 0,
            "bootstrap_block_windows": int(block),
            "mean_ci_low": float("nan"),
            "mean_ci_high": float("nan"),
            "slope_ci_low_per_s": float("nan"),
            "slope_ci_high_per_s": float("nan"),
        }
    starts = np.arange(max(1, len(y) - block + 1))
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=float)
    slopes = np.empty(n_bootstrap, dtype=float)
    for replicate in range(n_bootstrap):
        sampled: list[int] = []
        while len(sampled) < len(y):
            start = int(rng.choice(starts))
            sampled.extend(range(start, min(start + block, len(y))))
        boot_residual = residual[np.asarray(sampled[: len(y)], dtype=int)]
        boot = weighted_linear_trend(time, baseline + boot_residual, sigma)
        means[replicate] = boot.value_at_mean_time
        slopes[replicate] = boot.slope_per_s
    return {
        "bootstrap_samples": int(n_bootstrap),
        "bootstrap_block_windows": int(block),
        "mean_ci_low": float(np.quantile(means, 0.025)),
        "mean_ci_high": float(np.quantile(means, 0.975)),
        "slope_ci_low_per_s": float(np.quantile(slopes, 0.025)),
        "slope_ci_high_per_s": float(np.quantile(slopes, 0.975)),
    }


def global_density_proxy(time_s: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Return a robust global FIR density trace in the input density units."""

    time = np.asarray(time_s, dtype=float)
    values = np.asarray(data, dtype=float)
    _validate_time_signal(time, values)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("data must have shape (time, chords)")
    baseline_mask = time < 0.0
    if baseline_mask.sum() < 8:
        baseline_mask = np.arange(len(time)) < max(8, int(np.ceil(0.05 * len(time))))
    baseline = np.nanmedian(values[baseline_mask], axis=0)
    corrected = values - baseline[None, :]
    # The chord calibration and relative amplitudes remain intact.  A 10 %
    # trimmed chord mean guards only against one intermittent extreme channel.
    ordered = np.sort(corrected, axis=1)
    trim = 1 if ordered.shape[1] >= 10 else 0
    selected = ordered[:, trim : ordered.shape[1] - trim if trim else None]
    return np.nanmean(selected, axis=1)


def _crash_score(
    time_s: np.ndarray,
    density_proxy: np.ndarray,
    config: CrashProxyConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    sample_rate = _validate_time_signal(time_s, density_proxy)
    density = np.asarray(density_proxy, dtype=float)
    smooth_n = max(3, int(round(config.smoothing_s * sample_rate)))
    smoothed = uniform_filter1d(density, size=smooth_n, mode="nearest")
    half_n = max(1, int(round(config.comparison_half_width_s * sample_rate)))
    local = uniform_filter1d(smoothed, size=half_n, mode="nearest")
    pre = np.roll(local, half_n)
    post = np.roll(local, -half_n)
    pre[: 2 * half_n] = np.nan
    post[-2 * half_n :] = np.nan
    dynamic_scale = float(np.nanpercentile(smoothed, 95) - np.nanpercentile(smoothed, 5))
    denominator = np.maximum(np.abs(pre), max(0.05 * dynamic_scale, np.finfo(float).eps))
    score = (pre - post) / denominator
    plasma_level = config.plasma_fraction * max(float(np.nanpercentile(smoothed, 95)), 0.0)
    # Require a density floor on *both* sides and erode the in-plasma interval.
    # This intentionally rejects plasma-current onset/termination ramps, which
    # otherwise dominate abrupt-drop counts but are not internal crash proxies.
    above_floor = smoothed > plasma_level
    guard_n = max(0, int(round(config.plasma_edge_guard_s * sample_rate)))
    if guard_n:
        stable_plasma = (
            uniform_filter1d(
                above_floor.astype(np.float64),
                size=2 * guard_n + 1,
                mode="constant",
                cval=0.0,
            )
            >= 1.0 - 1.0e-12
        )
    else:
        stable_plasma = above_floor
    plasma = (
        (pre > plasma_level)
        & (post > plasma_level)
        & stable_plasma
        & np.isfinite(score)
    )
    reference = score[plasma]
    if len(reference):
        location = float(np.nanmedian(reference))
        robust_sigma = 1.4826 * float(np.nanmedian(np.abs(reference - location)))
    else:
        location, robust_sigma = 0.0, 0.0
    threshold = max(
        config.minimum_fractional_drop,
        location + config.robust_sigma_threshold * max(robust_sigma, 1.0e-6),
    )
    score[~plasma] = np.nan
    return smoothed, pre, post, score, float(threshold)


def _detect_crash_core(
    time_s: np.ndarray,
    density_proxy: np.ndarray,
    config: CrashProxyConfig,
) -> tuple[list[DensityCrashProxy], np.ndarray]:
    sample_rate = _validate_time_signal(time_s, density_proxy)
    smoothed, pre, post, score, threshold = _crash_score(time_s, density_proxy, config)
    finite_score = np.nan_to_num(score, nan=-np.inf)
    distance = max(1, int(round(config.minimum_separation_s * sample_rate)))
    indices, properties = find_peaks(
        finite_score,
        height=threshold,
        prominence=max(0.25 * threshold, 0.005),
        distance=distance,
    )
    proxies: list[DensityCrashProxy] = []
    horizon_n = max(1, int(round(config.recovery_horizon_s * sample_rate)))
    for local_index, sample_index in enumerate(indices):
        drop = float(pre[sample_index] - post[sample_index])
        recovery_target = float(post[sample_index] + config.recovery_fraction * drop)
        recovery_end = min(len(smoothed), sample_index + horizon_n + 1)
        recovered = np.flatnonzero(smoothed[sample_index:recovery_end] >= recovery_target)
        recovery_ms = (
            float("nan")
            if not len(recovered)
            else 1e3 * float(time_s[sample_index + recovered[0]] - time_s[sample_index])
        )
        prominence = float(properties["prominences"][local_index])
        proxies.append(
            DensityCrashProxy(
                proxy_index=local_index,
                time_s=float(time_s[sample_index]),
                fractional_drop=float(score[sample_index]),
                absolute_drop=drop,
                pre_density=float(pre[sample_index]),
                post_density=float(post[sample_index]),
                prominence=prominence,
                detection_threshold=threshold,
                recovery_time_ms=recovery_ms,
                stability_fraction=1.0,
            )
        )
    return proxies, indices


def detect_density_crash_proxies(
    time_s: np.ndarray,
    data: np.ndarray,
    config: CrashProxyConfig = CrashProxyConfig(),
    *,
    assess_stability: bool = True,
) -> tuple[DensityCrashProxy, ...]:
    """Detect abrupt FIR density-drop proxies and assess threshold stability."""

    density = global_density_proxy(time_s, data)
    baseline, _ = _detect_crash_core(np.asarray(time_s, dtype=float), density, config)
    if not baseline or not assess_stability:
        return tuple(baseline)

    variants = (
        replace(config, robust_sigma_threshold=max(1.0, config.robust_sigma_threshold - 0.5)),
        replace(config, robust_sigma_threshold=config.robust_sigma_threshold + 0.5),
        replace(config, smoothing_s=0.75 * config.smoothing_s),
        replace(config, smoothing_s=1.25 * config.smoothing_s),
    )
    variant_times: list[np.ndarray] = []
    for variant in variants:
        detected, _ = _detect_crash_core(np.asarray(time_s, dtype=float), density, variant)
        variant_times.append(np.asarray([item.time_s for item in detected], dtype=float))
    stabilized: list[DensityCrashProxy] = []
    for proxy in baseline:
        matches = 1
        for times in variant_times:
            if len(times) and float(np.min(np.abs(times - proxy.time_s))) <= config.stability_match_s:
                matches += 1
        stabilized.append(replace(proxy, stability_fraction=matches / (1 + len(variants))))
    return tuple(stabilized)


def _event_fit_indices(result: DetectionResult, event: SnakeEvent) -> np.ndarray:
    times = result.inboard_fits.center_time_s
    return np.flatnonzero(
        result.candidate_mask
        & (times >= event.start_time_s)
        & (times <= event.end_time_s)
    )


def _crash_proxy_containment(
    result: DetectionResult,
    event: SnakeEvent,
    proxies: Iterable[DensityCrashProxy],
    *,
    comparison_s: float = 0.50e-3,
) -> dict[str, float | int | bool]:
    # Associate a proxy when this specific event has a qualifying contour fit
    # immediately *before* it.  The proxy may occur just after the padded event
    # endpoint. The exported measurement remains time containment around an FIR
    # density proxy; it is not a physical sawtooth-survival classification.
    event_indices = _event_fit_indices(result, event)
    event_candidate = np.zeros_like(result.candidate_mask, dtype=bool)
    event_candidate[event_indices] = True
    fit_times = result.inboard_fits.center_time_s
    selected = []
    for proxy in proxies:
        before = (
            (fit_times >= proxy.time_s - comparison_s)
            & (fit_times < proxy.time_s)
            & event_candidate
        )
        if before.any():
            selected.append(proxy)
    if not selected:
        return {
            "density_crash_proxy_count": 0,
            "density_crash_proxy_rate_khz": 0.0,
            "stable_density_crash_proxy_count": 0,
            "event_contour_present_both_sides_fraction": float("nan"),
            "event_contour_present_both_sides_all_proxies": None,
            "mean_post_pre_amplitude_ratio": float("nan"),
            "mean_density_proxy_recovery_time_ms": float("nan"),
            "event_end_minus_last_associated_proxy_ms": float("nan"),
        }

    times = result.inboard_fits.center_time_s
    # Restrict both sides to this event's own fit indices. A different candidate
    # fragment after the proxy must not be counted as persistence of this event.
    candidate = event_candidate
    amplitude = 0.5 * (
        result.inboard_fits.amplitude_m + result.outboard_fits.amplitude_m
    )
    present_both_sides: list[bool] = []
    ratios: list[float] = []
    for proxy in selected:
        pre = (times >= proxy.time_s - comparison_s) & (times < proxy.time_s)
        post = (times > proxy.time_s) & (times <= proxy.time_s + comparison_s)
        pre_valid = pre & candidate
        post_valid = post & candidate
        present_both_sides.append(bool(pre_valid.any() and post_valid.any()))
        if pre_valid.any() and post_valid.any():
            before = float(np.nanmedian(amplitude[pre_valid]))
            after = float(np.nanmedian(amplitude[post_valid]))
            ratios.append(after / before if before > 0.0 else float("nan"))
    recoveries = np.asarray([proxy.recovery_time_ms for proxy in selected], dtype=float)
    finite_recovery = recoveries[np.isfinite(recoveries)]
    return {
        "density_crash_proxy_count": len(selected),
        "density_crash_proxy_rate_khz": float(len(selected) / max(1e3 * event.duration_s, 1e-12)),
        "stable_density_crash_proxy_count": int(
            sum(proxy.stability_fraction >= 0.6 for proxy in selected)
        ),
        "event_contour_present_both_sides_fraction": float(
            np.mean(present_both_sides)
        ),
        "event_contour_present_both_sides_all_proxies": bool(
            all(present_both_sides)
        ),
        "mean_post_pre_amplitude_ratio": (
            float(np.nanmean(ratios)) if ratios else float("nan")
        ),
        "mean_density_proxy_recovery_time_ms": (
            float(np.mean(finite_recovery)) if len(finite_recovery) else float("nan")
        ),
        "event_end_minus_last_associated_proxy_ms": 1e3
        * float(event.end_time_s - selected[-1].time_s),
    }


def characterize_event(
    shot_id: str,
    event_index: int,
    result: DetectionResult,
    crash_proxies: Sequence[DensityCrashProxy] = (),
    *,
    bootstrap_samples: int = 300,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    """Return physical, uncertainty, and crash-persistence descriptors."""

    event = result.events[event_index]
    indices = _event_fit_indices(result, event)
    if not len(indices):
        raise ValueError("Event contains no qualifying fit windows")
    inboard = result.inboard_fits
    outboard = result.outboard_fits
    times = inboard.center_time_s[indices]
    frequencies = 0.5 * (inboard.frequency_hz[indices] + outboard.frequency_hz[indices])
    frequency_sigma = 0.5 * np.sqrt(
        inboard.frequency_std_hz[indices] ** 2
        + outboard.frequency_std_hz[indices] ** 2
    )
    # Use an unweighted trend for the physical trajectory: inverse-variance
    # weighting would systematically favor the quietest part of a chirping
    # event and no longer equal the paper detector's mean instantaneous
    # frequency.  Per-window covariance remains visible in its own descriptor.
    trend = weighted_linear_trend(times, frequencies)
    bootstrap = block_bootstrap_trend(
        times,
        frequencies,
        None,
        n_bootstrap=bootstrap_samples,
        seed=bootstrap_seed,
        # Adjacent 1 ms fits are stepped by only 0.1 ms.  Resampling blocks at
        # least one fit-window long avoids pretending those overlapping fits
        # are independent observations.
        block_length=max(
            1,
            int(round(result.config.fit_window_s / result.config.fit_step_s)),
        ),
    )
    contour_interval = (
        (result.contours.time_s >= event.start_time_s)
        & (result.contours.time_s <= event.end_time_s)
        & result.contours.valid
    )
    widths = result.contours.width_m[contour_interval]
    fit_r2 = np.concatenate((inboard.r_squared[indices], outboard.r_squared[indices]))
    fit_rrmse = np.concatenate(
        (inboard.relative_rmse[indices], outboard.relative_rmse[indices])
    )
    in_amp = inboard.amplitude_m[indices]
    out_amp = outboard.amplitude_m[indices]
    mean_amp = 0.5 * (np.nanmedian(in_amp) + np.nanmedian(out_amp))
    amplitude_asymmetry = (
        float((np.nanmedian(out_amp) - np.nanmedian(in_amp)) / mean_amp)
        if mean_amp > 0.0
        else float("nan")
    )
    record: dict[str, Any] = {
        "event_id": f"{shot_id}:paper:{event_index:03d}",
        "shot_id": shot_id,
        "event_index": int(event_index),
        "source": "Schmall-2025 contour weak teacher (not independent ground truth)",
        "start_time_s": float(event.start_time_s),
        "end_time_s": float(event.end_time_s),
        "center_time_s": float(event.center_time_s),
        "duration_ms": 1e3 * float(event.duration_s),
        "estimated_rotation_cycles": float(trend.value_at_mean_time * event.duration_s),
        "qualifying_fit_windows": int(len(indices)),
        "frequency_mean_hz": float(trend.value_at_mean_time),
        "frequency_standard_error_hz": float(trend.value_standard_error),
        "frequency_within_event_std_hz": float(np.nanstd(frequencies, ddof=1))
        if len(frequencies) > 1
        else 0.0,
        "frequency_median_fit_uncertainty_hz": float(np.nanmedian(frequency_sigma)),
        "frequency_drift_hz_per_ms": 1e-3 * float(trend.slope_per_s),
        "frequency_drift_standard_error_hz_per_ms": 1e-3
        * float(trend.slope_standard_error_per_s),
        "frequency_trend_r_squared": float(trend.r_squared),
        "frequency_bootstrap_mean_ci_low_hz": float(bootstrap["mean_ci_low"]),
        "frequency_bootstrap_mean_ci_high_hz": float(bootstrap["mean_ci_high"]),
        "frequency_bootstrap_drift_ci_low_hz_per_ms": 1e-3
        * float(bootstrap["slope_ci_low_per_s"]),
        "frequency_bootstrap_drift_ci_high_hz_per_ms": 1e-3
        * float(bootstrap["slope_ci_high_per_s"]),
        "bootstrap_samples": int(bootstrap["bootstrap_samples"]),
        "bootstrap_block_windows": int(bootstrap["bootstrap_block_windows"]),
        "inboard_amplitude_m": float(np.nanmedian(in_amp)),
        "outboard_amplitude_m": float(np.nanmedian(out_amp)),
        "inboard_amplitude_std_m": float(np.nanstd(in_amp, ddof=1))
        if len(in_amp) > 1
        else 0.0,
        "outboard_amplitude_std_m": float(np.nanstd(out_amp, ddof=1))
        if len(out_amp) > 1
        else 0.0,
        "inboard_median_amplitude_uncertainty_m": float(
            np.nanmedian(inboard.amplitude_std_m[indices])
        ),
        "outboard_median_amplitude_uncertainty_m": float(
            np.nanmedian(outboard.amplitude_std_m[indices])
        ),
        "amplitude_outboard_minus_inboard_fraction": amplitude_asymmetry,
        "contour_width_median_m": float(np.nanmedian(widths)),
        "contour_width_std_m": float(np.nanstd(widths, ddof=1))
        if len(widths) > 1
        else 0.0,
        "fit_r_squared_mean": float(np.nanmean(fit_r2)),
        "fit_r_squared_min": float(np.nanmin(fit_r2)),
        "fit_relative_rmse_mean": float(np.nanmean(fit_rrmse)),
        "paper_detector_quality_score": float(event.quality_score),
    }
    record.update(_crash_proxy_containment(result, event, crash_proxies))
    return record


def characterize_detection_result(
    shot_id: str,
    result: DetectionResult,
    crash_proxies: Sequence[DensityCrashProxy] = (),
    *,
    bootstrap_samples: int = 300,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Characterize every paper-detector event in one shot."""

    return [
        characterize_event(
            shot_id,
            index,
            result,
            crash_proxies,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=seed + 1009 * index,
        )
        for index in range(len(result.events))
    ]


def crash_proxies_as_dicts(
    proxies: Iterable[DensityCrashProxy],
) -> list[dict[str, Any]]:
    return [asdict(proxy) for proxy in proxies]


__all__: Sequence[str] = (
    "DENSITY_CRASH_PROXY_NAME",
    "DENSITY_CRASH_PROXY_CAVEAT",
    "CrashProxyConfig",
    "DensityCrashProxy",
    "LinearTrend",
    "weighted_linear_trend",
    "block_bootstrap_trend",
    "global_density_proxy",
    "detect_density_crash_proxies",
    "characterize_event",
    "characterize_detection_result",
    "crash_proxies_as_dicts",
)
