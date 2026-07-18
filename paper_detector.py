"""Schmall et al. (2025) weak-teacher detector for MST FIR density snakes.

The detector follows the procedure described in Section 2 of
"Characterization and stability of helical density snake structures in
Madison Symmetric Torus tokamak plasmas":

* interpolate the eleven chord-averaged density measurements in major radius;
* trace the inboard and outboard 85 %-of-peak contours;
* fit both contours to a sinusoid in sliding 1 ms windows; and
* join consecutive, physically admissible fits into events.

All public quantities retain SI coordinates (seconds, metres, hertz) and the
input density scale.  This module deliberately does not import the project's
normalisation or pseudo-labelling code, which keeps it useful as an independent
weak teacher and regression baseline.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.signal import resample_poly


DEFAULT_CHORD_RADII_M: tuple[float, ...] = tuple(
    float(value) for value in np.linspace(1.18, 1.93, 11)
)


@dataclass(frozen=True)
class DetectorConfig:
    """Physical and numerical settings for the paper detector."""

    chord_radii_m: tuple[float, ...] = DEFAULT_CHORD_RADII_M
    major_radius_m: float = 1.5
    contour_fraction: float = 0.85
    interpolation_points: int = 751
    interpolation_batch_size: int = 512
    minimum_peak_density: float = 0.10

    target_sample_rate_hz: float = 50_000.0
    fit_window_s: float = 1.0e-3
    fit_step_s: float = 0.10e-3
    frequency_min_hz: float = 500.0
    frequency_max_hz: float = 5_000.0
    frequency_grid_step_hz: float = 50.0
    frequency_refine_tolerance_hz: float = 0.5
    minimum_valid_fraction: float = 0.90

    amplitude_min_m: float = 0.02
    amplitude_max_m: float = 0.30
    offset_min_m: float = -0.30
    offset_max_m: float = 0.30
    maximum_amplitude_relative_uncertainty: float = 0.10
    maximum_frequency_relative_uncertainty: float = 0.10
    maximum_relative_rmse: float = 0.65
    minimum_r_squared: float = 0.20
    maximum_frequency_disagreement_fraction: float = 0.30
    maximum_phase_disagreement_rad: float = 1.20

    maximum_event_gap_s: float = 0.35e-3
    minimum_event_duration_s: float = 0.40e-3
    minimum_event_windows: int = 5
    pad_events_by_half_window: bool = True

    def __post_init__(self) -> None:
        radii = np.asarray(self.chord_radii_m, dtype=float)
        if radii.shape != (11,) or not np.all(np.diff(radii) > 0):
            raise ValueError("chord_radii_m must contain 11 strictly increasing radii")
        if not 0.0 < self.contour_fraction < 1.0:
            raise ValueError("contour_fraction must be between zero and one")
        if self.interpolation_points < 2 * len(radii) + 1:
            raise ValueError("interpolation_points is too small for stable contour tracing")
        if self.fit_window_s <= 0.0 or self.fit_step_s <= 0.0:
            raise ValueError("fit_window_s and fit_step_s must be positive")
        if self.frequency_min_hz >= self.frequency_max_hz:
            raise ValueError("frequency_min_hz must be below frequency_max_hz")
        if not self.amplitude_min_m < self.amplitude_max_m:
            raise ValueError("invalid amplitude bounds")
        if not self.offset_min_m < self.offset_max_m:
            raise ValueError("invalid offset bounds")


@dataclass(frozen=True)
class ContourTrace:
    """PCHIP-derived radial observables at each analysed time."""

    time_s: np.ndarray
    inboard_radius_m: np.ndarray
    outboard_radius_m: np.ndarray
    peak_radius_m: np.ndarray
    peak_density: np.ndarray
    width_m: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class SineFitSeries:
    """Sliding sinusoid parameters and one-sigma uncertainty estimates."""

    center_time_s: np.ndarray
    amplitude_m: np.ndarray
    frequency_hz: np.ndarray
    phase_rad: np.ndarray
    offset_m: np.ndarray
    amplitude_std_m: np.ndarray
    frequency_std_hz: np.ndarray
    phase_std_rad: np.ndarray
    offset_std_m: np.ndarray
    amplitude_relative_uncertainty: np.ndarray
    frequency_relative_uncertainty: np.ndarray
    rmse_m: np.ndarray
    relative_rmse: np.ndarray
    r_squared: np.ndarray
    n_valid: np.ndarray
    fit_valid: np.ndarray


@dataclass(frozen=True)
class SnakeEvent:
    """A continuous interval of paper-compatible contour fits."""

    start_time_s: float
    end_time_s: float
    center_time_s: float
    duration_s: float
    frequency_hz: float
    frequency_std_hz: float
    inboard_amplitude_m: float
    outboard_amplitude_m: float
    mean_width_m: float
    inboard_offset_m: float
    outboard_offset_m: float
    mean_r_squared: float
    mean_relative_rmse: float
    n_windows: int
    quality_score: float


@dataclass(frozen=True)
class DetectionResult:
    """Full weak-teacher result, including auditable intermediate outputs."""

    config: DetectorConfig
    sample_rate_hz: float
    contours: ContourTrace
    inboard_fits: SineFitSeries
    outboard_fits: SineFitSeries
    candidate_mask: np.ndarray
    events: tuple[SnakeEvent, ...] = field(default_factory=tuple)


def _as_time_by_chord(data: np.ndarray, n_time: int) -> np.ndarray:
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"FIR data must be two-dimensional, got {values.shape}")
    if values.shape == (n_time, 11):
        return values
    if values.shape == (11, n_time):
        return values.T
    raise ValueError(
        f"FIR data must have shape ({n_time}, 11) or (11, {n_time}), got {values.shape}"
    )


def load_fir_hdf5(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``time`` and eleven-channel ``data`` arrays from an MST HDF5 shot."""

    import h5py

    shot_path = Path(path)
    with h5py.File(shot_path, "r") as handle:
        if "time" not in handle or "data" not in handle:
            raise KeyError(f"{shot_path} must contain 'time' and 'data' datasets")
        time_s = np.asarray(handle["time"], dtype=np.float64)
        data = np.asarray(handle["data"], dtype=np.float64)
    if time_s.ndim != 1 or len(time_s) < 2:
        raise ValueError("time must be a one-dimensional array with at least two samples")
    return time_s, _as_time_by_chord(data, len(time_s))


def _validate_time(time_s: np.ndarray) -> float:
    delta = np.diff(time_s)
    if not np.all(np.isfinite(time_s)) or not np.all(delta > 0.0):
        raise ValueError("time_s must be finite and strictly increasing")
    median_dt = float(np.median(delta))
    # The archived MST time axis is float32.  At the end of an 87 ms record,
    # quantisation makes adjacent 6 MHz intervals vary by roughly seven per
    # cent even though the acquisition clock itself is uniform.
    if np.max(np.abs(delta - median_dt)) > 0.08 * median_dt:
        raise ValueError("time_s must be approximately uniformly sampled")
    return 1.0 / median_dt


def resample_fir(
    time_s: np.ndarray,
    data: np.ndarray,
    target_sample_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Anti-alias and reduce FIR data without changing its density units."""

    time_s = np.asarray(time_s, dtype=np.float64)
    data = _as_time_by_chord(data, len(time_s))
    source_rate_hz = _validate_time(time_s)
    if source_rate_hz <= 1.02 * target_sample_rate_hz:
        return time_s.copy(), data.copy(), source_rate_hz

    ratio = Fraction(target_sample_rate_hz / source_rate_hz).limit_denominator(2048)
    up, down = ratio.numerator, ratio.denominator
    reduced = resample_poly(data, up, down, axis=0, padtype="line")
    effective_rate_hz = source_rate_hz * up / down
    reduced_time = time_s[0] + np.arange(len(reduced), dtype=float) / effective_rate_hz
    keep = reduced_time <= time_s[-1] + 0.25 / effective_rate_hz
    return reduced_time[keep], reduced[keep], effective_rate_hz


def _crossing_coordinate(
    grid_m: np.ndarray,
    profiles: np.ndarray,
    levels: np.ndarray,
    lower_indices: np.ndarray,
    upper_indices: np.ndarray,
) -> np.ndarray:
    row = np.arange(len(profiles))
    x0 = grid_m[lower_indices]
    x1 = grid_m[upper_indices]
    y0 = profiles[row, lower_indices]
    y1 = profiles[row, upper_indices]
    denominator = y1 - y0
    fraction = np.divide(
        levels - y0,
        denominator,
        out=np.full_like(levels, np.nan, dtype=float),
        where=np.abs(denominator) > np.finfo(float).eps,
    )
    return x0 + np.clip(fraction, 0.0, 1.0) * (x1 - x0)


def trace_density_contours(
    time_s: np.ndarray,
    data: np.ndarray,
    config: DetectorConfig = DetectorConfig(),
) -> ContourTrace:
    """Trace vectorised PCHIP 85 %-of-peak contours in physical major radius."""

    time_s = np.asarray(time_s, dtype=np.float64)
    data = _as_time_by_chord(data, len(time_s))
    chord_radii = np.asarray(config.chord_radii_m, dtype=float)
    grid_m = np.linspace(chord_radii[0], chord_radii[-1], config.interpolation_points)

    n_time = len(time_s)
    inboard = np.full(n_time, np.nan)
    outboard = np.full(n_time, np.nan)
    peak_radius = np.full(n_time, np.nan)
    peak_density = np.full(n_time, np.nan)

    for begin in range(0, n_time, config.interpolation_batch_size):
        end = min(n_time, begin + config.interpolation_batch_size)
        batch = data[begin:end]
        finite_rows = np.all(np.isfinite(batch), axis=1)
        if not finite_rows.any():
            continue

        valid_batch = batch[finite_rows]
        interpolator = PchipInterpolator(
            chord_radii,
            valid_batch,
            axis=1,
            extrapolate=False,
        )
        profiles = np.asarray(interpolator(grid_m), dtype=float)
        peak_index = np.argmax(profiles, axis=1)
        row = np.arange(len(profiles))
        maxima = profiles[row, peak_index]
        levels = config.contour_fraction * maxima
        grid_index = np.arange(len(grid_m))[None, :]

        below = profiles < levels[:, None]
        below_before = below & (grid_index < peak_index[:, None])
        last_below = np.max(np.where(below_before, grid_index, -1), axis=1)

        below_after = below & (grid_index > peak_index[:, None])
        first_below = np.min(
            np.where(below_after, grid_index, len(grid_m)),
            axis=1,
        )

        crossing_valid = (
            (maxima >= config.minimum_peak_density)
            & (last_below >= 0)
            & (first_below < len(grid_m))
        )
        safe_last = np.clip(last_below, 0, len(grid_m) - 2)
        safe_first = np.clip(first_below, 1, len(grid_m) - 1)
        left = _crossing_coordinate(
            grid_m,
            profiles,
            levels,
            safe_last,
            safe_last + 1,
        )
        right = _crossing_coordinate(
            grid_m,
            profiles,
            levels,
            safe_first - 1,
            safe_first,
        )
        left[~crossing_valid] = np.nan
        right[~crossing_valid] = np.nan

        destination = begin + np.flatnonzero(finite_rows)
        inboard[destination] = left
        outboard[destination] = right
        peak_radius[destination] = grid_m[peak_index]
        peak_density[destination] = maxima

    width = outboard - inboard
    valid = (
        np.isfinite(inboard)
        & np.isfinite(outboard)
        & np.isfinite(peak_radius)
        & (width > 0.0)
    )
    return ContourTrace(
        time_s=time_s,
        inboard_radius_m=inboard,
        outboard_radius_m=outboard,
        peak_radius_m=peak_radius,
        peak_density=peak_density,
        width_m=width,
        valid=valid,
    )


def _linear_sinusoid_fit(
    values: np.ndarray,
    relative_time_s: np.ndarray,
    frequency_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    angle = 2.0 * np.pi * frequency_hz * relative_time_s
    design = np.column_stack((np.sin(angle), np.cos(angle), np.ones_like(angle)))
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    fitted = design @ coefficients
    residual = values - fitted
    return coefficients, residual, float(residual @ residual)


def _empty_fit_series(center_time_s: np.ndarray) -> SineFitSeries:
    size = len(center_time_s)
    nan = np.full(size, np.nan)
    return SineFitSeries(
        center_time_s=center_time_s,
        amplitude_m=nan.copy(),
        frequency_hz=nan.copy(),
        phase_rad=nan.copy(),
        offset_m=nan.copy(),
        amplitude_std_m=nan.copy(),
        frequency_std_hz=nan.copy(),
        phase_std_rad=nan.copy(),
        offset_std_m=nan.copy(),
        amplitude_relative_uncertainty=nan.copy(),
        frequency_relative_uncertainty=nan.copy(),
        rmse_m=nan.copy(),
        relative_rmse=nan.copy(),
        r_squared=nan.copy(),
        n_valid=np.zeros(size, dtype=int),
        fit_valid=np.zeros(size, dtype=bool),
    )


def fit_sliding_sinusoids(
    time_s: np.ndarray,
    radius_m: np.ndarray,
    config: DetectorConfig = DetectorConfig(),
) -> SineFitSeries:
    """Fit ``R-R0 = A sin(2 pi f t + phase) + C`` in sliding windows."""

    time_s = np.asarray(time_s, dtype=float)
    radius_m = np.asarray(radius_m, dtype=float)
    if time_s.shape != radius_m.shape:
        raise ValueError("time_s and radius_m must have the same shape")
    sample_rate_hz = _validate_time(time_s)
    window_samples = max(8, int(round(config.fit_window_s * sample_rate_hz)))
    step_samples = max(1, int(round(config.fit_step_s * sample_rate_hz)))
    if len(radius_m) < window_samples:
        return _empty_fit_series(np.empty(0, dtype=float))

    starts = np.arange(0, len(radius_m) - window_samples + 1, step_samples)
    centers = starts + (window_samples - 1) / 2.0
    center_time_s = np.interp(centers, np.arange(len(time_s)), time_s)
    result = _empty_fit_series(center_time_s)
    windows = sliding_window_view(radius_m - config.major_radius_m, window_samples)[starts]
    finite = np.isfinite(windows)
    n_valid = finite.sum(axis=1)
    minimum_valid = int(np.ceil(config.minimum_valid_fraction * window_samples))
    usable = n_valid >= max(5, minimum_valid)
    if not usable.any():
        return SineFitSeries(**{**result.__dict__, "n_valid": n_valid})

    frequencies = np.arange(
        config.frequency_min_hz,
        config.frequency_max_hz + 0.5 * config.frequency_grid_step_hz,
        config.frequency_grid_step_hz,
    )
    relative_full = (
        np.arange(window_samples, dtype=float) - 0.5 * (window_samples - 1)
    ) / sample_rate_hz

    amplitude = result.amplitude_m.copy()
    frequency = result.frequency_hz.copy()
    phase = result.phase_rad.copy()
    offset = result.offset_m.copy()
    amplitude_std = result.amplitude_std_m.copy()
    frequency_std = result.frequency_std_hz.copy()
    phase_std = result.phase_std_rad.copy()
    offset_std = result.offset_std_m.copy()
    amp_rel_unc = result.amplitude_relative_uncertainty.copy()
    freq_rel_unc = result.frequency_relative_uncertainty.copy()
    rmse = result.rmse_m.copy()
    relative_rmse = result.relative_rmse.copy()
    r_squared = result.r_squared.copy()
    fit_valid = result.fit_valid.copy()

    for window_index in np.flatnonzero(usable):
        valid = finite[window_index]
        values = windows[window_index, valid]
        relative_time = relative_full[valid]

        grid_rss = np.empty(len(frequencies), dtype=float)
        for frequency_index, candidate_frequency in enumerate(frequencies):
            _, _, grid_rss[frequency_index] = _linear_sinusoid_fit(
                values,
                relative_time,
                candidate_frequency,
            )
        best_grid_index = int(np.argmin(grid_rss))
        best_grid_frequency = frequencies[best_grid_index]
        lower = max(
            config.frequency_min_hz,
            best_grid_frequency - config.frequency_grid_step_hz,
        )
        upper = min(
            config.frequency_max_hz,
            best_grid_frequency + config.frequency_grid_step_hz,
        )

        def objective(candidate_frequency: float) -> float:
            return _linear_sinusoid_fit(values, relative_time, candidate_frequency)[2]

        if upper > lower:
            refined = minimize_scalar(
                objective,
                bounds=(lower, upper),
                method="bounded",
                options={"xatol": config.frequency_refine_tolerance_hz},
            )
            best_frequency = float(refined.x) if refined.success else float(best_grid_frequency)
        else:
            best_frequency = float(best_grid_frequency)

        coefficients, residual, rss = _linear_sinusoid_fit(
            values,
            relative_time,
            best_frequency,
        )
        sine_coefficient, cosine_coefficient, fitted_offset = coefficients
        fitted_amplitude = float(np.hypot(sine_coefficient, cosine_coefficient))
        fitted_phase = float(np.arctan2(cosine_coefficient, sine_coefficient))
        fitted_values = values - residual
        dof = max(1, len(values) - 4)
        residual_variance = rss / dof

        angle = 2.0 * np.pi * best_frequency * relative_time + fitted_phase
        jacobian = np.column_stack(
            (
                np.sin(angle),
                fitted_amplitude * np.cos(angle) * 2.0 * np.pi * relative_time,
                fitted_amplitude * np.cos(angle),
                np.ones_like(angle),
            )
        )
        covariance = residual_variance * np.linalg.pinv(jacobian.T @ jacobian)
        standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        total_sum_squares = float(np.sum((values - values.mean()) ** 2))
        fitted_rmse = float(np.sqrt(rss / len(values)))

        amplitude[window_index] = fitted_amplitude
        frequency[window_index] = best_frequency
        phase[window_index] = fitted_phase
        offset[window_index] = fitted_offset
        amplitude_std[window_index] = standard_errors[0]
        frequency_std[window_index] = standard_errors[1]
        phase_std[window_index] = standard_errors[2]
        offset_std[window_index] = standard_errors[3]
        amp_rel_unc[window_index] = standard_errors[0] / max(fitted_amplitude, 1.0e-12)
        freq_rel_unc[window_index] = standard_errors[1] / max(best_frequency, 1.0e-12)
        rmse[window_index] = fitted_rmse
        relative_rmse[window_index] = fitted_rmse / max(fitted_amplitude, 1.0e-12)
        r_squared[window_index] = (
            1.0 - rss / total_sum_squares if total_sum_squares > 0.0 else np.nan
        )
        fit_valid[window_index] = bool(
            np.all(np.isfinite(standard_errors))
            and np.isfinite(fitted_amplitude)
            and np.isfinite(best_frequency)
            and np.isfinite(fitted_offset)
            and np.all(np.isfinite(fitted_values))
        )

    return SineFitSeries(
        center_time_s=center_time_s,
        amplitude_m=amplitude,
        frequency_hz=frequency,
        phase_rad=phase,
        offset_m=offset,
        amplitude_std_m=amplitude_std,
        frequency_std_hz=frequency_std,
        phase_std_rad=phase_std,
        offset_std_m=offset_std,
        amplitude_relative_uncertainty=amp_rel_unc,
        frequency_relative_uncertainty=freq_rel_unc,
        rmse_m=rmse,
        relative_rmse=relative_rmse,
        r_squared=r_squared,
        n_valid=n_valid,
        fit_valid=fit_valid,
    )


def _wrapped_phase_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.abs(np.angle(np.exp(1j * (first - second))))


def paper_candidate_mask(
    inboard: SineFitSeries,
    outboard: SineFitSeries,
    config: DetectorConfig = DetectorConfig(),
) -> np.ndarray:
    """Apply published physical bounds plus auditable fit-quality constraints."""

    if not np.array_equal(inboard.center_time_s, outboard.center_time_s):
        raise ValueError("inboard and outboard fit windows do not align")
    mean_frequency = 0.5 * (inboard.frequency_hz + outboard.frequency_hz)
    frequency_disagreement = np.abs(inboard.frequency_hz - outboard.frequency_hz) / np.maximum(
        mean_frequency,
        1.0,
    )
    phase_disagreement = _wrapped_phase_difference(inboard.phase_rad, outboard.phase_rad)

    conditions = (
        inboard.fit_valid,
        outboard.fit_valid,
        inboard.amplitude_m >= config.amplitude_min_m,
        inboard.amplitude_m <= config.amplitude_max_m,
        outboard.amplitude_m >= config.amplitude_min_m,
        outboard.amplitude_m <= config.amplitude_max_m,
        inboard.offset_m >= config.offset_min_m,
        inboard.offset_m <= config.offset_max_m,
        outboard.offset_m >= config.offset_min_m,
        outboard.offset_m <= config.offset_max_m,
        inboard.amplitude_relative_uncertainty
        <= config.maximum_amplitude_relative_uncertainty,
        outboard.amplitude_relative_uncertainty
        <= config.maximum_amplitude_relative_uncertainty,
        inboard.frequency_relative_uncertainty
        <= config.maximum_frequency_relative_uncertainty,
        outboard.frequency_relative_uncertainty
        <= config.maximum_frequency_relative_uncertainty,
        inboard.relative_rmse <= config.maximum_relative_rmse,
        outboard.relative_rmse <= config.maximum_relative_rmse,
        inboard.r_squared >= config.minimum_r_squared,
        outboard.r_squared >= config.minimum_r_squared,
        frequency_disagreement <= config.maximum_frequency_disagreement_fraction,
        phase_disagreement <= config.maximum_phase_disagreement_rad,
    )
    return np.logical_and.reduce(conditions)


def _robust_location(values: np.ndarray, uncertainties: np.ndarray | None = None) -> float:
    finite = np.isfinite(values)
    if uncertainties is not None:
        finite &= np.isfinite(uncertainties) & (uncertainties > 0.0)
    if not finite.any():
        return float("nan")
    selected = values[finite]
    if uncertainties is None:
        return float(np.median(selected))
    weights = 1.0 / np.maximum(uncertainties[finite] ** 2, 1.0e-12)
    return float(np.sum(weights * selected) / np.sum(weights))


def extract_events(
    candidate_mask: np.ndarray,
    inboard: SineFitSeries,
    outboard: SineFitSeries,
    contours: ContourTrace,
    config: DetectorConfig = DetectorConfig(),
) -> tuple[SnakeEvent, ...]:
    """Merge continuous qualifying windows and summarize their physical parameters."""

    candidate_indices = np.flatnonzero(candidate_mask)
    if not len(candidate_indices):
        return ()
    times = inboard.center_time_s
    split_at = np.flatnonzero(
        np.diff(times[candidate_indices])
        > config.fit_step_s + config.maximum_event_gap_s + 1.0e-12
    ) + 1
    groups = np.split(candidate_indices, split_at)
    events: list[SnakeEvent] = []

    for indices in groups:
        if len(indices) < config.minimum_event_windows:
            continue
        first_center = float(times[indices[0]])
        last_center = float(times[indices[-1]])
        padding = 0.5 * config.fit_window_s if config.pad_events_by_half_window else 0.0
        start_time = max(float(contours.time_s[0]), first_center - padding)
        end_time = min(float(contours.time_s[-1]), last_center + padding)
        duration = end_time - start_time
        if duration < config.minimum_event_duration_s:
            continue

        # Report the event's mean instantaneous frequency.  Its uncertainty
        # includes both local fit covariance and genuine within-event drift;
        # the latter is visible in the published example and must not be
        # hidden by inverse-variance weighting of the quietest windows.
        window_frequency = 0.5 * (
            inboard.frequency_hz[indices] + outboard.frequency_hz[indices]
        )
        window_frequency_variance = 0.25 * (
            inboard.frequency_std_hz[indices] ** 2
            + outboard.frequency_std_hz[indices] ** 2
        )
        event_frequency = float(np.nanmean(window_frequency))
        event_frequency_std = float(
            np.sqrt(
                np.nanvar(window_frequency)
                + np.nanmedian(window_frequency_variance)
            )
        )

        interval = (contours.time_s >= start_time) & (contours.time_s <= end_time)
        mean_width = float(np.nanmedian(contours.width_m[interval]))
        mean_r_squared = float(
            np.nanmean(
                np.concatenate((inboard.r_squared[indices], outboard.r_squared[indices]))
            )
        )
        mean_relative_rmse = float(
            np.nanmean(
                np.concatenate(
                    (inboard.relative_rmse[indices], outboard.relative_rmse[indices])
                )
            )
        )
        uncertainty_quality = np.nanmean(
            np.concatenate(
                (
                    inboard.amplitude_relative_uncertainty[indices],
                    outboard.amplitude_relative_uncertainty[indices],
                    inboard.frequency_relative_uncertainty[indices],
                    outboard.frequency_relative_uncertainty[indices],
                )
            )
        )
        quality_score = float(
            np.clip(mean_r_squared, 0.0, 1.0)
            * np.exp(-max(mean_relative_rmse, 0.0))
            * np.exp(-5.0 * max(float(uncertainty_quality), 0.0))
        )
        events.append(
            SnakeEvent(
                start_time_s=start_time,
                end_time_s=end_time,
                center_time_s=0.5 * (start_time + end_time),
                duration_s=duration,
                frequency_hz=event_frequency,
                frequency_std_hz=event_frequency_std,
                inboard_amplitude_m=float(np.median(inboard.amplitude_m[indices])),
                outboard_amplitude_m=float(np.median(outboard.amplitude_m[indices])),
                mean_width_m=mean_width,
                inboard_offset_m=float(np.median(inboard.offset_m[indices])),
                outboard_offset_m=float(np.median(outboard.offset_m[indices])),
                mean_r_squared=mean_r_squared,
                mean_relative_rmse=mean_relative_rmse,
                n_windows=len(indices),
                quality_score=quality_score,
            )
        )
    return tuple(events)


def detect_density_snakes(
    time_s: np.ndarray,
    data: np.ndarray,
    config: DetectorConfig = DetectorConfig(),
) -> DetectionResult:
    """Run the complete paper-based weak-teacher detector."""

    reduced_time, reduced_data, sample_rate_hz = resample_fir(
        time_s,
        data,
        config.target_sample_rate_hz,
    )
    contours = trace_density_contours(reduced_time, reduced_data, config)
    inboard = fit_sliding_sinusoids(reduced_time, contours.inboard_radius_m, config)
    outboard = fit_sliding_sinusoids(reduced_time, contours.outboard_radius_m, config)
    candidate_mask = paper_candidate_mask(inboard, outboard, config)
    events = extract_events(candidate_mask, inboard, outboard, contours, config)
    return DetectionResult(
        config=config,
        sample_rate_hz=sample_rate_hz,
        contours=contours,
        inboard_fits=inboard,
        outboard_fits=outboard,
        candidate_mask=candidate_mask,
        events=events,
    )


def event_overlaps(event: SnakeEvent, start_time_s: float, end_time_s: float) -> bool:
    """Return whether an event has positive-duration overlap with an interval."""

    return min(event.end_time_s, end_time_s) > max(event.start_time_s, start_time_s)


def events_as_dicts(events: Iterable[SnakeEvent]) -> list[dict[str, float | int]]:
    return [asdict(event) for event in events]


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path, help="MST FIR HDF5 file")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--target-rate-hz",
        type=float,
        default=DetectorConfig.target_sample_rate_hz,
        help="anti-aliased working sample rate",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_argument_parser().parse_args(argv)
    time_s, data = load_fir_hdf5(args.shot)
    config = DetectorConfig(target_sample_rate_hz=args.target_rate_hz)
    result = detect_density_snakes(time_s, data, config)
    payload = {
        "shot": str(args.shot),
        "sample_rate_hz": result.sample_rate_hz,
        "candidate_windows": int(result.candidate_mask.sum()),
        "events": events_as_dicts(result.events),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"{args.shot.name}: {len(result.events)} event(s)")
        for event in result.events:
            print(
                f"  {1e3 * event.start_time_s:8.3f}--"
                f"{1e3 * event.end_time_s:8.3f} ms  "
                f"f={event.frequency_hz:7.1f} +/- {event.frequency_std_hz:5.1f} Hz  "
                f"A-={event.inboard_amplitude_m:.4f} m  "
                f"A+={event.outboard_amplitude_m:.4f} m  "
                f"quality={event.quality_score:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
