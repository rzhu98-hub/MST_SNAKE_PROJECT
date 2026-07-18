"""Focused tests for the independent Schmall-paper weak teacher."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from paper_detector import (  # noqa: E402
    DEFAULT_CHORD_RADII_M,
    DetectorConfig,
    detect_density_snakes,
    event_overlaps,
    load_fir_hdf5,
    trace_density_contours,
)


def synthetic_fir(
    *,
    sample_rate_hz: float = 50_000.0,
    duration_s: float = 0.020,
    event_start_s: float = 0.006,
    event_end_s: float = 0.012,
    frequency_hz: float = 1_500.0,
    amplitude_m: float = 0.075,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_s = np.arange(int(round(duration_s * sample_rate_hz))) / sample_rate_hz
    active = (time_s >= event_start_s) & (time_s <= event_end_s)
    taper = np.zeros_like(time_s)
    taper[active] = 1.0
    center_m = 1.5 + taper * amplitude_m * np.sin(2.0 * np.pi * frequency_hz * time_s)
    chord_radii = np.asarray(DEFAULT_CHORD_RADII_M)
    radial_sigma_m = 0.22
    density = 0.52 * np.exp(
        -0.5 * ((chord_radii[None, :] - center_m[:, None]) / radial_sigma_m) ** 2
    )
    density += 0.015 * (1.0 - ((chord_radii[None, :] - 1.5) / 0.52) ** 2)
    return time_s, density, center_m


class ContourTests(unittest.TestCase):
    def test_vectorized_pchip_contours_track_a_moving_peak(self) -> None:
        time_s, density, center_m = synthetic_fir(duration_s=0.004, event_start_s=0.0, event_end_s=1.0)
        config = DetectorConfig(minimum_peak_density=0.05)
        contours = trace_density_contours(time_s, density, config)

        recovered_center = 0.5 * (
            contours.inboard_radius_m + contours.outboard_radius_m
        )
        self.assertTrue(contours.valid.all())
        self.assertLess(float(np.sqrt(np.mean((recovered_center - center_m) ** 2))), 0.004)
        self.assertTrue(np.all(contours.width_m > 0.0))
        self.assertGreater(float(np.median(contours.peak_density)), 0.45)


class SyntheticDetectionTests(unittest.TestCase):
    def test_detector_recovers_synthetic_event_in_physical_units(self) -> None:
        time_s, density, _ = synthetic_fir()
        config = DetectorConfig(
            minimum_peak_density=0.05,
            maximum_amplitude_relative_uncertainty=0.20,
            maximum_frequency_relative_uncertainty=0.20,
        )
        result = detect_density_snakes(time_s, density, config)
        matching = [
            event
            for event in result.events
            if event_overlaps(event, 0.006, 0.012)
            and 1_300.0 <= event.frequency_hz <= 1_700.0
        ]
        self.assertTrue(matching, result.events)
        event = max(matching, key=lambda item: item.duration_s)
        self.assertAlmostEqual(event.inboard_amplitude_m, 0.075, delta=0.025)
        self.assertAlmostEqual(event.outboard_amplitude_m, 0.075, delta=0.025)
        self.assertGreater(event.n_windows, 4)


class PublishedShotIntegrationTests(unittest.TestCase):
    SHOT_PATH = PROJECT_ROOT.parent / "fir_snakes" / "fir_1201103019.hdf5"

    @unittest.skipUnless(SHOT_PATH.exists(), "canonical FIR shot is not available")
    def test_published_shot_event_overlaps_figure_interval(self) -> None:
        time_s, density = load_fir_hdf5(self.SHOT_PATH)
        result = detect_density_snakes(time_s, density)
        matching = [
            event
            for event in result.events
            if event_overlaps(event, 0.014, 0.017375)
            and 1_200.0 <= event.frequency_hz <= 1_800.0
        ]
        self.assertTrue(
            matching,
            "Expected a ~1.5 kHz event overlapping 14--17.375 ms; "
            f"got {result.events}",
        )
        event = max(matching, key=lambda item: item.n_windows)
        self.assertAlmostEqual(event.start_time_s * 1e3, 14.0, delta=0.6)
        self.assertAlmostEqual(event.end_time_s * 1e3, 17.375, delta=0.7)
        self.assertAlmostEqual(event.frequency_hz, 1_500.0, delta=350.0)
        self.assertGreater(event.frequency_std_hz, 0.0)


if __name__ == "__main__":
    unittest.main()
