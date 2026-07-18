import unittest

import numpy as np

from event_characterization import (
    DENSITY_CRASH_PROXY_CAVEAT,
    DensityCrashProxy,
    block_bootstrap_trend,
    characterize_detection_result,
    detect_density_crash_proxies,
    weighted_linear_trend,
)
from paper_detector import (
    ContourTrace,
    DetectionResult,
    DetectorConfig,
    SineFitSeries,
    SnakeEvent,
)


def _fit_series(times, frequency, amplitude):
    n = len(times)
    frequency = np.asarray(frequency, dtype=float)
    amplitude = np.broadcast_to(amplitude, (n,)).astype(float).copy()
    ones = np.ones(n, dtype=float)
    return SineFitSeries(
        center_time_s=times,
        amplitude_m=amplitude,
        frequency_hz=frequency,
        phase_rad=np.zeros(n),
        offset_m=np.zeros(n),
        amplitude_std_m=0.002 * ones,
        frequency_std_hz=20.0 * ones,
        phase_std_rad=0.02 * ones,
        offset_std_m=0.002 * ones,
        amplitude_relative_uncertainty=0.03 * ones,
        frequency_relative_uncertainty=0.01 * ones,
        rmse_m=0.01 * ones,
        relative_rmse=0.15 * ones,
        r_squared=0.90 * ones,
        n_valid=np.full(n, 50),
        fit_valid=np.ones(n, dtype=bool),
    )


def _synthetic_result():
    contour_time = np.arange(0.0, 0.010, 20e-6)
    fit_times = np.arange(0.002, 0.00801, 0.0001)
    frequency = 1800.0 + 100_000.0 * (fit_times - 0.0045)
    inboard = _fit_series(fit_times, frequency, 0.060)
    outboard = _fit_series(fit_times, frequency + 10.0, 0.080)
    candidate = (fit_times >= 0.003) & (fit_times <= 0.006)
    contours = ContourTrace(
        time_s=contour_time,
        inboard_radius_m=np.full(len(contour_time), 1.40),
        outboard_radius_m=np.full(len(contour_time), 1.60),
        peak_radius_m=np.full(len(contour_time), 1.50),
        peak_density=np.ones(len(contour_time)),
        width_m=np.full(len(contour_time), 0.20),
        valid=np.ones(len(contour_time), dtype=bool),
    )
    event = SnakeEvent(
        start_time_s=0.0025,
        end_time_s=0.0065,
        center_time_s=0.0045,
        duration_s=0.004,
        frequency_hz=1805.0,
        frequency_std_hz=100.0,
        inboard_amplitude_m=0.060,
        outboard_amplitude_m=0.080,
        mean_width_m=0.20,
        inboard_offset_m=0.0,
        outboard_offset_m=0.0,
        mean_r_squared=0.90,
        mean_relative_rmse=0.15,
        n_windows=int(candidate.sum()),
        quality_score=0.70,
    )
    return DetectionResult(
        config=DetectorConfig(),
        sample_rate_hz=50_000.0,
        contours=contours,
        inboard_fits=inboard,
        outboard_fits=outboard,
        candidate_mask=candidate,
        events=(event,),
    )


class TestTrendUncertainty(unittest.TestCase):
    def test_weighted_trend_recovers_known_drift(self):
        time = np.linspace(0.010, 0.014, 30)
        values = 1500.0 - 120_000.0 * (time - time.mean())
        trend = weighted_linear_trend(time, values, np.full(len(time), 15.0))
        self.assertAlmostEqual(trend.value_at_mean_time, 1500.0, places=8)
        self.assertAlmostEqual(trend.slope_per_s, -120_000.0, places=5)
        self.assertAlmostEqual(trend.r_squared, 1.0, places=10)

    def test_block_bootstrap_is_deterministic_and_ordered(self):
        rng = np.random.default_rng(4)
        time = np.linspace(0.0, 0.004, 35)
        values = 1700.0 + 50_000.0 * time + rng.normal(0.0, 8.0, len(time))
        first = block_bootstrap_trend(time, values, n_bootstrap=80, seed=9)
        second = block_bootstrap_trend(time, values, n_bootstrap=80, seed=9)
        self.assertEqual(first, second)
        self.assertLess(first["mean_ci_low"], first["mean_ci_high"])
        self.assertLess(first["slope_ci_low_per_s"], first["slope_ci_high_per_s"])


class TestCrashProxy(unittest.TestCase):
    def test_detects_synthetic_drop_but_does_not_call_it_sawtooth(self):
        time = np.arange(-0.002, 0.020, 20e-6)
        density = np.where(time >= 0.0, 1.0, 0.0)
        drop = time >= 0.010
        density[drop] = 0.72 + 0.28 * (
            1.0 - np.exp(-(time[drop] - 0.010) / 0.0008)
        )
        data = density[:, None] * np.linspace(0.8, 1.2, 11)[None, :]
        proxies = detect_density_crash_proxies(time, data)
        self.assertTrue(any(abs(proxy.time_s - 0.010) < 0.0004 for proxy in proxies))
        self.assertTrue(all("not a confirmed sawtooth" in proxy.interpretation_caveat for proxy in proxies))
        self.assertIn("not a confirmed sawtooth", DENSITY_CRASH_PROXY_CAVEAT)

    def test_in_plasma_edge_guard_excludes_startup_and_termination(self):
        time = np.arange(-0.002, 0.022, 20e-6)
        density = np.zeros_like(time)
        in_plasma = (time >= 0.0) & (time < 0.020)
        density[in_plasma] = 1.0
        # A real test target well inside the discharge.
        internal = time >= 0.010
        density[internal & in_plasma] = 0.72 + 0.28 * (
            1.0
            - np.exp(
                -(time[internal & in_plasma] - 0.010) / 0.0008
            )
        )
        # A sharp early dip that lies inside the explicit 1 ms edge guard.
        early = (time >= 0.00020) & (time < 0.00035)
        density[early] = 0.55
        data = density[:, None] * np.linspace(0.8, 1.2, 11)[None, :]
        proxies = detect_density_crash_proxies(time, data)
        self.assertTrue(any(abs(proxy.time_s - 0.010) < 0.0004 for proxy in proxies))
        self.assertTrue(all(proxy.time_s >= 0.004 for proxy in proxies))
        self.assertTrue(all(proxy.time_s <= 0.016 for proxy in proxies))

    def test_event_characterization_includes_proxy_containment_and_physics(self):
        result = _synthetic_result()
        proxy = DensityCrashProxy(
            proxy_index=0,
            time_s=0.0045,
            fractional_drop=0.2,
            absolute_drop=0.2,
            pre_density=1.0,
            post_density=0.8,
            prominence=0.15,
            detection_threshold=0.05,
            recovery_time_ms=0.8,
            stability_fraction=1.0,
        )
        rows = characterize_detection_result(
            "synthetic", result, (proxy,), bootstrap_samples=40, seed=5
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertAlmostEqual(row["duration_ms"], 4.0)
        self.assertAlmostEqual(row["frequency_drift_hz_per_ms"], 100.0, places=5)
        self.assertAlmostEqual(row["contour_width_median_m"], 0.20)
        self.assertEqual(row["density_crash_proxy_count"], 1)
        self.assertEqual(row["event_contour_present_both_sides_fraction"], 1.0)
        self.assertGreater(row["estimated_rotation_cycles"], 7.0)


if __name__ == "__main__":
    unittest.main()
