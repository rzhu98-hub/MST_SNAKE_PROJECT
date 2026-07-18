import unittest
from unittest.mock import patch

import numpy as np

from paper_detector import DetectorConfig
from training_v3 import intervals_from_centre_predictions
from synthetic_benchmark import (
    ALL_SCENARIOS,
    _temporal_event_summary,
    benchmark_cases,
    generate_synthetic_case,
)


class SyntheticGeneratorTests(unittest.TestCase):
    def test_all_scenarios_are_finite_and_reproducible(self):
        for scenario in ALL_SCENARIOS:
            first = generate_synthetic_case(scenario, seed=19)
            second = generate_synthetic_case(scenario, seed=19)
            self.assertEqual(first.density.shape[1], 11)
            self.assertEqual(len(first.time_s), len(first.density))
            self.assertTrue(np.isfinite(first.density).all())
            np.testing.assert_array_equal(first.density, second.density)
            expected = (
                True
                if scenario.startswith("snake_")
                else None
                if scenario == "phase_gradient_wave"
                else False
            )
            self.assertEqual(first.truth.has_snake, expected)

    def test_clean_snake_has_known_interval_and_motion(self):
        case = generate_synthetic_case("snake_clean", seed=3)
        self.assertTrue(case.truth.has_snake)
        self.assertLess(case.truth.event_start_s, case.truth.event_end_s)
        self.assertGreater(case.truth.radial_amplitude_m, 0.02)
        self.assertGreater(case.truth.frequency_hz, 500.0)
        self.assertIsNotNone(case.truth.mean_frequency_hz)

    def test_benchmark_keeps_synthetic_status_explicit(self):
        cases = [
            generate_synthetic_case("snake_clean", seed=4),
            generate_synthetic_case("quiet", seed=5),
        ]
        config = DetectorConfig(
            interpolation_points=301,
            target_sample_rate_hz=25_000.0,
            fit_step_s=0.20e-3,
        )
        result = benchmark_cases(cases, detector_config=config)
        self.assertEqual(result["n_cases"], 2)
        self.assertIn("not experimental", result["scientific_status"])
        self.assertEqual(result["scenario_summary"]["quiet"]["n_cases"], 1)
        self.assertTrue(
            result["scenario_summary"]["snake_clean"]["truth_positive"]
        )
        self.assertEqual(
            result["teacher_any_presence_detection"]["n_evaluable"], 2
        )
        self.assertEqual(
            result["teacher_temporal_event_detection"]["event_iou_threshold"],
            0.5,
        )
        self.assertEqual(
            set(result["teacher_temporal_event_iou_curve"]),
            {"0.1", "0.3", "0.5", "0.7"},
        )
        rows = {row["scenario"]: row for row in result["cases"]}
        self.assertTrue(rows["snake_clean"]["teacher_any_presence_positive"])
        self.assertFalse(rows["quiet"]["teacher_any_presence_positive"])
        self.assertTrue(rows["snake_clean"]["teacher_temporal_match_iou_0_5"])
        self.assertGreater(rows["snake_clean"]["teacher_best_iou"], 0.50)
        self.assertEqual(
            {row["scenario"] for row in result["cases"]},
            {"snake_clean", "quiet"},
        )

    def test_temporal_metrics_count_every_unmatched_false_interval(self):
        rows = [
            {
                "truth_positive": True,
                "truth_event_interval_s": (0.0, 1.0),
                "teacher_intervals_s": [(0.0, 1.0), (2.0, 3.0)],
            },
            {
                "truth_positive": True,
                "truth_event_interval_s": (10.0, 11.0),
                "teacher_intervals_s": [(12.0, 13.0)],
            },
            {
                "truth_positive": False,
                "truth_event_interval_s": None,
                "teacher_intervals_s": [(4.0, 5.0), (6.0, 7.0)],
            },
            {
                "truth_positive": None,
                "truth_event_interval_s": None,
                "teacher_intervals_s": [(8.0, 9.0)],
            },
        ]
        summary = _temporal_event_summary(
            rows,
            "teacher",
            iou_threshold=0.5,
        )
        self.assertEqual(summary["n_true_events"], 2)
        self.assertEqual(summary["n_predicted_intervals"], 5)
        self.assertEqual(summary["n_matched_events"], 1)
        self.assertEqual(summary["missed_true_events"], 1)
        self.assertEqual(summary["unmatched_false_intervals"], 4)
        self.assertEqual(summary["false_intervals_on_negative_cases"], 2)
        self.assertEqual(summary["unmatched_intervals_on_positive_cases"], 2)
        self.assertEqual(summary["n_ambiguous_cases_excluded"], 1)

    def test_cnn_presence_does_not_substitute_for_temporal_match(self):
        case = generate_synthetic_case("snake_clean", seed=12)
        config = DetectorConfig(
            interpolation_points=301,
            target_sample_rate_hz=25_000.0,
            fit_step_s=0.20e-3,
        )

        def all_positive(_model, features, **_kwargs):
            return np.full(len(features), 0.9, dtype=np.float64)

        with patch(
            "synthetic_benchmark.predict_probabilities_batched",
            side_effect=all_positive,
        ) as predict, patch(
            "synthetic_benchmark.intervals_from_centre_predictions",
            wraps=intervals_from_centre_predictions,
        ) as intervals:
            result = benchmark_cases(
                [case],
                detector_config=config,
                model=object(),
                cnn_threshold=0.5,
                cnn_minimum_event_duration_s=0.0025,
                cnn_score_calibration_slope=2.5,
                cnn_score_calibration_intercept=-0.75,
            )
        self.assertEqual(result["cnn_any_presence_detection"]["tp"], 1)
        self.assertEqual(result["cnn_temporal_event_detection"]["n_matched_events"], 0)
        self.assertEqual(
            result["cnn_temporal_event_detection"]["unmatched_false_intervals"],
            1,
        )
        self.assertEqual(predict.call_args.kwargs["score_slope"], 2.5)
        self.assertEqual(predict.call_args.kwargs["score_intercept"], -0.75)
        self.assertEqual(intervals.call_args.kwargs["min_duration_s"], 0.0025)


if __name__ == "__main__":
    unittest.main()
