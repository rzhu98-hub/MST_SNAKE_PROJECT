from __future__ import annotations

import sys
import unittest
from pathlib import Path

import matplotlib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v3_pipeline import TRAINING_REPORT_SCHEMA, WEAK_LABEL_SCHEMA  # noqa: E402
from visualize_v3 import (  # noqa: E402
    intervals_to_ms_bars,
    parse_frozen_inference_config,
    weak_teacher_intervals_for_shot,
)


def _report(threshold=0.25):
    return {
        "schema": TRAINING_REPORT_SCHEMA,
        "decision_threshold": threshold,
        "model": {"class": "SnakeCNNV3"},
        "window_config": {
            "sample_rate_hz": 20_000.0,
            "window_ms": 6.0,
            "stride_ms": 0.25,
        },
        "postprocessing_config": {"minimum_event_duration_s": 0.001},
        "publication_positive_evaluation": {
            "shot_id": "fir_1201103019",
            "decision_threshold": threshold,
        },
    }


def _metadata(threshold=0.25):
    return {
        "schema_version": 2,
        "model_class": "SnakeCNNV3",
        "decision_threshold": threshold,
        "window_config": {
            "sample_rate_hz": 20_000.0,
            "window_ms": 6.0,
            "stride_ms": 0.25,
        },
        "postprocessing_config": {"minimum_event_duration_s": 0.001},
        "preprocessing_config": {
            "baseline_end_s": 0.0,
            "scale_percentile": 95.0,
            "plasma_fraction": 0.15,
            "clip_range": [-0.5, 3.0],
        },
        "score_calibration": {
            "method": "platt_sigmoid_v1",
            "slope": 1.25,
            "intercept": -0.5,
        },
        "reference_provenance": {
            "canonical_annotations_sha256": "a" * 64,
            "publication_anchor": {
                "shot_id": "fir_1201103019",
                "start_s": 0.014,
                "end_s": 0.017375,
                "fir_numerical_sha256": "b" * 64,
            },
        },
    }


class VisualizeV3HelperTests(unittest.TestCase):
    def test_module_forces_noninteractive_agg_backend(self):
        self.assertIn("agg", matplotlib.get_backend().lower())

    def test_frozen_config_requires_report_checkpoint_agreement(self):
        config = parse_frozen_inference_config(_report(), _metadata())

        self.assertEqual(config.shot_id, "fir_1201103019")
        self.assertEqual(config.threshold, 0.25)
        self.assertEqual(config.sample_rate_hz, 20_000.0)
        self.assertEqual(config.clip_range, (-0.5, 3.0))
        self.assertEqual(config.minimum_event_duration_s, 0.001)
        self.assertEqual(config.score_calibration, {"slope": 1.25, "intercept": -0.5})

        with self.assertRaisesRegex(ValueError, "thresholds disagree"):
            parse_frozen_inference_config(_report(0.25), _metadata(0.30))

    def test_publication_threshold_cannot_drift(self):
        report = _report(0.25)
        report["publication_positive_evaluation"]["decision_threshold"] = 0.5

        with self.assertRaisesRegex(ValueError, "different decision threshold"):
            parse_frozen_inference_config(report, _metadata(0.25))

    def test_weak_teacher_intervals_keep_algorithmic_values(self):
        payload = {
            "schema": WEAK_LABEL_SCHEMA,
            "shots": [
                {
                    "shot_id": "fir_1",
                    "events": [
                        {
                            "start_time_s": 0.010,
                            "end_time_s": 0.012,
                            "frequency_hz": 1500.0,
                            "quality_score": 0.8,
                        },
                        {
                            "start_time_s": 0.020,
                            "end_time_s": 0.021,
                            "frequency_hz": 1700.0,
                            "quality_score": 0.7,
                        },
                    ],
                }
            ],
        }

        intervals = weak_teacher_intervals_for_shot(payload, "fir_1")

        self.assertEqual(len(intervals), 2)
        self.assertEqual((intervals[0].start_s, intervals[0].end_s), (0.010, 0.012))
        self.assertEqual(intervals[0].frequency_hz, 1500.0)
        self.assertEqual(intervals[0].quality_score, 0.8)

    def test_weak_teacher_interval_validation_is_strict(self):
        payload = {
            "schema": WEAK_LABEL_SCHEMA,
            "shots": [
                {
                    "shot_id": "fir_1",
                    "events": [
                        {"start_time_s": 0.020, "end_time_s": 0.021},
                        {"start_time_s": 0.010, "end_time_s": 0.011},
                    ],
                }
            ],
        }

        with self.assertRaisesRegex(ValueError, "unsorted"):
            weak_teacher_intervals_for_shot(payload, "fir_1")

    def test_interval_bars_are_clipped_and_converted_to_milliseconds(self):
        bars = intervals_to_ms_bars(
            [(0.5, 1.5), (2.0, 3.0), (4.0, 5.0)],
            visible_start_s=1.0,
            visible_end_s=2.5,
        )

        self.assertEqual(bars, ((1000.0, 500.0), (2000.0, 500.0)))

        with self.assertRaisesRegex(ValueError, "increasing finite endpoints"):
            intervals_to_ms_bars(
                [(2.0, 1.0)], visible_start_s=0.0, visible_end_s=3.0
            )


if __name__ == "__main__":
    unittest.main()
