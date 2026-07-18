import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from v3_pipeline import (
    WEAK_LABEL_SCHEMA,
    _sha256_arrays,
    build_continuous_v3_dataset,
    build_v3_dataset,
    load_weak_teacher_cache,
    stratified_weak_teacher_split,
    summarize_weak_teacher,
)


class WeakTeacherCacheTests(unittest.TestCase):
    def test_rejects_unknown_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            path.write_text(json.dumps({"schema": "old", "shots": []}))
            with self.assertRaisesRegex(ValueError, "Unsupported weak-label schema"):
                load_weak_teacher_cache(path)

    def test_summary_uses_event_intervals(self):
        payload = {
            "schema": WEAK_LABEL_SCHEMA,
            "shots": [
                {
                    "shot_id": "a",
                    "events": [
                        {"start_time_s": 0.010, "end_time_s": 0.014, "frequency_hz": 1500.0}
                    ],
                },
                {"shot_id": "b", "events": []},
            ],
        }
        summary = summarize_weak_teacher(payload)
        self.assertEqual(summary["shots"], 2)
        self.assertEqual(summary["positive_shots"], 1)
        self.assertEqual(summary["events"], 1)
        self.assertAlmostEqual(summary["median_duration_ms"], 4.0)

    def test_stratified_split_is_disjoint_and_keeps_anchor_in_test(self):
        payload = {
            "schema": WEAK_LABEL_SCHEMA,
            "shots": [
                {
                    "shot_id": f"fir_{index:04d}",
                    "events": ([{"start_time_s": 0.01}] if index < 14 else []),
                }
                for index in range(20)
            ],
        }
        anchor = "fir_0000"
        first = stratified_weak_teacher_split(
            payload, seed=7, anchor_test_shot=anchor
        )
        second = stratified_weak_teacher_split(
            payload, seed=7, anchor_test_shot=anchor
        )

        self.assertEqual(first, second)
        self.assertIn(anchor, first.test)
        groups = [set(first.train), set(first.calibration), set(first.test)]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        status = {
            record["shot_id"]: bool(record["events"])
            for record in payload["shots"]
        }
        for group in groups:
            self.assertEqual({status[name] for name in group}, {False, True})


class DatasetRebuildTests(unittest.TestCase):
    def test_rebuilds_windows_and_preserves_shot_id(self):
        sample_rate = 20_000.0
        time = np.arange(-0.005, 0.020, 1.0 / sample_rate, dtype=np.float64)
        profile = np.exp(-0.5 * ((np.arange(11) - 5) / 2.0) ** 2)
        data = np.full((len(time), 11), 0.01, dtype=np.float64)
        plasma = time >= 0.0
        data[plasma] += 0.5 * profile
        event = (time >= 0.008) & (time < 0.012)
        data[event, 3:8] += 0.05 * np.sin(
            2 * np.pi * 1500.0 * time[event, None]
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shot_path = root / "synthetic.hdf5"
            with h5py.File(shot_path, "w") as handle:
                handle["time"] = time.astype(np.float32)
                handle["data"] = data.T.astype(np.float32)

            # Match the numerical representation returned by load_fir_hdf5.
            time_loaded = time.astype(np.float32).astype(np.float64)
            data_loaded = data.T.astype(np.float32).T.astype(np.float64)
            payload = {
                "schema": WEAK_LABEL_SCHEMA,
                "shots": [
                    {
                        "shot_id": "synthetic",
                        "file_name": shot_path.name,
                        "content_sha256": _sha256_arrays(time_loaded, data_loaded),
                        "events": [
                            {
                                "start_time_s": 0.008,
                                "end_time_s": 0.012,
                                "frequency_hz": 1500.0,
                            }
                        ],
                    }
                ],
            }
            bundle, metadata = build_v3_dataset(
                payload, root, cnn_sample_rate_hz=sample_rate, verbose=False
            )
            continuous, continuous_metadata = build_continuous_v3_dataset(
                payload,
                root,
                ["synthetic"],
                cnn_sample_rate_hz=sample_rate,
                verbose=False,
            )

        self.assertGreater(len(bundle.labels), 0)
        self.assertGreater(int(bundle.labels.sum()), 0)
        self.assertEqual(set(bundle.shot_ids), {"synthetic"})
        self.assertEqual(bundle.features.shape[1:], (2, 120, 11))
        self.assertEqual(bundle.plasma_on.shape, bundle.labels.shape)
        self.assertIn("synthetic", metadata)
        self.assertGreater(len(continuous.labels), len(bundle.labels))
        self.assertEqual(set(continuous.shot_ids), {"synthetic"})
        self.assertEqual(continuous.plasma_on.shape, continuous.labels.shape)
        self.assertGreater(int(continuous.plasma_on.sum()), 0)
        self.assertEqual(
            continuous_metadata["synthetic"]["sampling"],
            "every_valid_deployment_stride",
        )
        self.assertTrue(
            np.allclose(
                np.diff(continuous.centre_times_s),
                0.00025,
                atol=1.0e-9,
            )
        )


if __name__ == "__main__":
    unittest.main()
