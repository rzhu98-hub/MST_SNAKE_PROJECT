from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch

import artifact_binding_v3
import v3_pipeline
from artifact_binding_v3 import (
    ARTIFACT_BINDING_SCHEMA,
    atomic_torch_save,
    build_report_artifact_binding,
    load_verified_checkpoint_report,
    model_state_sha256,
    sha256_file,
)
from cnn_v3 import SnakeCNNV3
from predict_v3 import (
    INFERENCE_SOURCE_NAMES,
    PREDICTION_SCHEMA,
    PROBABILITY_TRACE_SCHEMA,
    TRAINING_REPORT_SCHEMA,
    _source_verification,
    candidate_intervals,
    load_frozen_predictor,
    predict_hdf5_files,
    predict_probabilities_batched,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _source_hashes() -> dict[str, str]:
    return {
        name: sha256_file(PROJECT_ROOT / name)
        for name in INFERENCE_SOURCE_NAMES
    }


def _bound_pair(
    root: Path,
    *,
    name: str = "model",
    positive: bool = True,
    score_slope: float = 1.0,
    score_intercept: float = 0.0,
) -> tuple[Path, Path]:
    model = SnakeCNNV3(base=4, dropout=0.0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head[3].bias.fill_(4.0 if positive else -4.0)
    state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    state_hash = model_state_sha256(state)
    window_config = {
        "sample_rate_hz": 20_000.0,
        "window_ms": 6.0,
        "stride_ms": 0.25,
    }
    training_config = {"event_min_duration_s": 0.001}
    feature_schema = {
        "features": ["shot_relative_density", "window_mean_subtracted_density"],
        "input_layout": "N,2,time,chord",
        "chords": 11,
    }
    postprocessing = {
        "threshold_comparison": ">=",
        "minimum_event_duration_s": 0.001,
        "maximum_gap_rule": "1.5_times_frozen_centre_step",
        "interval_endpoint_rule": "first_last_centre_plus_minus_half_step",
        "centre_step_source": "window_config.stride_ms",
    }
    score_calibration = {
        "method": "platt_sigmoid_v1",
        "slope": score_slope,
        "intercept": score_intercept,
        "n_calibration_windows": 2,
        "positive_fraction": 0.5,
        "optimizer_converged": True,
        "objective_value": 0.5,
        "fit_split": "continuous_calibration",
        "target": "weak_teacher_window_label",
        "scientific_caveat": "test fixture",
    }
    runtime = {"python_version": "test", "torch_version": str(torch.__version__)}
    sources = {"source_sha256": _source_hashes(), "git": {"available": False}}
    references = {
        "canonical_annotations_sha256": "c" * 64,
        "publication_anchor": {
            "shot_id": "fir_1201103019",
            "start_s": 0.014,
            "end_s": 0.017375,
            "class": "snake",
        },
    }
    publication_evaluation = {
        "shot_id": "fir_1201103019",
        "decision_threshold": 0.5,
        "best_temporal_iou": 0.75,
    }
    split = {
        "train": ["training_shot"],
        "calibration": ["calibration_shot"],
        "test": ["test_shot"],
    }
    split_counts = {
        "train": {"windows": 1, "positive": 0, "negative": 1},
        "calibration": {"windows": 1, "positive": 0, "negative": 1},
        "test": {"windows": 1, "positive": 0, "negative": 1},
    }
    metadata = {
        "schema_version": 2,
        "model_class": "SnakeCNNV3",
        "model_constructor_config": dict(model.constructor_config),
        "model_state_hash_schema": "mst-snake-model-state-sha256-v1",
        "model_state_sha256": state_hash,
        "feature_schema": feature_schema,
        "seed": 1,
        "deterministic": True,
        "split_shot_names": split,
        "split_counts": split_counts,
        "preprocessing_config": {
            "method": "pre-plasma chord baselines plus one robust shot scale",
            "baseline_end_s": 0.0,
            "scale_percentile": 95.0,
            "plasma_fraction": 0.15,
            "clip_range": [-0.5, 3.0],
            "per_shot_fitted_values": {},
        },
        "window_config": window_config,
        "training_config": training_config,
        "postprocessing_config": postprocessing,
        "best_epoch": 1,
        "decision_threshold": 0.5,
        "score_calibration": score_calibration,
        "runtime_provenance": runtime,
        "source_provenance": sources,
        "reference_provenance": references,
        "publication_positive_evaluation": publication_evaluation,
    }
    checkpoint = root / f"{name}.pt"
    payload = {
        "model_state": state,
        "optimizer_state": {},
        "history": [],
        "calibration_metrics": {},
        "test_metrics": {},
        "test_event_metrics": None,
        "metadata": metadata,
    }
    atomic_torch_save(payload, checkpoint)
    binding = build_report_artifact_binding(checkpoint, payload)
    report_payload = {
        "schema": TRAINING_REPORT_SCHEMA,
        "model": {
            "class": "SnakeCNNV3",
            "constructor_config": dict(model.constructor_config),
            "best_epoch": 1,
            "checkpoint_path": "C:/deliberately/stale/portable/path.pt",
            "checkpoint_sha256": binding["checkpoint_sha256"],
            "model_state_sha256": state_hash,
        },
        "artifact_binding": binding,
        "decision_threshold": 0.5,
        "score_calibration": score_calibration,
        "window_config": window_config,
        "training_config": training_config,
        "feature_schema": feature_schema,
        "postprocessing_config": postprocessing,
        "split": split,
        "split_counts": split_counts,
        "runtime_provenance": runtime,
        "source_provenance": sources,
        "reference_provenance": references,
        "publication_positive_evaluation": publication_evaluation,
        "calibration_continuous_weak_teacher_metrics": {},
        "test_continuous_weak_teacher_metrics": {},
        "test_continuous_event_metrics": None,
    }
    report = root / f"{name}.json"
    report.write_text(
        json.dumps(report_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return checkpoint, report


def _shot_arrays(*, sample_rate_hz: float = 20_000.0, duration_s: float = 0.020):
    time_s = np.arange(-0.005, duration_s - 0.005, 1.0 / sample_rate_hz)
    envelope = 1.0 / (1.0 + np.exp(-(time_s - 0.0005) / 0.0002))
    chord_profile = np.linspace(0.75, 1.25, 11)
    data = 0.45 * envelope[:, None] * chord_profile[None, :]
    data += 0.01 * np.sin(2 * np.pi * 1_400 * time_s[:, None] + np.arange(11))
    return time_s.astype(np.float64), data.astype(np.float64)


def _write_hdf5(
    path: Path,
    time_s: np.ndarray,
    data: np.ndarray,
    *,
    chord_major: bool = False,
) -> None:
    with h5py.File(path, "w") as handle:
        handle.create_dataset("time", data=time_s)
        handle.create_dataset("data", data=data.T if chord_major else data)


class ArtifactBindingTests(unittest.TestCase):
    def test_publication_evaluation_is_checkpoint_bound_before_report_export(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, _ = _bound_pair(Path(directory))
            evaluation = {
                "shot_id": "fir_1201103019",
                "decision_threshold": 0.5,
                "best_temporal_iou": 0.81,
            }

            metadata, binding = v3_pipeline._bind_publication_evaluation_to_checkpoint(
                checkpoint, evaluation
            )

            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(metadata["publication_positive_evaluation"], evaluation)
            self.assertEqual(
                payload["metadata"]["publication_positive_evaluation"], evaluation
            )
            self.assertEqual(binding["checkpoint_sha256"], sha256_file(checkpoint))

    def test_model_state_hash_is_canonical_sensitive_and_pinned(self):
        first = OrderedDict(
            [
                ("a", torch.tensor([1.0, -0.0], dtype=torch.float32)),
                ("b", torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)),
            ]
        )
        reverse = OrderedDict(reversed(list(first.items())))
        expected = "1e12fafe159aecbbb269d0f6a0667e33e7ce151f15097178c7841c02d1e1ccd6"
        self.assertEqual(model_state_sha256(first), expected)
        self.assertEqual(model_state_sha256(reverse), expected)
        changed = dict(first)
        changed["a"] = changed["a"].clone()
        changed["a"][0] += 1
        self.assertNotEqual(model_state_sha256(changed), expected)
        scalar_state = OrderedDict(
            [("counter", torch.tensor(7, dtype=torch.int64)), *first.items()]
        )
        self.assertEqual(
            model_state_sha256(scalar_state),
            model_state_sha256(OrderedDict(reversed(list(scalar_state.items())))),
        )

    def test_bound_pair_is_relocatable_and_rejects_swapped_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, report = _bound_pair(root)
            moved = root / "moved"
            moved.mkdir()
            moved_checkpoint = moved / "renamed.pt"
            moved_report = moved / "renamed.json"
            shutil.copyfile(checkpoint, moved_checkpoint)
            shutil.copyfile(report, moved_report)
            verified = load_verified_checkpoint_report(
                moved_checkpoint,
                moved_report,
                expected_report_schema=TRAINING_REPORT_SCHEMA,
            )
            self.assertEqual(verified.checkpoint_sha256, sha256_file(checkpoint))

            tampered_report_payload = json.loads(report.read_text(encoding="utf-8"))
            tampered_report_payload["reference_provenance"]["publication_anchor"][
                "shot_id"
            ] = "fir_999"
            tampered_report = root / "tampered_reference.json"
            tampered_report.write_text(
                json.dumps(tampered_report_payload), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "reference provenance"):
                load_verified_checkpoint_report(
                    checkpoint,
                    tampered_report,
                    expected_report_schema=TRAINING_REPORT_SCHEMA,
                )

            tampered_publication_payload = json.loads(
                report.read_text(encoding="utf-8")
            )
            tampered_publication_payload["publication_positive_evaluation"][
                "best_temporal_iou"
            ] = 0.99
            tampered_publication = root / "tampered_publication.json"
            tampered_publication.write_text(
                json.dumps(tampered_publication_payload), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "publication-positive evaluation"):
                load_verified_checkpoint_report(
                    checkpoint,
                    tampered_publication,
                    expected_report_schema=TRAINING_REPORT_SCHEMA,
                )

            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            first_key = next(iter(payload["model_state"]))
            payload["model_state"][first_key] = payload["model_state"][first_key].clone()
            payload["model_state"][first_key].view(-1)[0] += 1
            swapped = root / "swapped.pt"
            atomic_torch_save(payload, swapped)
            report_payload = json.loads(report.read_text(encoding="utf-8"))
            report_payload["artifact_binding"]["checkpoint_sha256"] = sha256_file(swapped)
            swapped_report = root / "swapped.json"
            swapped_report.write_text(json.dumps(report_payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model-state hash mismatch"):
                load_verified_checkpoint_report(
                    swapped,
                    swapped_report,
                    expected_report_schema=TRAINING_REPORT_SCHEMA,
                )

    def test_file_hash_mismatch_fails_before_deserialization_and_legacy_is_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, report = _bound_pair(root)
            with checkpoint.open("ab") as handle:
                handle.write(b"corruption")
            with mock.patch.object(artifact_binding_v3.torch, "load") as loader:
                with self.assertRaisesRegex(ValueError, "different checkpoint bytes"):
                    load_verified_checkpoint_report(
                        checkpoint,
                        report,
                        expected_report_schema=TRAINING_REPORT_SCHEMA,
                    )
                loader.assert_not_called()

            legacy = root / "legacy.json"
            legacy.write_text(
                json.dumps({"schema": TRAINING_REPORT_SCHEMA}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unbound legacy artifact"):
                load_verified_checkpoint_report(
                    checkpoint,
                    legacy,
                    expected_report_schema=TRAINING_REPORT_SCHEMA,
                )


class FrozenPredictionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.checkpoint, self.report = _bound_pair(self.root)
        self.time_s, self.data = _shot_arrays()
        self.time_major = self.root / "unseen_time_major.hdf5"
        self.chord_major = self.root / "unseen_chord_major.hdf5"
        _write_hdf5(self.time_major, self.time_s, self.data)
        _write_hdf5(
            self.chord_major, self.time_s, self.data, chord_major=True
        )

    def test_cli_is_cache_annotation_and_publication_independent(self):
        output = self.root / "prediction.json"
        probabilities = self.root / "probabilities.npz"
        with mock.patch.object(
            v3_pipeline,
            "load_weak_teacher_cache",
            side_effect=AssertionError("cache must not be read"),
        ), mock.patch.object(
            v3_pipeline,
            "load_annotations",
            side_effect=AssertionError("annotations must not be read"),
        ):
            status = v3_pipeline.main(
                [
                    "predict",
                    str(self.time_major),
                    "--checkpoint",
                    str(self.checkpoint),
                    "--report",
                    str(self.report),
                    "--output",
                    str(output),
                    "--probabilities",
                    str(probabilities),
                    "--device",
                    "cpu",
                ]
            )
        self.assertEqual(status, 0)
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], PREDICTION_SCHEMA)
        self.assertEqual(payload["predictions"][0]["shot_id"], "unseen_time_major")
        self.assertNotIn(
            "unseen_time_major",
            payload["artifact_provenance"]["training_source_provenance"].get(
                "per_shot_fitted_values", {}
            ),
        )
        self.assertTrue(probabilities.is_file())

    def test_source_verification_requires_every_frozen_inference_file(self):
        current = _source_hashes()
        recorded = dict(current)
        recorded.pop("predict_v3.py")
        with self.assertRaisesRegex(ValueError, "unrecorded=predict_v3.py"):
            _source_verification(
                {"source_provenance": {"source_sha256": recorded}}, current
            )

    def test_end_to_end_prediction_applies_nonidentity_platt_mapping(self):
        checkpoint, report = _bound_pair(
            self.root,
            name="calibrated",
            score_slope=2.0,
            score_intercept=-8.0,
        )
        result = predict_hdf5_files(
            [self.time_major],
            checkpoint_path=checkpoint,
            report_path=report,
            device="cpu",
        )

        summary = result["predictions"][0]["probability_summary"]
        self.assertAlmostEqual(summary["minimum"], 0.5, places=6)
        self.assertAlmostEqual(summary["maximum"], 0.5, places=6)
        self.assertNotAlmostEqual(summary["maximum"], 1.0 / (1.0 + np.exp(-4.0)))

    def test_duplicate_shot_basenames_are_rejected_before_artifact_loading(self):
        duplicate_dir = self.root / "duplicate"
        duplicate_dir.mkdir()
        duplicate = duplicate_dir / self.time_major.name
        shutil.copyfile(self.time_major, duplicate)
        with mock.patch("predict_v3.load_frozen_predictor") as loader:
            with self.assertRaisesRegex(ValueError, "basenames must be unique"):
                predict_hdf5_files(
                    [self.time_major, duplicate],
                    checkpoint_path=self.checkpoint,
                    report_path=self.report,
                    device="cpu",
                )
            loader.assert_not_called()

    def test_hdf5_orientations_are_numerically_equivalent_with_provenance(self):
        trace = self.root / "both.npz"
        result = predict_hdf5_files(
            [self.time_major, self.chord_major],
            checkpoint_path=self.checkpoint,
            report_path=self.report,
            probability_output_path=trace,
            device="cpu",
            batch_size=17,
        )
        left, right = result["predictions"]
        self.assertEqual(left["input_numerical_sha256"], right["input_numerical_sha256"])
        self.assertNotEqual(left["input_file_sha256"], right["input_file_sha256"])
        self.assertEqual(left["candidate_intervals"], right["candidate_intervals"])
        self.assertEqual(left["probability_summary"], right["probability_summary"])
        self.assertEqual(left["hdf5_orientation"], "time_by_chord")
        self.assertEqual(right["hdf5_orientation"], "chord_by_time")
        self.assertTrue(result["artifact_provenance"]["artifact_binding_verified"])
        self.assertEqual(
            result["artifact_provenance"]["checkpoint_sha256"],
            sha256_file(self.checkpoint),
        )
        self.assertEqual(
            result["artifact_provenance"]["training_report_sha256"],
            sha256_file(self.report),
        )
        datetime.fromisoformat(result["generated_utc"])
        self.assertIn("not confirmed density snakes", result["scientific_status"])
        self.assertTrue(trace.is_file())
        with np.load(trace, allow_pickle=False) as archive:
            self.assertEqual(str(archive["schema"]), PROBABILITY_TRACE_SCHEMA)
            np.testing.assert_array_equal(
                archive["shot_000_probabilities"],
                archive["shot_001_probabilities"],
            )

    def test_invalid_data_time_shape_and_sampling_are_rejected_atomically(self):
        output = self.root / "sentinel.json"
        output.write_text("sentinel", encoding="utf-8")

        nan_path = self.root / "nan.hdf5"
        nan_data = self.data.copy()
        nan_data[20, 3] = np.nan
        _write_hdf5(nan_path, self.time_s, nan_data)
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            predict_hdf5_files(
                [self.time_major, nan_path],
                checkpoint_path=self.checkpoint,
                report_path=self.report,
                output_path=output,
                device="cpu",
            )
        self.assertEqual(output.read_text(encoding="utf-8"), "sentinel")
        self.assertFalse((self.root / "sentinel.json.tmp").exists())

        nonmonotonic = self.root / "nonmonotonic.hdf5"
        bad_time = self.time_s.copy()
        bad_time[40], bad_time[41] = bad_time[41], bad_time[40]
        _write_hdf5(nonmonotonic, bad_time, self.data)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            predict_hdf5_files(
                [nonmonotonic],
                checkpoint_path=self.checkpoint,
                report_path=self.report,
                device="cpu",
            )

        wrong_shape = self.root / "wrong_shape.hdf5"
        _write_hdf5(wrong_shape, self.time_s, self.data[:, :10])
        with self.assertRaisesRegex(ValueError, "must have shape"):
            predict_hdf5_files(
                [wrong_shape],
                checkpoint_path=self.checkpoint,
                report_path=self.report,
                device="cpu",
            )

        low_rate = self.root / "low_rate.hdf5"
        low_time, low_data = _shot_arrays(sample_rate_hz=10_000.0)
        _write_hdf5(low_rate, low_time, low_data)
        with self.assertRaisesRegex(ValueError, "incompatible with frozen"):
            predict_hdf5_files(
                [low_rate],
                checkpoint_path=self.checkpoint,
                report_path=self.report,
                device="cpu",
            )

    def test_interval_threshold_duration_empty_and_batch_semantics(self):
        four = np.arange(4, dtype=np.float64) * 0.00025
        kept = candidate_intervals(
            four,
            np.full(4, 0.5),
            threshold=0.5,
            stride_s=0.00025,
            minimum_duration_s=0.001,
        )
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0]["duration_ms"], 1.0)
        removed = candidate_intervals(
            four[:3],
            np.full(3, 0.5),
            threshold=0.5,
            stride_s=0.00025,
            minimum_duration_s=0.001,
        )
        self.assertEqual(removed, [])
        self.assertEqual(
            candidate_intervals(
                four,
                np.full(4, 0.49),
                threshold=0.5,
                stride_s=0.00025,
                minimum_duration_s=0.0,
            ),
            [],
        )

        loaded = load_frozen_predictor(self.checkpoint, self.report, device="cpu")
        features = np.random.default_rng(4).normal(size=(7, 2, 120, 11)).astype(
            np.float32
        )
        single = predict_probabilities_batched(
            loaded.model,
            features,
            batch_size=1,
            score_slope=loaded.config.score_calibration_slope,
            score_intercept=loaded.config.score_calibration_intercept,
        )
        batched = predict_probabilities_batched(
            loaded.model,
            features,
            batch_size=64,
            score_slope=loaded.config.score_calibration_slope,
            score_intercept=loaded.config.score_calibration_intercept,
        )
        np.testing.assert_array_equal(single, batched)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            predict_probabilities_batched(
                loaded.model,
                features,
                batch_size=0,
                score_slope=loaded.config.score_calibration_slope,
                score_intercept=loaded.config.score_calibration_intercept,
            )

    def test_short_shot_and_boundary_coverage_are_explicit(self):
        short_path = self.root / "short.hdf5"
        short_time, short_data = _shot_arrays(duration_s=0.005)
        _write_hdf5(short_path, short_time[:80], short_data[:80])
        result = predict_hdf5_files(
            [short_path],
            checkpoint_path=self.checkpoint,
            report_path=self.report,
            device="cpu",
        )
        row = result["predictions"][0]
        self.assertEqual(row["prediction_status"], "insufficient_duration")
        self.assertEqual(row["candidate_intervals"], [])
        self.assertFalse(row["edge_coverage"]["has_scored_centres"])

        full = predict_hdf5_files(
            [self.time_major],
            checkpoint_path=self.checkpoint,
            report_path=self.report,
            device="cpu",
        )["predictions"][0]
        coverage = full["edge_coverage"]
        self.assertTrue(coverage["has_scored_centres"])
        self.assertIsNotNone(coverage["scored_centre_range_s"])
        self.assertIsNotNone(coverage["scored_decision_support_range_s"])
        self.assertGreater(coverage["unscored_prefix_to_first_centre_ms"], 0)
        self.assertGreater(coverage["unscored_suffix_from_last_centre_ms"], 0)
        self.assertIn("complete frozen model window", coverage["warning"])

    def test_frozen_overrides_are_rejected_before_loading(self):
        for name, value in (
            ("threshold_override", 0.2),
            ("sample_rate_hz_override", 10_000.0),
            ("window_ms_override", 4.0),
            ("stride_ms_override", 0.5),
            ("minimum_duration_ms_override", 2.0),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "does not permit"
            ):
                predict_hdf5_files(
                    [self.time_major],
                    checkpoint_path=self.root / "does_not_need_to_exist.pt",
                    report_path=self.root / "does_not_need_to_exist.json",
                    **{name: value},
                )


if __name__ == "__main__":
    unittest.main()
