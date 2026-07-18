import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from discovery_v3 import (
    CandidateInterval,
    _candidate_crash_summary,
    _predict_with_representations,
    aggregate_time_aligned_embeddings,
    continuous_candidate_intervals,
    exploratory_clustering,
    interval_iou,
    load_verified_self_supervised_archive,
)
from self_supervised_v3 import (
    PHENOTYPE_CAVEAT,
    SSL_CHECKPOINT_SCHEMA,
    SSL_REPORT_SCHEMA,
    SSL_SOURCE_FILES,
    bind_ssl_embedding_archive,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestContinuousCandidates(unittest.TestCase):
    def test_extracts_only_long_contiguous_candidates(self):
        times = np.arange(0.0, 0.004, 0.00025)
        probabilities = np.full(len(times), 0.1)
        probabilities[1:3] = 0.9  # 0.5 ms: rejected
        probabilities[6:11] = 0.8  # 1.25 ms: retained
        intervals = continuous_candidate_intervals(
            times, probabilities, threshold=0.5, minimum_duration_s=0.001
        )
        self.assertEqual(len(intervals), 1)
        np.testing.assert_array_equal(intervals[0].indices, np.arange(6, 11))
        self.assertAlmostEqual(intervals[0].duration_s, 0.00125)

    def test_interval_iou(self):
        self.assertAlmostEqual(interval_iou((0.0, 2.0), (1.0, 3.0)), 1.0 / 3.0)
        self.assertEqual(interval_iou((0.0, 1.0), (2.0, 3.0)), 0.0)

    def test_candidate_proxy_summary_is_containment_not_survival(self):
        interval = CandidateInterval(0.010, 0.020, np.arange(4))
        summary = _candidate_crash_summary(
            interval,
            [SimpleNamespace(time_s=0.015), SimpleNamespace(time_s=0.025)],
        )
        self.assertEqual(summary["density_crash_proxy_count"], 1)
        self.assertTrue(summary["cnn_candidate_spans_density_crash_proxy"])
        self.assertNotIn(
            "cnn_survival_fraction_across_density_crash_proxies", summary
        )
        self.assertNotIn("cnn_mean_post_pre_probability_ratio", summary)

    def test_representation_inference_applies_frozen_score_calibration(self):
        class ConstantModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                return self.anchor.expand(len(inputs))

            def extract_embedding(self, inputs: torch.Tensor) -> torch.Tensor:
                return torch.ones((len(inputs), 3), device=inputs.device)

        probabilities, embeddings = _predict_with_representations(
            ConstantModel(),
            np.zeros((2, 2, 8, 11), dtype=np.float32),
            batch_size=2,
            score_slope=2.0,
            score_intercept=float(np.log(4.0)),
        )
        np.testing.assert_allclose(probabilities, 0.8)
        np.testing.assert_array_equal(embeddings, 1.0)

    def test_time_aligned_label_free_embedding_aggregation(self):
        embeddings = np.arange(20, dtype=float).reshape(5, 4)
        shots = np.array(["a", "a", "a", "b", "b"])
        times = np.array([0.001, 0.002, 0.003, 0.001, 0.002])
        aggregate, count = aggregate_time_aligned_embeddings(
            embeddings,
            shots,
            times,
            shot_id="a",
            start_time_s=0.0015,
            end_time_s=0.0031,
        )
        self.assertEqual(count, 2)
        np.testing.assert_allclose(aggregate, embeddings[1:3].mean(axis=0))
        missing, missing_count = aggregate_time_aligned_embeddings(
            embeddings,
            shots,
            times,
            shot_id="c",
            start_time_s=0.001,
            end_time_s=0.003,
        )
        self.assertIsNone(missing)
        self.assertEqual(missing_count, 0)


class TestExploratoryClustering(unittest.TestCase):
    def test_separates_stable_clusters_without_labels(self):
        rng = np.random.default_rng(7)
        first = rng.normal(-3.0, 0.08, size=(20, 6))
        second = rng.normal(3.0, 0.08, size=(20, 6))
        result = exploratory_clustering(
            np.vstack((first, second)),
            seed=10,
            bootstrap_replicates=30,
            maximum_clusters=4,
        )
        self.assertEqual(result.summary["selected_clusters"], 2)
        self.assertEqual(len(np.unique(result.labels[:20])), 1)
        self.assertEqual(len(np.unique(result.labels[20:])), 1)
        self.assertNotEqual(result.labels[0], result.labels[-1])
        self.assertGreater(float(np.median(result.assignment_stability)), 0.9)
        self.assertEqual(result.outlier_score.shape, (40,))
        self.assertEqual(result.pca_coordinates.shape[0], 40)
        self.assertIn("GaussianMixture", result.summary["assignment_model"])

        scaled = StandardScaler().fit_transform(np.vstack((first, second)))
        coordinates = PCA(n_components=6, random_state=10).fit_transform(scaled)
        expected = GaussianMixture(
            n_components=2,
            covariance_type="diag",
            reg_covar=1.0e-5,
            n_init=10,
            random_state=10,
        ).fit(coordinates).predict(coordinates)
        np.testing.assert_array_equal(result.labels, expected)

    def test_small_sample_fallback(self):
        result = exploratory_clustering(
            np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]),
            bootstrap_replicates=5,
        )
        self.assertEqual(result.summary["selected_clusters"], 1)
        np.testing.assert_array_equal(result.labels, 0)

    def test_bootstrap_can_resample_whole_shot_groups(self):
        rng = np.random.default_rng(19)
        values = np.vstack(
            (
                rng.normal(-2.0, 0.05, size=(6, 4)),
                rng.normal(2.0, 0.05, size=(6, 4)),
            )
        )
        groups = np.array(["shot_a"] * 3 + ["shot_b"] * 3 + ["shot_c"] * 3 + ["shot_d"] * 3)
        result = exploratory_clustering(
            values,
            group_ids=groups,
            seed=3,
            bootstrap_replicates=8,
            maximum_clusters=3,
        )

        self.assertEqual(result.summary["bootstrap_unit"], "group")
        self.assertEqual(result.summary["bootstrap_groups"], 4)

    def test_unimodal_cloud_can_select_one_cluster(self):
        rng = np.random.default_rng(88)
        values = rng.normal(size=(120, 6))
        result = exploratory_clustering(
            values,
            seed=4,
            bootstrap_replicates=10,
            maximum_clusters=8,
        )
        self.assertEqual(result.summary["selected_clusters"], 1)
        np.testing.assert_array_equal(result.labels, 0)
        self.assertIn("1", result.summary["bic_by_k"])


class TestSelfSupervisedProvenance(unittest.TestCase):
    def _write_bound_fixture(self, root: Path):
        project = Path(__file__).resolve().parents[1]
        source = project / "self_supervised_v3.py"
        source_names = SSL_SOURCE_FILES
        checkpoint = root / "ssl.pt"
        archive = root / "embeddings.npz"
        np.savez_compressed(
            archive,
            embeddings=np.ones((2, 3), dtype=np.float32),
            shot_ids=np.asarray(["a", "b"]),
            centre_times_s=np.asarray([0.01, 0.02]),
        )
        checkpoint_payload = {
            "schema": SSL_CHECKPOINT_SCHEMA,
            "objective": "masked reconstruction fixture",
            "label_usage": {
                "event_labels_used": False,
                "expert_annotations_used": False,
                "weak_teacher_events_used": False,
            },
            "model_class": "MaskedFIRAutoencoder",
            "model_config": {},
            "embedding_dim": 3,
            "masking_config": {},
            "training_config": {},
            "window_config": {},
            "split": {"mode": "grouped"},
            "channel_scales": [1.0, 1.0],
            "best_epoch": 2,
            "history": [],
            "reconstruction_metrics": {"normalised_masked_mse": 0.2},
            "parameter_count": 1,
            "software": {"torch": str(torch.__version__)},
            "provenance": {
                "weak_teacher_cache_sha256": "weak-cache",
                "source_file": str(source),
                "source_sha256": _sha256(source),
                "source_files_sha256": {
                    name: _sha256(project / name) for name in source_names
                },
            },
            "interpretation": PHENOTYPE_CAVEAT,
            "model_state_dict": {},
        }
        torch.save(checkpoint_payload, checkpoint)
        bound_metadata = bind_ssl_embedding_archive(
            checkpoint,
            archive,
            corpus={
                "shots": 2,
                "windows": 2,
                "feature_shape": [2, 120, 11],
                "plasma_only": True,
            },
            embeddings={"shape": [2, 3], "pca_explained_variance_ratio": []},
            source_root=project,
        )
        report = dict(bound_metadata)
        report.update(
            {
                "schema": SSL_REPORT_SCHEMA,
                "embedding_file": str(archive),
                "embedding_file_sha256": _sha256(archive),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": _sha256(checkpoint),
                "corpus": bound_metadata["artifact_binding"]["report_metadata"][
                    "corpus"
                ],
                "embeddings": bound_metadata["artifact_binding"][
                    "report_metadata"
                ]["embeddings"],
                "scientific_status": PHENOTYPE_CAVEAT,
            }
        )
        report_path = root / "report.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return project, checkpoint, archive, report_path, report

    def test_verifies_checkpoint_authority_and_each_local_source_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project, checkpoint, archive, report_path, report = (
                self._write_bound_fixture(root)
            )
            _, verified = load_verified_self_supervised_archive(
                archive,
                report_path,
                weak_teacher_cache_sha256="weak-cache",
            )
            self.assertEqual(
                verified["source_files_sha256"]["self_supervised_v3.py"],
                _sha256(project / "self_supervised_v3.py"),
            )

            # Report-only provenance edits cannot override the restricted-load
            # checkpoint authority.
            report["provenance"]["source_files_sha256"]["cnn_v3.py"] = "0" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "canonical field: provenance"):
                load_verified_self_supervised_archive(
                    archive,
                    report_path,
                    weak_teacher_cache_sha256="weak-cache",
                )

            # Even coordinated checkpoint/report provenance tampering must
            # still match the current local source tree.
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["provenance"]["source_files_sha256"]["cnn_v3.py"] = "0" * 64
            torch.save(payload, checkpoint)
            report["provenance"] = payload["provenance"]
            report["checkpoint_sha256"] = _sha256(checkpoint)
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source hash mismatch: cnn_v3.py"):
                load_verified_self_supervised_archive(
                    archive,
                    report_path,
                    weak_teacher_cache_sha256="weak-cache",
                )

    def test_rejects_report_and_embedding_archive_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, archive, report_path, pristine_report = self._write_bound_fixture(
                root
            )

            report = json.loads(json.dumps(pristine_report))
            report["scientific_status"] = "validated physical ground truth"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bound metadata field"):
                load_verified_self_supervised_archive(
                    archive,
                    report_path,
                    weak_teacher_cache_sha256="weak-cache",
                )

            report = json.loads(json.dumps(pristine_report))
            report["embeddings"]["shape"] = [2, 99]
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bound metadata field"):
                load_verified_self_supervised_archive(
                    archive,
                    report_path,
                    weak_teacher_cache_sha256="weak-cache",
                )

            report_path.write_text(json.dumps(pristine_report), encoding="utf-8")
            np.savez_compressed(
                archive,
                embeddings=np.zeros((2, 3), dtype=np.float32),
                shot_ids=np.asarray(["a", "b"]),
                centre_times_s=np.asarray([0.01, 0.02]),
            )
            with self.assertRaisesRegex(ValueError, "checkpoint binding"):
                load_verified_self_supervised_archive(
                    archive,
                    report_path,
                    weak_teacher_cache_sha256="weak-cache",
                )


if __name__ == "__main__":
    unittest.main()
