from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import h5py


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ground_truth_workflow import (  # noqa: E402
    MANIFEST_SCHEMA,
    RENDER_MANIFEST_SCHEMA,
    FINAL_COVERAGE_COLUMNS,
    FINAL_EVENT_COLUMNS,
    FINAL_PRESENCE_COLUMNS,
    QUEUE_COLUMNS,
    QUEUE_SCHEMA,
    REVIEW_COLUMNS,
    REVIEW_SCHEMA,
    ReviewWorkflowError,
    SelectionConfig,
    ShotInference,
    QueueBuildResult,
    QueueTask,
    _bind_frozen_inference_selection_config,
    build_review_queue,
    collect_active_candidates,
    load_review_queue,
    load_v3_model,
    reviewer_agreement,
    finalize_expert_reviews,
    expert_window_labels,
    build_expert_cnn_dataset,
    export_canonical_candidate,
    generate_real_review_queue,
    render_blinded_review_figures,
    validate_adjudication_csv,
    validate_review_csv,
    write_adjudication_template,
    write_queue_and_manifest,
    write_review_template,
    sha256_file,
    _sha256_arrays,
)
from annotations import (  # noqa: E402
    CSV_COLUMNS,
    DEFAULT_ANNOTATIONS_PATH,
    EventAnnotation,
    EventClass,
    SCHEMA_VERSION,
    load_annotations,
)
from paper_detector import load_fir_hdf5  # noqa: E402


def _shot(
    shot_id: str,
    probabilities: np.ndarray,
    teacher_positive: np.ndarray,
    *,
    teacher_events=(),
    model_intervals=(),
    split="train",
) -> ShotInference:
    centres = np.arange(len(probabilities), dtype=np.float64) * 0.00025 + 0.005
    time = np.linspace(-0.005, 0.050, 1101)
    density = np.column_stack(
        [
            0.3 + 0.1 * np.sin(2 * np.pi * (800 + 20 * chord) * time + chord)
            for chord in range(11)
        ]
    ).astype(np.float32)
    return ShotInference(
        shot_id=shot_id,
        time_s=time,
        density=density,
        centre_times_s=centres,
        probabilities=np.asarray(probabilities, dtype=np.float64),
        teacher_positive=np.asarray(teacher_positive, dtype=bool),
        plasma_on=np.ones(len(probabilities), dtype=bool),
        teacher_events=tuple(teacher_events),
        model_intervals=tuple(model_intervals),
        split_role=split,
    )


def _synthetic_shots() -> tuple[ShotInference, ...]:
    n = 120
    probability_a = np.full(n, 0.03)
    probability_a[20:36] = 0.92  # Model-only event.
    probability_a[60:76] = 0.08  # Teacher-only miss.
    teacher_a = np.zeros(n, dtype=bool)
    teacher_a[60:76] = True

    probability_b = np.linspace(0.05, 0.45, n)
    teacher_b = np.zeros(n, dtype=bool)  # Teacher-negative high score.
    return (
        _shot(
            "fir_1",
            probability_a,
            teacher_a,
            teacher_events=((0.020, 0.024),),
            model_intervals=((0.010, 0.014),),
            split="test",
        ),
        _shot("fir_2", probability_b, teacher_b, split="calibration"),
    )


class GroundTruthWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.config = SelectionConfig(
            seed=123,
            max_active_candidates=8,
            max_candidate_clips_per_shot=4,
            uncertainty_per_shot=1,
        )
        self.shots = _synthetic_shots()

    def _write_package(self):
        build = build_review_queue(
            self.shots,
            threshold=0.25,
            config=self.config,
            queue_id="rq_test",
        )
        queue = self.root / "queue.csv"
        manifest = self.root / "manifest.json"
        write_queue_and_manifest(
            build,
            queue_path=queue,
            manifest_path=manifest,
            provenance={"fixture": True},
            config=self.config,
        )
        return build, queue, manifest

    @staticmethod
    def _read_rows(path: Path):
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            return tuple(reader.fieldnames or ()), list(reader)

    @staticmethod
    def _write_rows(path: Path, columns, rows):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def _completed_review(self, queue: Path, filename: str, reviewer: str, *, flip_first=False):
        path = write_review_template(queue, self.root / filename)
        columns, rows = self._read_rows(path)
        for index, row in enumerate(rows):
            row["review_status"] = "complete"
            label = "snake" if row["scope"] == "candidate_event" else "no_snake"
            if flip_first and index == 0:
                label = "ambiguous" if label != "ambiguous" else "no_snake"
            row["label"] = label
            if row["scope"] == "candidate_event" and label == "snake":
                start, end = float(row["clip_start_s"]), float(row["clip_end_s"])
                row["event_start_s"] = f"{start + 0.25 * (end - start):.9f}"
                row["event_end_s"] = f"{start + 0.75 * (end - start):.9f}"
            row["confidence"] = "0.8"
            row["signal_quality"] = "good"
            row["sawtooth_relation"] = "not_assessed"
            row["reviewer_id"] = reviewer
            row["reviewed_utc"] = "2026-07-17T18:00:00-05:00"
        self._write_rows(path, columns, rows)
        return path

    def _small_finalization_queue(self):
        tasks = (
            QueueTask(QUEUE_SCHEMA, "rq_finalize", "task_full_1", 1, "full_shot_presence", "fir_1", 0.0, 0.040),
            QueueTask(QUEUE_SCHEMA, "rq_finalize", "task_event_1", 2, "candidate_event", "fir_1", 0.008, 0.020),
            QueueTask(QUEUE_SCHEMA, "rq_finalize", "task_full_2", 3, "full_shot_presence", "fir_2", 0.0, 0.040),
            QueueTask(QUEUE_SCHEMA, "rq_finalize", "task_event_2", 4, "candidate_event", "fir_2", 0.010, 0.022),
        )
        hidden = tuple(
            {"task_id": task.task_id, "selection_reasons": ["test"], "purpose": "test"}
            for task in tasks
        )
        queue = self.root / "final_queue.csv"
        manifest = self.root / "final_selection.json"
        write_queue_and_manifest(
            QueueBuildResult(tasks, hidden, "rq_finalize"),
            queue_path=queue,
            manifest_path=manifest,
            provenance={"fixture": True},
            config=self.config,
        )
        return queue

    def _finalization_review(self, queue: Path, filename: str, reviewer: str, *, shift=False, conflict=False):
        path = write_review_template(queue, self.root / filename)
        columns, rows = self._read_rows(path)
        for row in rows:
            row["review_status"] = "complete"
            if row["task_id"] == "task_full_1":
                row["label"] = "no_snake" if conflict else "snake"
            elif row["task_id"] == "task_event_1":
                row["label"] = "snake"
                offset = 0.0001 if shift else 0.0
                # The primary event is longer than the six-millisecond CNN
                # feature window so the dataset fixture contains fully covered
                # positive windows.
                row["event_start_s"] = f"{0.009 + offset:.9f}"
                row["event_end_s"] = f"{0.016 + offset:.9f}"
                row["additional_event_intervals_s"] = json.dumps(
                    [[0.017 + offset, 0.019 + offset]], separators=(",", ":")
                )
            else:
                row["label"] = "no_snake"
            row["confidence"] = "0.9"
            row["signal_quality"] = "good"
            row["sawtooth_relation"] = "not_assessed"
            row["reviewer_id"] = reviewer
            row["reviewed_utc"] = "2026-07-17T18:00:00-05:00"
        self._write_rows(path, columns, rows)
        return path

    def _completed_adjudication(self, queue: Path, review_a: Path, review_b: Path):
        records_a = validate_review_csv(review_a, queue, require_complete=True)
        records_b = validate_review_csv(review_b, queue, require_complete=True)
        diagnostics = reviewer_agreement(records_a, records_b)
        path = write_adjudication_template(
            records_a,
            records_b,
            diagnostics,
            self.root / "adjudication_complete.csv",
            reviewer_a_sha256=sha256_file(review_a),
            reviewer_b_sha256=sha256_file(review_b),
        )
        columns, rows = self._read_rows(path)
        for row in rows:
            row["adjudication_status"] = "complete"
            if row["task_id"] == "task_event_1":
                row["adjudicated_label"] = "snake"
                row["adjudicated_event_start_s"] = "0.009000000"
                row["adjudicated_event_end_s"] = "0.016000000"
                row["adjudicated_additional_event_intervals_s"] = "[[0.017,0.019]]"
            elif row["task_id"] == "task_full_1":
                # Preserve an intentionally conflicting full-shot negative when
                # the conflict fixture asks for it.
                label = next(
                    record.label for record in records_a if record.task.task_id == row["task_id"]
                )
                row["adjudicated_label"] = label
            else:
                row["adjudicated_label"] = "no_snake"
            row["adjudicated_confidence"] = "0.95"
            row["adjudicated_signal_quality"] = "good"
            row["adjudicated_sawtooth_relation"] = "not_assessed"
            row["adjudicator_id"] = "expert_c"
            row["adjudicated_utc"] = "2026-07-17T20:00:00-05:00"
        self._write_rows(path, columns, rows)
        return path

    def test_review_selection_never_loads_an_unbound_checkpoint(self):
        with mock.patch("ground_truth_workflow.torch.load") as unsafe_loader:
            with self.assertRaisesRegex(ReviewWorkflowError, "bound training report"):
                load_v3_model(self.root / "untrusted.pt")
            unsafe_loader.assert_not_called()

    def test_review_selection_derives_all_inference_lengths_from_frozen_pair(self):
        report = {
            "window_config": {
                "sample_rate_hz": 25_000.0,
                "window_ms": 8.0,
                "stride_ms": 0.5,
            },
            "postprocessing_config": {"minimum_event_duration_s": 0.002},
        }
        metadata = json.loads(json.dumps(report))

        bound = _bind_frozen_inference_selection_config(
            self.config, report, metadata
        )

        self.assertEqual(bound.sample_rate_hz, 25_000.0)
        self.assertEqual(bound.window_ms, 8.0)
        self.assertEqual(bound.stride_ms, 0.5)
        self.assertEqual(bound.minimum_model_event_ms, 2.0)
        self.assertEqual(bound.seed, self.config.seed)

        metadata["postprocessing_config"]["minimum_event_duration_s"] = 0.003
        with self.assertRaisesRegex(ReviewWorkflowError, "durations disagree"):
            _bind_frozen_inference_selection_config(self.config, report, metadata)

    def test_real_queue_manifest_persists_batch_size_used_in_queue_identity(self):
        weak_cache = self.root / "weak.json"
        checkpoint = self.root / "model.pt"
        report_path = self.root / "report.json"
        weak_cache.write_text("frozen weak cache\n", encoding="utf-8")
        checkpoint.write_bytes(b"frozen checkpoint")
        cache_hash = sha256_file(weak_cache)
        window = {
            "sample_rate_hz": 20_000.0,
            "window_ms": 6.0,
            "stride_ms": 0.25,
        }
        postprocessing = {"minimum_event_duration_s": 0.001}
        report = {
            "schema": "mst-snake-training-report-v3/2",
            "decision_threshold": 0.25,
            "window_config": window,
            "postprocessing_config": postprocessing,
            "weak_teacher": {"cache_sha256": cache_hash},
            "scientific_status": "fixture",
            "limitations": [],
        }
        report_path.write_text(json.dumps(report), encoding="utf-8")
        metadata = {
            "model_class": "SnakeCNNV3",
            "window_config": dict(window),
            "postprocessing_config": dict(postprocessing),
            "preprocessing_config": {"weak_teacher_cache_sha256": cache_hash},
            "reference_provenance": {
                "canonical_annotations_sha256": sha256_file(
                    DEFAULT_ANNOTATIONS_PATH
                )
            },
            "split_shot_names": {},
        }
        weak_payload = {
            "schema": "mst-snake-weak-teacher-v3/1",
            "shots": [
                {"shot_id": shot.shot_id, "content_sha256": f"hash-{index}"}
                for index, shot in enumerate(self.shots)
            ],
        }

        with (
            mock.patch(
                "ground_truth_workflow.load_weak_teacher_cache",
                return_value=weak_payload,
            ),
            mock.patch(
                "ground_truth_workflow.load_v3_model",
                return_value=(object(), 0.25, metadata, torch.device("cpu")),
            ),
            mock.patch("ground_truth_workflow.load_annotations", return_value=()),
            mock.patch(
                "ground_truth_workflow.infer_all_shots", return_value=self.shots
            ),
        ):
            summary = generate_real_review_queue(
                data_dir=self.root / "fir",
                weak_cache=weak_cache,
                checkpoint=checkpoint,
                training_report=report_path,
                output_dir=self.root / "real_queue",
                config=self.config,
                device="cpu",
                batch_size=17,
                verbose=False,
            )

        selection_manifest = json.loads(
            Path(summary["selection_manifest_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(
            selection_manifest["provenance"]["selection_runtime"],
            {"resolved_device": "cpu", "batch_size": 17},
        )

    def test_candidate_collection_covers_requested_failure_modes(self):
        candidates = collect_active_candidates(
            self.shots, threshold=0.25, config=self.config
        )
        reasons = {reason for candidate in candidates for reason in candidate.reasons}
        self.assertIn("model_only_candidate", reasons)
        self.assertIn("teacher_only_miss", reasons)
        self.assertIn("teacher_model_disagreement", reasons)
        self.assertIn("model_uncertainty", reasons)
        self.assertIn("teacher_negative_high_model_score", reasons)

    def test_queue_is_blinded_randomized_and_contains_full_census(self):
        build, queue, manifest = self._write_package()
        tasks = load_review_queue(queue)

        self.assertEqual(sum(task.scope == "full_shot_presence" for task in tasks), 2)
        self.assertGreater(sum(task.scope == "candidate_event" for task in tasks), 0)
        header, rows = self._read_rows(queue)
        self.assertEqual(header, QUEUE_COLUMNS)
        self.assertTrue(all(row["schema"] == QUEUE_SCHEMA for row in rows))
        self.assertFalse(any("reason" in key or "probability" in key for key in header))
        self.assertEqual([int(row["display_order"]) for row in rows], list(range(1, len(rows) + 1)))

        payload = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], MANIFEST_SCHEMA)
        self.assertTrue(
            payload["reviewer_blinding"][
                "manifest_must_be_hidden_until_both_reviews_are_frozen"
            ]
        )
        self.assertEqual(len(payload["hidden_task_evidence"]), len(build.tasks))
        self.assertTrue(any("model_probability_max" in row for row in payload["hidden_task_evidence"]))

    def test_queue_build_is_deterministic_for_frozen_inputs(self):
        first = build_review_queue(
            self.shots, threshold=0.25, config=self.config, queue_id="rq_test"
        )
        second = build_review_queue(
            self.shots, threshold=0.25, config=self.config, queue_id="rq_test"
        )
        self.assertEqual(first.tasks, second.tasks)
        self.assertEqual(first.hidden_task_evidence, second.hidden_task_evidence)

    def test_blinded_render_verifies_fir_and_writes_a_hash_manifest(self):
        _, queue, manifest = self._write_package()
        data_dir = self.root / "fir"
        data_dir.mkdir()
        hashes = {}
        for shot in self.shots:
            path = data_dir / f"{shot.shot_id}.hdf5"
            with h5py.File(path, "w") as handle:
                handle["time"] = shot.time_s
                handle["data"] = shot.density
            loaded_time, loaded_data = load_fir_hdf5(path)
            hashes[shot.shot_id] = _sha256_arrays(loaded_time, loaded_data)
        selection = json.loads(manifest.read_text(encoding="utf-8"))
        selection["provenance"]["shot_content_sha256"] = hashes
        manifest.write_text(
            json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        first_task = load_review_queue(queue)[0]
        output_dir = self.root / "figures"

        outputs = render_blinded_review_figures(
            queue,
            data_dir=data_dir,
            output_dir=output_dir,
            selection_manifest_path=manifest,
            task_ids=[first_task.task_id],
            overwrite=False,
        )

        self.assertEqual(len(outputs), 1)
        render_manifest = json.loads(
            (output_dir / "render_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(render_manifest["schema"], RENDER_MANIFEST_SCHEMA)
        self.assertFalse(render_manifest["complete_queue_rendered"])
        self.assertEqual(render_manifest["figures"][0]["sha256"], sha256_file(outputs[0]))

        with h5py.File(data_dir / f"{first_task.shot_id}.hdf5", "r+") as handle:
            handle["data"][0, 0] += 1.0
        with self.assertRaisesRegex(ReviewWorkflowError, "fingerprint changed"):
            render_blinded_review_figures(
                queue,
                data_dir=data_dir,
                output_dir=self.root / "tampered_figures",
                selection_manifest_path=manifest,
                task_ids=[first_task.task_id],
            )

    def test_existing_expert_event_is_a_blinded_control_not_visible_truth(self):
        expert = EventAnnotation(
            SCHEMA_VERSION,
            "fir_1",
            0.020,
            0.024,
            EventClass.SNAKE,
            None,
            "publication",
            "publication",
        )
        build = build_review_queue(
            self.shots,
            threshold=0.25,
            config=self.config,
            queue_id="rq_expert",
            expert_annotations=(expert,),
        )
        hidden = [
            row
            for row in build.hidden_task_evidence
            if "publication_positive_control" in row["selection_reasons"]
        ]
        self.assertEqual(len(hidden), 1)
        task = next(task for task in build.tasks if task.task_id == hidden[0]["task_id"])
        self.assertEqual(task.scope, "candidate_event")
        self.assertFalse(hasattr(task, "selection_reasons"))

    def test_blank_template_preserves_unknown_not_negative(self):
        _, queue, _ = self._write_package()
        template = write_review_template(queue, self.root / "review.csv")
        header, rows = self._read_rows(template)
        self.assertEqual(header, REVIEW_COLUMNS)
        self.assertTrue(all(row["schema"] == REVIEW_SCHEMA for row in rows))
        self.assertTrue(all(row["review_status"] == "unreviewed" for row in rows))
        self.assertTrue(all(row["label"] == "" for row in rows))

        records = validate_review_csv(template, queue)
        self.assertTrue(all(record.label is None for record in records))
        with self.assertRaisesRegex(ReviewWorkflowError, "incomplete"):
            validate_review_csv(template, queue, require_complete=True)

    def test_review_template_cannot_overwrite_its_queue_even_with_force(self):
        _, queue, _ = self._write_package()
        original = queue.read_bytes()
        with self.assertRaisesRegex(ReviewWorkflowError, "protected input"):
            write_review_template(queue, queue, overwrite=True)
        self.assertEqual(queue.read_bytes(), original)

    def test_completed_explicit_negatives_are_distinct_from_unknown(self):
        _, queue, _ = self._write_package()
        review = self._completed_review(queue, "review.csv", "expert_a")
        records = validate_review_csv(review, queue, require_complete=True)
        full_shot = [record for record in records if record.task.scope == "full_shot_presence"]
        self.assertTrue(full_shot)
        self.assertTrue(all(record.label == "no_snake" for record in full_shot))
        self.assertTrue(all(record.review_status == "complete" for record in full_shot))

    def test_immutable_queue_fields_and_hash_are_enforced(self):
        _, queue, _ = self._write_package()
        review = write_review_template(queue, self.root / "review.csv")
        columns, rows = self._read_rows(review)
        rows[0]["shot_id"] = "fir_999"
        self._write_rows(review, columns, rows)
        with self.assertRaisesRegex(ReviewWorkflowError, "immutable"):
            validate_review_csv(review, queue)

        review = write_review_template(queue, self.root / "review2.csv")
        columns, rows = self._read_rows(review)
        rows[0]["queue_sha256"] = "0" * 64
        self._write_rows(review, columns, rows)
        with self.assertRaisesRegex(ReviewWorkflowError, "hash mismatch"):
            validate_review_csv(review, queue)

    def test_candidate_snake_requires_valid_boundaries(self):
        _, queue, _ = self._write_package()
        review = self._completed_review(queue, "review.csv", "expert_a")
        columns, rows = self._read_rows(review)
        candidate = next(row for row in rows if row["scope"] == "candidate_event")
        candidate["event_start_s"] = ""
        candidate["event_end_s"] = ""
        self._write_rows(review, columns, rows)
        with self.assertRaisesRegex(ReviewWorkflowError, "requires event boundaries"):
            validate_review_csv(review, queue, require_complete=True)

    def test_agreement_requires_distinct_reviewers_and_never_promotes_truth(self):
        _, queue, _ = self._write_package()
        path_a = self._completed_review(queue, "a.csv", "expert_a")
        path_b = self._completed_review(queue, "b.csv", "expert_b", flip_first=True)
        records_a = validate_review_csv(path_a, queue, require_complete=True)
        records_b = validate_review_csv(path_b, queue, require_complete=True)
        diagnostics = reviewer_agreement(records_a, records_b)

        self.assertFalse(diagnostics["auto_promoted_to_ground_truth"])
        self.assertLess(diagnostics["exact_label_agreement"], 1.0)
        self.assertGreaterEqual(diagnostics["adjudication_count"], 1)
        self.assertIn(
            "label_disagreement", diagnostics["adjudication_tasks"][0]["reasons"]
        )
        adjudication = write_adjudication_template(
            records_a,
            records_b,
            diagnostics,
            self.root / "adjudication.csv",
            reviewer_a_sha256=sha256_file(path_a),
            reviewer_b_sha256=sha256_file(path_b),
        )
        _, rows = self._read_rows(adjudication)
        self.assertEqual(len(rows), diagnostics["adjudication_count"])
        self.assertTrue(all(row["adjudicated_label"] == "" for row in rows))

        path_same = self._completed_review(queue, "same.csv", "expert_a")
        records_same = validate_review_csv(path_same, queue, require_complete=True)
        with self.assertRaisesRegex(ReviewWorkflowError, "distinct reviewer"):
            reviewer_agreement(records_a, records_same)

    def test_finalize_requires_adjudication_and_preserves_presence_semantics(self):
        queue = self._small_finalization_queue()
        review_a = self._finalization_review(queue, "final_a.csv", "expert_a")
        review_b = self._finalization_review(
            queue, "final_b.csv", "expert_b", shift=True
        )
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        validated = validate_adjudication_csv(
            adjudication,
            queue,
            review_a,
            review_b,
            require_complete=True,
        )
        self.assertEqual(len(validated), 1)

        canonical_hash = sha256_file(PROJECT_ROOT / "annotations" / "events.csv")
        result = finalize_expert_reviews(
            queue_path=queue,
            reviewer_a_path=review_a,
            reviewer_b_path=review_b,
            adjudication_path=adjudication,
            output_dir=self.root / "finalized",
        )
        self.assertEqual(
            canonical_hash, sha256_file(PROJECT_ROOT / "annotations" / "events.csv")
        )
        self.assertFalse(result["semantics"]["unknown_outside_coverage_is_negative"])
        self.assertFalse(
            result["semantics"]["full_shot_snake_without_boundaries_exported_as_event"]
        )

        _, events = self._read_rows(Path(result["outputs"]["events_csv"]))
        self.assertEqual(tuple(events[0]), FINAL_EVENT_COLUMNS)
        self.assertEqual(len(events), 2)
        self.assertEqual({row["shot_id"] for row in events}, {"fir_1"})
        _, presence = self._read_rows(Path(result["outputs"]["shot_presence_csv"]))
        self.assertEqual(tuple(presence[0]), FINAL_PRESENCE_COLUMNS)
        full_one = next(row for row in presence if row["shot_id"] == "fir_1")
        self.assertEqual(full_one["class"], "snake")
        self.assertEqual(full_one["final_signal_quality"], "good")
        self.assertEqual(full_one["final_sawtooth_relation"], "not_assessed")
        _, coverage = self._read_rows(Path(result["outputs"]["coverage_csv"]))
        self.assertEqual(tuple(coverage[0]), FINAL_COVERAGE_COLUMNS)
        self.assertFalse(
            any(
                row["shot_id"] == "fir_1"
                and row["start_s"] == "0.000000000"
                and row["class"] == "snake"
                for row in coverage
            )
        )
        self.assertTrue(all(row["final_signal_quality"] == "good" for row in coverage))

    def test_canonical_candidate_export_is_separate_validated_and_attributable(self):
        queue = self._small_finalization_queue()
        review_a = self._finalization_review(queue, "export_a.csv", "expert_a")
        review_b = self._finalization_review(
            queue, "export_b.csv", "expert_b", shift=True
        )
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        finalized = finalize_expert_reviews(
            queue_path=queue,
            reviewer_a_path=review_a,
            reviewer_b_path=review_b,
            adjudication_path=adjudication,
            output_dir=self.root / "export_finalized",
        )
        canonical_hash = sha256_file(DEFAULT_ANNOTATIONS_PATH)
        candidate_path = self.root / "round_1_canonical_candidate.csv"
        exported = export_canonical_candidate(
            finalization_manifest_path=finalized["manifest_path"],
            output_path=candidate_path,
            overwrite=False,
        )

        header, rows = self._read_rows(candidate_path)
        self.assertEqual(header, CSV_COLUMNS)
        self.assertEqual(exported["event_count"], 2)
        self.assertEqual(len(load_annotations(candidate_path)), 2)
        self.assertTrue(all(row["class"] == "snake" for row in rows))
        self.assertTrue(
            all(finalized["finalization_id"] in row["source"] for row in rows)
        )
        self.assertTrue(all("expert_a" in row["annotator"] for row in rows))
        self.assertTrue(all("expert_b" in row["annotator"] for row in rows))
        self.assertTrue(all("expert_c" in row["annotator"] for row in rows))
        note = json.loads(rows[0]["notes"])
        self.assertEqual(note["finalization_id"], finalized["finalization_id"])
        self.assertEqual(
            note["finalization_manifest_sha256"],
            sha256_file(finalized["manifest_path"]),
        )
        self.assertEqual(canonical_hash, sha256_file(DEFAULT_ANNOTATIONS_PATH))
        self.assertFalse(exported["canonical_annotations_modified"])

        with self.assertRaises(FileExistsError):
            export_canonical_candidate(
                finalization_manifest_path=finalized["manifest_path"],
                output_path=candidate_path,
                overwrite=False,
            )
        export_canonical_candidate(
            finalization_manifest_path=finalized["manifest_path"],
            output_path=candidate_path,
            overwrite=True,
        )
        with self.assertRaisesRegex(ReviewWorkflowError, "may not overwrite"):
            export_canonical_candidate(
                finalization_manifest_path=finalized["manifest_path"],
                output_path=DEFAULT_ANNOTATIONS_PATH,
                overwrite=True,
            )

    def test_canonical_candidate_verifies_every_finalized_output_hash(self):
        queue = self._small_finalization_queue()
        review_a = self._finalization_review(queue, "hash_a.csv", "expert_a")
        review_b = self._finalization_review(
            queue, "hash_b.csv", "expert_b", shift=True
        )
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        finalized = finalize_expert_reviews(
            queue_path=queue,
            reviewer_a_path=review_a,
            reviewer_b_path=review_b,
            adjudication_path=adjudication,
            output_dir=self.root / "hash_finalized",
        )
        for path_key in (
            "coverage_csv",
            "events_csv",
            "shot_presence_csv",
            "overlap_flags_csv",
        ):
            with self.subTest(path_key=path_key):
                output = Path(finalized["outputs"][path_key])
                original = output.read_bytes()
                output.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ReviewWorkflowError, "fingerprint changed"):
                    export_canonical_candidate(
                        finalization_manifest_path=finalized["manifest_path"],
                        output_path=self.root / f"{path_key}_candidate.csv",
                        overwrite=False,
                    )
                output.write_bytes(original)

    def test_canonical_candidate_rejects_non_snake_rows_even_when_rehashed(self):
        queue = self._small_finalization_queue()
        review_a = self._finalization_review(queue, "class_a.csv", "expert_a")
        review_b = self._finalization_review(
            queue, "class_b.csv", "expert_b", shift=True
        )
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        finalized = finalize_expert_reviews(
            queue_path=queue,
            reviewer_a_path=review_a,
            reviewer_b_path=review_b,
            adjudication_path=adjudication,
            output_dir=self.root / "class_finalized",
        )
        event_path = Path(finalized["outputs"]["events_csv"])
        columns, rows = self._read_rows(event_path)
        rows[0]["class"] = "ambiguous"
        self._write_rows(event_path, columns, rows)
        manifest_path = Path(finalized["manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["outputs"]["events_sha256"] = sha256_file(event_path)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ReviewWorkflowError, "only bounded snake events"):
            export_canonical_candidate(
                finalization_manifest_path=manifest_path,
                output_path=self.root / "invalid_class_candidate.csv",
                overwrite=False,
            )

    def test_cross_class_overlap_refuses_without_partial_outputs(self):
        queue = self._small_finalization_queue()
        review_a = self._finalization_review(
            queue, "conflict_a.csv", "expert_a", conflict=True
        )
        review_b = self._finalization_review(
            queue, "conflict_b.csv", "expert_b", shift=True, conflict=True
        )
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        output = self.root / "conflicted_finalization"
        with self.assertRaisesRegex(ReviewWorkflowError, "class conflict"):
            finalize_expert_reviews(
                queue_path=queue,
                reviewer_a_path=review_a,
                reviewer_b_path=review_b,
                adjudication_path=adjudication,
                output_dir=output,
            )
        self.assertFalse((output / "finalized_expert_coverage.csv").exists())
        self.assertFalse((output / "finalized_overlap_flags.csv").exists())

    def test_full_shot_ambiguous_is_presence_only_not_interval_coverage(self):
        queue = self._small_finalization_queue()
        review_a = self._finalization_review(queue, "ambiguous_a.csv", "expert_a")
        review_b = self._finalization_review(
            queue, "ambiguous_b.csv", "expert_b", shift=True
        )
        for review in (review_a, review_b):
            columns, rows = self._read_rows(review)
            next(row for row in rows if row["task_id"] == "task_full_2")[
                "label"
            ] = "ambiguous"
            self._write_rows(review, columns, rows)
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        columns, rows = self._read_rows(adjudication)
        next(row for row in rows if row["task_id"] == "task_full_2")[
            "adjudicated_label"
        ] = "ambiguous"
        self._write_rows(adjudication, columns, rows)

        result = finalize_expert_reviews(
            queue_path=queue,
            reviewer_a_path=review_a,
            reviewer_b_path=review_b,
            adjudication_path=adjudication,
            output_dir=self.root / "ambiguous_finalized",
        )
        _, presence = self._read_rows(Path(result["outputs"]["shot_presence_csv"]))
        self.assertEqual(
            next(row for row in presence if row["shot_id"] == "fir_2")["class"],
            "ambiguous",
        )
        _, coverage = self._read_rows(Path(result["outputs"]["coverage_csv"]))
        self.assertFalse(
            any(
                row["shot_id"] == "fir_2"
                and row["class"] == "ambiguous"
                and row["start_s"] == "0.000000000"
                and row["end_s"] == "0.040000000"
                for row in coverage
            )
        )
        self.assertFalse(
            result["semantics"][
                "full_shot_ambiguous_exported_as_interval_coverage"
            ]
        )

    def test_sawtooth_assessments_survive_adjudication_and_final_export(self):
        queue = self._small_finalization_queue()
        review_a = self._finalization_review(queue, "saw_a.csv", "expert_a")
        review_b = self._finalization_review(
            queue, "saw_b.csv", "expert_b", shift=True
        )
        for review, relation, time_s in (
            (review_a, "during", "0.012"),
            (review_b, "after", "0.020"),
        ):
            columns, rows = self._read_rows(review)
            row = next(item for item in rows if item["task_id"] == "task_event_1")
            row["sawtooth_relation"] = relation
            row["sawtooth_evidence_source"] = "MST soft-X-ray diagnostic"
            row["sawtooth_time_s"] = time_s
            self._write_rows(review, columns, rows)
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        columns, rows = self._read_rows(adjudication)
        row = next(item for item in rows if item["task_id"] == "task_event_1")
        row["adjudicated_sawtooth_relation"] = "during"
        row["adjudicated_sawtooth_evidence_source"] = "MST soft-X-ray diagnostic"
        row["adjudicated_sawtooth_time_s"] = "0.012"
        self._write_rows(adjudication, columns, rows)

        result = finalize_expert_reviews(
            queue_path=queue,
            reviewer_a_path=review_a,
            reviewer_b_path=review_b,
            adjudication_path=adjudication,
            output_dir=self.root / "saw_finalized",
        )
        _, events = self._read_rows(Path(result["outputs"]["events_csv"]))
        primary = next(row for row in events if row["start_s"] == "0.009000000")
        self.assertEqual(primary["reviewer_a_sawtooth_relation"], "during")
        self.assertEqual(primary["reviewer_b_sawtooth_relation"], "after")
        self.assertEqual(primary["final_sawtooth_relation"], "during")
        self.assertEqual(
            primary["final_sawtooth_evidence_source"],
            "MST soft-X-ray diagnostic",
        )
        self.assertEqual(primary["final_sawtooth_time_s"], "0.012000000")

    def test_expert_window_labels_exclude_unknown_ambiguous_and_boundaries(self):
        time_s = np.arange(0.0, 0.020, 0.001)
        centres = np.arange(len(time_s))
        codes = expert_window_labels(
            time_s,
            centres,
            [
                (0.002, 0.006, "snake"),
                (0.009, 0.013, "no_snake"),
                (0.015, 0.018, "ambiguous"),
            ],
            label_support_ms=1.0,
        )
        self.assertTrue(np.all(codes[2:6] == 1))
        self.assertTrue(np.all(codes[9:13] == 0))
        self.assertTrue(np.all(codes[15:18] == 2))
        self.assertEqual(codes[7], -1)
        with self.assertRaisesRegex(ReviewWorkflowError, "conflicting"):
            expert_window_labels(
                time_s,
                centres,
                [(0.002, 0.010, "snake"), (0.005, 0.012, "no_snake")],
            )

    def test_sawtooth_claim_requires_diagnostic_source_and_time(self):
        _, queue, _ = self._write_package()
        review = self._completed_review(queue, "sawtooth.csv", "expert_a")
        columns, rows = self._read_rows(review)
        row = next(
            item
            for item in rows
            if item["scope"] == "candidate_event" and item["label"] == "snake"
        )
        row["sawtooth_relation"] = "during"
        self._write_rows(review, columns, rows)
        with self.assertRaisesRegex(ReviewWorkflowError, "diagnostic source"):
            validate_review_csv(review, queue, require_complete=True)

        row["sawtooth_evidence_source"] = "MST soft-X-ray diagnostic"
        self._write_rows(review, columns, rows)
        with self.assertRaisesRegex(ReviewWorkflowError, "requires sawtooth_time"):
            validate_review_csv(review, queue, require_complete=True)

        row["sawtooth_time_s"] = str(
            (float(row["event_start_s"]) + float(row["event_end_s"])) / 2.0
        )
        self._write_rows(review, columns, rows)
        validate_review_csv(review, queue, require_complete=True)

    def test_expert_dataset_uses_only_covered_binary_support_and_minimum_shots(self):
        import h5py

        queue = self._small_finalization_queue()
        review_a = self._finalization_review(queue, "dataset_a.csv", "expert_a")
        review_b = self._finalization_review(
            queue, "dataset_b.csv", "expert_b", shift=True
        )
        adjudication = self._completed_adjudication(queue, review_a, review_b)
        finalized = finalize_expert_reviews(
            queue_path=queue,
            reviewer_a_path=review_a,
            reviewer_b_path=review_b,
            adjudication_path=adjudication,
            output_dir=self.root / "dataset_finalized",
        )
        data_dir = self.root / "fir"
        data_dir.mkdir()
        time_s = np.arange(-0.005, 0.0401, 0.0001)
        for shot_id, phase in (("fir_1", 0.0), ("fir_2", 0.4)):
            plasma = (time_s >= 0).astype(float)
            channels = []
            for chord in range(11):
                profile = plasma * (0.2 + 0.05 * np.exp(-((chord - 5) / 2) ** 2))
                motion = plasma * 0.01 * np.sin(2 * np.pi * 1200 * time_s + phase + chord)
                channels.append(profile + motion)
            data = np.stack(channels, axis=0)
            with h5py.File(data_dir / f"{shot_id}.hdf5", "w") as handle:
                handle["time"] = time_s
                handle["data"] = data

        bundle, manifest = build_expert_cnn_dataset(
            finalization_manifest_path=finalized["manifest_path"],
            data_dir=data_dir,
            output_path=self.root / "expert_windows.npz",
            sample_rate_hz=10_000.0,
            min_positive_shots=1,
            min_negative_shots=1,
        )
        self.assertEqual(set(np.unique(bundle.labels)), {0.0, 1.0})
        self.assertEqual(manifest["positive_shots"], ["fir_1"])
        self.assertEqual(manifest["negative_shots"], ["fir_2"])
        self.assertFalse(manifest["semantics"]["unknown_converted_to_negative"])
        self.assertGreater(manifest["unknown_or_ambiguous_windows_excluded"], 0)

        finalization_manifest = Path(finalized["manifest_path"])
        original_finalization = finalization_manifest.read_bytes()
        with self.assertRaisesRegex(ReviewWorkflowError, "protected input"):
            build_expert_cnn_dataset(
                finalization_manifest_path=finalization_manifest,
                data_dir=data_dir,
                output_path=finalization_manifest,
                sample_rate_hz=10_000.0,
                min_positive_shots=1,
                min_negative_shots=1,
                overwrite=True,
            )
        self.assertEqual(finalization_manifest.read_bytes(), original_finalization)

        with self.assertRaisesRegex(ReviewWorkflowError, "too small for training"):
            build_expert_cnn_dataset(
                finalization_manifest_path=finalized["manifest_path"],
                data_dir=data_dir,
                output_path=self.root / "too_small.npz",
                sample_rate_hz=10_000.0,
                min_positive_shots=2,
                min_negative_shots=1,
            )


if __name__ == "__main__":
    unittest.main()
