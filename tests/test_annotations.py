from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from annotations import (  # noqa: E402
    AnnotationValidationError,
    CSV_COLUMNS,
    DEFAULT_ANNOTATIONS_PATH,
    EventAnnotation,
    EventClass,
    SCHEMA_VERSION,
    SampleCode,
    annotations_to_sample_mask,
    load_annotations,
    validate_annotations,
)


def _row(**overrides):
    row = {
        "schema_version": "1",
        "shot_id": "fir_1",
        "start_s": "0.010",
        "end_s": "0.020",
        "class": "snake",
        "confidence": "0.9",
        "source": "expert review",
        "annotator": "expert_a",
        "notes": "",
    }
    row.update(overrides)
    return row


class AnnotationTests(unittest.TestCase):
    def _write_csv(self, rows, fieldnames=CSV_COLUMNS):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "events.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_seed_contains_only_publication_verified_event(self):
        events = load_annotations(DEFAULT_ANNOTATIONS_PATH)

        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.schema_version, SCHEMA_VERSION)
        self.assertEqual(event.shot_id, "fir_1201103019")
        self.assertEqual(event.start_s, 0.014)
        self.assertEqual(event.end_s, 0.017375)
        self.assertIs(event.event_class, EventClass.SNAKE)
        self.assertIsNone(event.confidence)
        self.assertEqual(event.source, "Schmall 2025 Fig.1/Fig.4")
        self.assertEqual(event.annotator, "publication")

    def test_unannotated_samples_remain_masked(self):
        events = load_annotations(DEFAULT_ANNOTATIONS_PATH)
        times = np.array([0.013, 0.014, 0.015, 0.017374, 0.017375])

        mask = annotations_to_sample_mask(events, "fir_1201103019", times)

        np.testing.assert_array_equal(mask.mask, [True, False, False, False, True])
        np.testing.assert_array_equal(
            mask.filled(),
            [
                SampleCode.UNANNOTATED,
                SampleCode.SNAKE,
                SampleCode.SNAKE,
                SampleCode.SNAKE,
                SampleCode.UNANNOTATED,
            ],
        )

    def test_explicit_no_snake_is_not_unannotated(self):
        event = EventAnnotation(
            schema_version=SCHEMA_VERSION,
            shot_id="fir_1",
            start_s=1.0,
            end_s=2.0,
            event_class=EventClass.NO_SNAKE,
            confidence=0.8,
            source="expert review",
            annotator="expert_a",
        )

        mask = annotations_to_sample_mask([event], "fir_1", [0.5, 1.5, 2.5])

        np.testing.assert_array_equal(mask.mask, [True, False, True])
        self.assertEqual(mask.data[1], SampleCode.NO_SNAKE)
        self.assertEqual(mask.fill_value, SampleCode.UNANNOTATED)

    def test_unknown_class_is_rejected(self):
        path = self._write_csv([_row(**{"class": "probably_snake"})])

        with self.assertRaisesRegex(AnnotationValidationError, "class must be one of"):
            load_annotations(path)

    def test_out_of_order_rows_are_rejected(self):
        path = self._write_csv(
            [
                _row(start_s="0.020", end_s="0.030"),
                _row(start_s="0.010", end_s="0.015"),
            ]
        )

        with self.assertRaisesRegex(AnnotationValidationError, "strictly ordered"):
            load_annotations(path)

    def test_overlapping_rows_are_rejected_but_touching_rows_are_allowed(self):
        overlapping = self._write_csv(
            [
                _row(start_s="0.010", end_s="0.020"),
                _row(start_s="0.019", end_s="0.030"),
            ]
        )
        with self.assertRaisesRegex(AnnotationValidationError, "overlapping intervals"):
            load_annotations(overlapping)

        touching = self._write_csv(
            [
                _row(start_s="0.010", end_s="0.020"),
                _row(
                    start_s="0.020",
                    end_s="0.030",
                    **{"class": "no_snake"},
                ),
            ]
        )
        self.assertEqual(len(load_annotations(touching)), 2)

    def test_confidence_and_time_axis_are_strict(self):
        path = self._write_csv([_row(confidence="1.1")])
        with self.assertRaisesRegex(AnnotationValidationError, r"within \[0, 1\]"):
            load_annotations(path)

        event = validate_annotations(
            [
                EventAnnotation(
                    SCHEMA_VERSION,
                    "fir_1",
                    0.0,
                    1.0,
                    EventClass.AMBIGUOUS,
                    None,
                    "expert review",
                    "expert_a",
                )
            ]
        )
        with self.assertRaisesRegex(AnnotationValidationError, "strictly increasing"):
            annotations_to_sample_mask(event, "fir_1", [0.0, 0.0, 1.0])

    def test_header_is_exact_and_versioned(self):
        path = self._write_csv([_row()], fieldnames=CSV_COLUMNS[1:])

        with self.assertRaisesRegex(AnnotationValidationError, "invalid CSV header"):
            load_annotations(path)


if __name__ == "__main__":
    unittest.main()
