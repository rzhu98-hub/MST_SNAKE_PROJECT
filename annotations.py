"""Versioned expert-event annotations for density-snake evaluation.

The canonical CSV is intentionally separate from weak/pseudo labels.  Its
sample conversion returns a masked array: unannotated samples are masked and
have the fill value ``-1`` rather than being silently converted to no-snake.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


SCHEMA_VERSION = 1
CSV_COLUMNS = (
    "schema_version",
    "shot_id",
    "start_s",
    "end_s",
    "class",
    "confidence",
    "source",
    "annotator",
    "notes",
)
DEFAULT_ANNOTATIONS_PATH = Path(__file__).with_name("annotations") / "events.csv"

_SHOT_ID_RE = re.compile(r"^fir_[0-9]+$")


class AnnotationValidationError(ValueError):
    """Raised when an annotation file or event violates the schema."""


class EventClass(str, Enum):
    """Allowed expert annotation classes."""

    SNAKE = "snake"
    NO_SNAKE = "no_snake"
    AMBIGUOUS = "ambiguous"


KNOWN_CLASSES = tuple(event_class.value for event_class in EventClass)


class SampleCode(IntEnum):
    """Integer representation used in per-sample masked arrays."""

    UNANNOTATED = -1
    NO_SNAKE = 0
    SNAKE = 1
    AMBIGUOUS = 2


_CLASS_TO_SAMPLE_CODE = {
    EventClass.NO_SNAKE: SampleCode.NO_SNAKE,
    EventClass.SNAKE: SampleCode.SNAKE,
    EventClass.AMBIGUOUS: SampleCode.AMBIGUOUS,
}


@dataclass(frozen=True, slots=True)
class EventAnnotation:
    """One half-open expert interval, ``[start_s, end_s)``."""

    schema_version: int
    shot_id: str
    start_s: float
    end_s: float
    event_class: EventClass
    confidence: float | None
    source: str
    annotator: str
    notes: str = ""


def _clean_text(value: object, field: str, *, required: bool) -> str:
    if not isinstance(value, str):
        raise AnnotationValidationError(f"{field} must be text")
    if value != value.strip():
        raise AnnotationValidationError(
            f"{field} must not contain leading or trailing whitespace"
        )
    if required and not value:
        raise AnnotationValidationError(f"{field} must not be empty")
    return value


def _validate_event(event: EventAnnotation, *, context: str) -> None:
    if event.schema_version != SCHEMA_VERSION:
        raise AnnotationValidationError(
            f"{context}: unsupported schema_version {event.schema_version!r}; "
            f"expected {SCHEMA_VERSION}"
        )

    shot_id = _clean_text(event.shot_id, "shot_id", required=True)
    if not _SHOT_ID_RE.fullmatch(shot_id):
        raise AnnotationValidationError(
            f"{context}: shot_id {shot_id!r} must match 'fir_<digits>'"
        )

    for field, value in (("start_s", event.start_s), ("end_s", event.end_s)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AnnotationValidationError(f"{context}: {field} must be numeric")
        if not math.isfinite(float(value)):
            raise AnnotationValidationError(f"{context}: {field} must be finite")
    if event.start_s >= event.end_s:
        raise AnnotationValidationError(
            f"{context}: start_s must be strictly less than end_s"
        )

    if not isinstance(event.event_class, EventClass):
        raise AnnotationValidationError(
            f"{context}: class must be one of {KNOWN_CLASSES}, "
            f"got {event.event_class!r}"
        )

    if event.confidence is not None:
        if isinstance(event.confidence, bool) or not isinstance(
            event.confidence, (int, float)
        ):
            raise AnnotationValidationError(
                f"{context}: confidence must be blank or numeric"
            )
        confidence = float(event.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise AnnotationValidationError(
                f"{context}: confidence must be within [0, 1]"
            )

    _clean_text(event.source, "source", required=True)
    _clean_text(event.annotator, "annotator", required=True)
    _clean_text(event.notes, "notes", required=False)


def validate_annotations(
    annotations: Iterable[EventAnnotation],
) -> tuple[EventAnnotation, ...]:
    """Validate event values, canonical ordering, and within-shot overlap.

    Rows must be ordered by ``(shot_id, start_s, end_s)``. Intervals for the
    same shot may touch but may not overlap. The canonical file is therefore
    an unambiguous adjudicated timeline.
    """

    events = tuple(annotations)
    previous: EventAnnotation | None = None

    for index, event in enumerate(events):
        if not isinstance(event, EventAnnotation):
            raise AnnotationValidationError(
                f"event {index}: expected EventAnnotation, got {type(event).__name__}"
            )
        _validate_event(event, context=f"event {index}")

        if previous is not None:
            previous_key = (previous.shot_id, previous.start_s, previous.end_s)
            current_key = (event.shot_id, event.start_s, event.end_s)
            if current_key <= previous_key:
                raise AnnotationValidationError(
                    "annotations must be strictly ordered by "
                    "(shot_id, start_s, end_s)"
                )
            if event.shot_id == previous.shot_id and event.start_s < previous.end_s:
                raise AnnotationValidationError(
                    f"overlapping intervals for {event.shot_id}: "
                    f"[{previous.start_s}, {previous.end_s}) and "
                    f"[{event.start_s}, {event.end_s})"
                )
        previous = event

    return events


def _parse_float(raw: str, field: str, row_number: int) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise AnnotationValidationError(
            f"row {row_number}: {field} must be numeric, got {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise AnnotationValidationError(f"row {row_number}: {field} must be finite")
    return value


def _event_from_row(row: dict[str, str], row_number: int) -> EventAnnotation:
    try:
        schema_version = int(row["schema_version"])
    except (TypeError, ValueError) as exc:
        raise AnnotationValidationError(
            f"row {row_number}: schema_version must be an integer"
        ) from exc

    class_name = _clean_text(row["class"], "class", required=True)
    try:
        event_class = EventClass(class_name)
    except ValueError as exc:
        raise AnnotationValidationError(
            f"row {row_number}: class must be one of {KNOWN_CLASSES}, "
            f"got {class_name!r}"
        ) from exc

    confidence_raw = _clean_text(row["confidence"], "confidence", required=False)
    confidence = (
        None
        if confidence_raw == ""
        else _parse_float(confidence_raw, "confidence", row_number)
    )

    return EventAnnotation(
        schema_version=schema_version,
        shot_id=_clean_text(row["shot_id"], "shot_id", required=True),
        start_s=_parse_float(row["start_s"], "start_s", row_number),
        end_s=_parse_float(row["end_s"], "end_s", row_number),
        event_class=event_class,
        confidence=confidence,
        source=_clean_text(row["source"], "source", required=True),
        annotator=_clean_text(row["annotator"], "annotator", required=True),
        notes=_clean_text(row["notes"], "notes", required=False),
    )


def load_annotations(
    path: str | Path = DEFAULT_ANNOTATIONS_PATH,
) -> tuple[EventAnnotation, ...]:
    """Load and strictly validate a version-1 expert annotation CSV."""

    csv_path = Path(path)
    try:
        handle = csv_path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise AnnotationValidationError(
            f"cannot open annotation file {csv_path}: {exc}"
        ) from exc

    with handle:
        reader = csv.DictReader(handle)
        actual_columns = tuple(reader.fieldnames or ())
        if actual_columns != CSV_COLUMNS:
            raise AnnotationValidationError(
                f"invalid CSV header in {csv_path}; expected {CSV_COLUMNS}, "
                f"got {actual_columns}"
            )

        events = []
        for row_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise AnnotationValidationError(
                    f"row {row_number}: wrong number of CSV fields"
                )
            events.append(_event_from_row(row, row_number))

    return validate_annotations(events)


def annotations_to_sample_mask(
    annotations: Iterable[EventAnnotation],
    shot_id: str,
    sample_times_s: Sequence[float] | np.ndarray,
) -> np.ma.MaskedArray:
    """Convert one shot's events to an explicitly masked per-sample array.

    Returned values use :class:`SampleCode`. Samples outside every expert
    interval remain masked and have fill value ``SampleCode.UNANNOTATED``.
    Consequently, an explicit ``no_snake`` interval (unmasked value 0) is
    distinguishable from time for which no expert judgment exists.

    Event intervals are half-open: ``start_s <= t < end_s``.
    """

    events = validate_annotations(annotations)
    shot_id = _clean_text(shot_id, "shot_id", required=True)
    if not _SHOT_ID_RE.fullmatch(shot_id):
        raise AnnotationValidationError(
            f"shot_id {shot_id!r} must match 'fir_<digits>'"
        )

    times = np.asarray(sample_times_s, dtype=np.float64)
    if times.ndim != 1:
        raise AnnotationValidationError("sample_times_s must be one-dimensional")
    if not np.isfinite(times).all():
        raise AnnotationValidationError("sample_times_s must contain only finite values")
    if times.size > 1 and np.any(np.diff(times) <= 0):
        raise AnnotationValidationError(
            "sample_times_s must be strictly increasing"
        )

    values = np.full(times.shape, int(SampleCode.UNANNOTATED), dtype=np.int8)
    annotated = np.zeros(times.shape, dtype=bool)

    for event in events:
        if event.shot_id != shot_id:
            continue
        selected = (times >= event.start_s) & (times < event.end_s)
        if np.any(annotated & selected):
            # validate_annotations normally makes this impossible; retain the
            # guard so future interval semantics cannot silently overwrite.
            raise AnnotationValidationError(
                f"multiple annotations select the same sample for {shot_id}"
            )
        values[selected] = int(_CLASS_TO_SAMPLE_CODE[event.event_class])
        annotated[selected] = True

    return np.ma.MaskedArray(
        values,
        mask=~annotated,
        fill_value=int(SampleCode.UNANNOTATED),
        hard_mask=True,
        copy=False,
    )


__all__ = [
    "AnnotationValidationError",
    "CSV_COLUMNS",
    "DEFAULT_ANNOTATIONS_PATH",
    "EventAnnotation",
    "EventClass",
    "KNOWN_CLASSES",
    "SCHEMA_VERSION",
    "SampleCode",
    "annotations_to_sample_mask",
    "load_annotations",
    "validate_annotations",
]
