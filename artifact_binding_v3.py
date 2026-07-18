"""Cryptographic identity checks for frozen v3 CNN artifacts.

The checkpoint is written before the JSON report, so the binding is deliberately
one-way: the report records the exact checkpoint byte hash, a deterministic hash
of the model tensors, and a canonical hash of all checkpoint metadata.  A report
cannot contain a useful hash of its own final bytes without an external signed
manifest; callers therefore record the selected report's byte hash in every
downstream prediction artifact instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch


ARTIFACT_BINDING_SCHEMA = "mst-snake-frozen-artifact-binding-v1/1"
MODEL_STATE_HASH_NAME = "mst-snake-model-state-sha256-v1"
MODEL_STATE_HASH_SCHEMA = MODEL_STATE_HASH_NAME.encode("ascii") + b"\0"


def sha256_file(path: str | Path) -> str:
    """Return the lowercase SHA-256 digest of an exact file byte stream."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_artifact_output_paths(
    outputs: Mapping[str, str | Path],
    *,
    protected_inputs: Mapping[str, str | Path] | None = None,
) -> dict[str, Path]:
    """Resolve artifact paths and reject output aliases before any write.

    Exact resolved-path equality catches ordinary collisions, while
    :func:`os.path.samefile` also catches existing hard-link aliases.  Existing
    output *files* remain valid destinations so an intentional rerun can replace
    them atomically; directories and every protected input are always refused.
    """

    if not outputs:
        raise ValueError("At least one artifact output path is required")
    resolved_outputs = {
        str(name): Path(path).expanduser().resolve()
        for name, path in outputs.items()
    }
    protected = {
        str(name): Path(path).expanduser().resolve()
        for name, path in (protected_inputs or {}).items()
    }

    def aliases(first: Path, second: Path) -> bool:
        if first == second:
            return True
        if first.exists() and second.exists():
            try:
                return os.path.samefile(first, second)
            except OSError:
                return False
        return False

    output_items = list(resolved_outputs.items())
    for index, (left_name, left_path) in enumerate(output_items):
        if left_path.exists() and left_path.is_dir():
            raise ValueError(
                f"Artifact output {left_name!r} resolves to a directory: {left_path}"
            )
        for right_name, right_path in output_items[index + 1 :]:
            if aliases(left_path, right_path):
                raise ValueError(
                    "Artifact outputs must be distinct: "
                    f"{left_name!r} and {right_name!r} both resolve to {left_path}"
                )
        for input_name, input_path in protected.items():
            if aliases(left_path, input_path):
                raise ValueError(
                    f"Artifact output {left_name!r} would overwrite protected input "
                    f"{input_name!r}: {input_path}"
                )
    return resolved_outputs


def canonical_json_sha256(value: Any) -> str:
    """Hash a JSON-compatible value with one strict canonical serialization."""

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _frame(payload: bytes) -> bytes:
    return struct.pack("<Q", len(payload)) + payload


def model_state_sha256(model_state: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor names, dtypes, shapes, and canonical contiguous CPU bytes.

    ``torch.save`` bytes can vary with unrelated checkpoint fields.  This digest
    addresses only the numerical model state and is stable across batch size,
    device placement, mapping insertion order, and checkpoint destination.
    """

    if not isinstance(model_state, Mapping) or not model_state:
        raise ValueError("model_state must be a non-empty tensor mapping")
    digest = hashlib.sha256(MODEL_STATE_HASH_SCHEMA)
    for name in sorted(model_state):
        tensor = model_state[name]
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("model_state must map string names to tensors")
        if tensor.layout is not torch.strided or tensor.is_quantized:
            raise TypeError(f"Unsupported tensor representation for {name!r}")
        value = tensor.detach().cpu().contiguous()
        # Flatten only for byte reinterpretation; the original dimensionality
        # and shape are framed separately below. This also supports scalar
        # buffers such as BatchNorm's ``num_batches_tracked``.
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
        digest.update(_frame(name.encode("utf-8")))
        digest.update(_frame(str(value.dtype).encode("ascii")))
        digest.update(struct.pack("<Q", value.ndim))
        for dimension in value.shape:
            digest.update(struct.pack("<q", int(dimension)))
        digest.update(_frame(raw))
    return digest.hexdigest()


def atomic_torch_save(payload: Mapping[str, Any], destination: str | Path) -> Path:
    """Atomically replace a checkpoint after a complete temporary save."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def build_report_artifact_binding(
    checkpoint_path: str | Path,
    checkpoint_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the report-side binding after the checkpoint has been saved."""

    model_state = checkpoint_payload.get("model_state")
    metadata = checkpoint_payload.get("metadata")
    if not isinstance(model_state, Mapping) or not isinstance(metadata, Mapping):
        raise ValueError("checkpoint payload lacks model_state or metadata")
    state_hash = model_state_sha256(model_state)
    if metadata.get("model_state_sha256") != state_hash:
        raise ValueError("checkpoint metadata does not bind its exact model state")
    return {
        "schema": ARTIFACT_BINDING_SCHEMA,
        "model_state_hash_schema": MODEL_STATE_HASH_NAME,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "model_state_sha256": state_hash,
        "checkpoint_metadata_sha256": canonical_json_sha256(metadata),
        "binding_scope": (
            "The report is bound to exact checkpoint bytes, deterministic model-state "
            "bytes, and canonical checkpoint metadata. The report's own byte hash is "
            "recorded by each downstream output because a file cannot self-contain its "
            "final SHA-256 digest."
        ),
    }


def _require_canonical_match(first: Any, second: Any, context: str) -> None:
    try:
        matches = canonical_json_sha256(first) == canonical_json_sha256(second)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} is not strict JSON-compatible metadata") from exc
    if not matches:
        raise ValueError(f"Report and checkpoint disagree on {context}")


@dataclass(frozen=True, slots=True)
class VerifiedCheckpointReport:
    """A checkpoint/report pair whose frozen identity and contract were verified."""

    checkpoint: dict[str, Any]
    report: dict[str, Any]
    checkpoint_sha256: str
    report_sha256: str
    model_state_sha256: str
    checkpoint_metadata_sha256: str


def verify_checkpoint_report_binding(
    *,
    checkpoint_path: str | Path,
    checkpoint: Mapping[str, Any],
    report: Mapping[str, Any],
    checkpoint_sha256: str | None = None,
    report_sha256: str = "",
    expected_report_schema: str,
) -> VerifiedCheckpointReport:
    """Reject a swapped state, stale report, or configuration-mismatched pair."""

    if report.get("schema") != expected_report_schema:
        raise ValueError("Training report has an incompatible schema")
    model_state = checkpoint.get("model_state")
    metadata = checkpoint.get("metadata")
    if not isinstance(model_state, Mapping) or not isinstance(metadata, Mapping):
        raise ValueError("Checkpoint lacks model_state or metadata")
    binding = report.get("artifact_binding")
    if not isinstance(binding, Mapping) or binding.get("schema") != ARTIFACT_BINDING_SCHEMA:
        raise ValueError(
            "Training report is an unbound legacy artifact; retrain/export it with "
            "the frozen v3 artifact-binding contract"
        )
    if binding.get("model_state_hash_schema") != MODEL_STATE_HASH_NAME:
        raise ValueError("Training report uses an unsupported model-state hash schema")

    file_hash = checkpoint_sha256 or sha256_file(checkpoint_path)
    if binding.get("checkpoint_sha256") != file_hash:
        raise ValueError("Training report is bound to different checkpoint bytes")
    state_hash = model_state_sha256(model_state)
    if metadata.get("model_state_sha256") != state_hash:
        raise ValueError("Checkpoint metadata model-state hash mismatch")
    if binding.get("model_state_sha256") != state_hash:
        raise ValueError("Training report is bound to a different model state")
    metadata_hash = canonical_json_sha256(metadata)
    if binding.get("checkpoint_metadata_sha256") != metadata_hash:
        raise ValueError("Training report is bound to different checkpoint metadata")

    report_model = report.get("model")
    if not isinstance(report_model, Mapping):
        raise ValueError("Training report lacks model metadata")
    contract = (
        (report_model.get("class"), metadata.get("model_class"), "model class"),
        (
            report_model.get("constructor_config"),
            metadata.get("model_constructor_config"),
            "model constructor config",
        ),
        (report_model.get("best_epoch"), metadata.get("best_epoch"), "best epoch"),
        (report.get("decision_threshold"), metadata.get("decision_threshold"), "threshold"),
        (
            report.get("score_calibration"),
            metadata.get("score_calibration"),
            "score calibration",
        ),
        (report.get("window_config"), metadata.get("window_config"), "window config"),
        (report.get("training_config"), metadata.get("training_config"), "training config"),
        (report.get("split"), metadata.get("split_shot_names"), "shot split"),
        (report.get("split_counts"), metadata.get("split_counts"), "split counts"),
        (
            report.get("runtime_provenance"),
            metadata.get("runtime_provenance"),
            "runtime provenance",
        ),
        (
            report.get("source_provenance"),
            metadata.get("source_provenance"),
            "source provenance",
        ),
        (
            report.get("reference_provenance"),
            metadata.get("reference_provenance"),
            "reference provenance",
        ),
        (
            report.get("publication_positive_evaluation"),
            metadata.get("publication_positive_evaluation"),
            "publication-positive evaluation",
        ),
        (
            report.get("feature_schema"),
            metadata.get("feature_schema"),
            "feature schema",
        ),
        (
            report.get("postprocessing_config"),
            metadata.get("postprocessing_config"),
            "postprocessing config",
        ),
        (
            report.get("evaluation_scope_contract"),
            metadata.get("evaluation_scope_contract"),
            "evaluation scope contract",
        ),
        (
            report.get("calibration_continuous_weak_teacher_metrics"),
            checkpoint.get("calibration_metrics"),
            "calibration metrics",
        ),
        (
            report.get("test_continuous_weak_teacher_metrics"),
            checkpoint.get("test_metrics"),
            "test window metrics",
        ),
        (
            report.get("test_continuous_event_metrics"),
            checkpoint.get("test_event_metrics"),
            "test event metrics",
        ),
    )
    for report_value, checkpoint_value, context in contract:
        _require_canonical_match(report_value, checkpoint_value, context)

    return VerifiedCheckpointReport(
        checkpoint=dict(checkpoint),
        report=dict(report),
        checkpoint_sha256=file_hash,
        report_sha256=report_sha256,
        model_state_sha256=state_hash,
        checkpoint_metadata_sha256=metadata_hash,
    )


def load_verified_checkpoint_report(
    checkpoint_path: str | Path,
    report_path: str | Path,
    *,
    expected_report_schema: str,
) -> VerifiedCheckpointReport:
    """Read and verify a pair while detecting concurrent file replacement."""

    checkpoint_file = Path(checkpoint_path).resolve()
    report_file = Path(report_path).resolve()
    report_bytes = report_file.read_bytes()
    report_hash = hashlib.sha256(report_bytes).hexdigest()
    report = json.loads(report_bytes.decode("utf-8-sig"))
    checkpoint_hash = sha256_file(checkpoint_file)
    if not isinstance(report, Mapping):
        raise ValueError("Training report must be a mapping")
    binding = report.get("artifact_binding")
    if not isinstance(binding, Mapping) or binding.get("schema") != ARTIFACT_BINDING_SCHEMA:
        raise ValueError(
            "Training report is an unbound legacy artifact; retrain/export it with "
            "the frozen v3 artifact-binding contract"
        )
    if binding.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Training report is bound to different checkpoint bytes")
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    if sha256_file(checkpoint_file) != checkpoint_hash:
        raise ValueError("Checkpoint changed while it was being loaded")
    if hashlib.sha256(report_file.read_bytes()).hexdigest() != report_hash:
        raise ValueError("Training report changed while it was being loaded")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint and report must be mappings")
    return verify_checkpoint_report_binding(
        checkpoint_path=checkpoint_file,
        checkpoint=checkpoint,
        report=report,
        checkpoint_sha256=checkpoint_hash,
        report_sha256=report_hash,
        expected_report_schema=expected_report_schema,
    )


__all__ = (
    "ARTIFACT_BINDING_SCHEMA",
    "MODEL_STATE_HASH_NAME",
    "MODEL_STATE_HASH_SCHEMA",
    "VerifiedCheckpointReport",
    "atomic_torch_save",
    "build_report_artifact_binding",
    "canonical_json_sha256",
    "load_verified_checkpoint_report",
    "model_state_sha256",
    "sha256_file",
    "validate_artifact_output_paths",
    "verify_checkpoint_report_binding",
)
