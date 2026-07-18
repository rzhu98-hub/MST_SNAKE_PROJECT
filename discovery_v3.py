"""Exploratory physical and latent-feature discovery for the frozen V3 model.

The command-line entry point analyzes every FIR shot, writes scalar physical
descriptors, extracts a CNN embedding for every continuous model candidate, and
performs label-free clustering with bootstrap stability diagnostics.  It also
provides a second, unlabeled representation: PCA of candidate-averaged input
windows.  That comparison matters because the supervised CNN representation is
necessarily biased toward its Schmall-2025 weak-teacher training target.

Neither clustering path creates ground truth or new physics facts.  The outputs
are an auditable shortlist of repeatable patterns and outliers for scientists to
cross-check against independent MST diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from cnn_v3 import build_inference_windows, preprocess_fir_shot
from event_characterization import (
    DENSITY_CRASH_PROXY_CAVEAT,
    CrashProxyConfig,
    characterize_detection_result,
    detect_density_crash_proxies,
)
from paper_detector import (
    DetectorConfig,
    detect_density_snakes,
    load_fir_hdf5,
    resample_fir,
)
from self_supervised_v3 import (
    SSL_ARTIFACT_BINDING_SCHEMA,
    SSL_CHECKPOINT_SCHEMA,
    SSL_REPORT_SCHEMA,
    verify_ssl_source_provenance,
)
from training_v3 import calibrated_probabilities_from_logits
from v3_pipeline import load_weak_teacher_cache
from visualize_v3 import load_v3_checkpoint_report


DISCOVERY_SCHEMA = "mst-snake-exploratory-discovery-v3/2"
SSL_CANONICAL_CHECKPOINT_REPORT_FIELDS: tuple[str, ...] = (
    "objective",
    "label_usage",
    "model_class",
    "model_config",
    "embedding_dim",
    "masking_config",
    "training_config",
    "window_config",
    "split",
    "channel_scales",
    "best_epoch",
    "history",
    "reconstruction_metrics",
    "parameter_count",
    "software",
    "provenance",
    "interpretation",
    "artifact_binding",
)


@dataclass(frozen=True, slots=True)
class CandidateInterval:
    """One contiguous above-threshold interval on a complete probability trace."""

    start_time_s: float
    end_time_s: float
    indices: np.ndarray

    @property
    def duration_s(self) -> float:
        return self.end_time_s - self.start_time_s


@dataclass(frozen=True, slots=True)
class ClusteringOutput:
    """Exploratory clustering result and per-sample stability diagnostics."""

    labels: np.ndarray
    outlier_score: np.ndarray
    outlier_percentile: np.ndarray
    assignment_stability: np.ndarray
    pca_coordinates: np.ndarray
    summary: dict[str, Any]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_arrays(time_s: np.ndarray, data: np.ndarray) -> str:
    """Hash numerical HDF5 contents using the weak-cache convention."""

    digest = hashlib.sha256()
    for array in (np.asarray(time_s), np.asarray(data)):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def continuous_candidate_intervals(
    centre_times_s: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
    minimum_duration_s: float = 1.0e-3,
) -> tuple[CandidateInterval, ...]:
    """Convert a regularly sampled probability trace into contiguous candidates."""

    times = np.asarray(centre_times_s, dtype=float)
    probability = np.asarray(probabilities, dtype=float)
    if times.ndim != 1 or probability.shape != times.shape:
        raise ValueError("centre_times_s and probabilities must be matching vectors")
    if len(times) < 2 or not np.all(np.diff(times) > 0.0):
        raise ValueError("At least two strictly increasing centre times are required")
    if not np.all(np.isfinite(probability)):
        raise ValueError("probabilities must be finite")
    if not 0.0 <= threshold <= 1.0 or minimum_duration_s <= 0.0:
        raise ValueError("Invalid threshold or minimum duration")
    step = float(np.median(np.diff(times)))
    positive = np.flatnonzero(probability >= threshold)
    if not len(positive):
        return ()
    breaks = np.flatnonzero(np.diff(positive) > 1) + 1
    groups = np.split(positive, breaks)
    intervals: list[CandidateInterval] = []
    for indices in groups:
        start = float(times[indices[0]] - 0.5 * step)
        end = float(times[indices[-1]] + 0.5 * step)
        if end - start + 1.0e-12 >= minimum_duration_s:
            intervals.append(CandidateInterval(start, end, indices.astype(np.int64)))
    return tuple(intervals)


def interval_iou(first: tuple[float, float], second: tuple[float, float]) -> float:
    overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
    union = max(first[1], second[1]) - min(first[0], second[0])
    return overlap / union if union > 0.0 else 0.0


def _aligned_labels(reference: np.ndarray, proposed: np.ndarray, n_clusters: int) -> np.ndarray:
    contingency = np.zeros((n_clusters, n_clusters), dtype=int)
    for ref, other in zip(reference, proposed, strict=True):
        contingency[int(ref), int(other)] += 1
    rows, columns = linear_sum_assignment(-contingency)
    mapping = {int(column): int(row) for row, column in zip(rows, columns, strict=True)}
    return np.asarray([mapping.get(int(value), int(value)) for value in proposed], dtype=int)


def exploratory_clustering(
    representations: np.ndarray,
    *,
    group_ids: Sequence[str] | None = None,
    seed: int = 42,
    bootstrap_replicates: int = 100,
    maximum_clusters: int = 8,
) -> ClusteringOutput:
    """Cluster without labels and quantify bootstrap assignment stability.

    Diagonal Gaussian mixtures are compared by BIC, including the one-component
    null model.  The silhouette and minimum-size guards keep weak/tiny partitions
    from being published.  Importantly, the published assignments and bootstrap
    refits come from that same selected mixture family; they are not substituted
    with assignments from a different clustering algorithm.
    """

    values = np.asarray(representations, dtype=float)
    if values.ndim != 2 or len(values) < 1 or not np.all(np.isfinite(values)):
        raise ValueError("representations must be a finite non-empty matrix")
    if bootstrap_replicates < 0 or maximum_clusters < 2:
        raise ValueError("Invalid clustering settings")
    groups = (
        np.arange(len(values)).astype(str)
        if group_ids is None
        else np.asarray(group_ids, dtype=str)
    )
    if groups.shape != (len(values),) or np.any(groups == ""):
        raise ValueError("group_ids must contain one non-empty id per representation")
    unique_groups = np.unique(groups)
    scaled = StandardScaler().fit_transform(values)
    pca_components = max(1, min(10, len(values) - 1, values.shape[1]))
    if len(values) == 1:
        coordinates = np.zeros((1, 1), dtype=float)
        explained = np.array([0.0])
    else:
        pca = PCA(n_components=pca_components, random_state=seed)
        coordinates = pca.fit_transform(scaled)
        explained = pca.explained_variance_ratio_

    if len(values) < 4:
        labels = np.zeros(len(values), dtype=int)
        selected_k = 1
        silhouette_by_k: dict[str, float] = {}
        bic_by_k: dict[str, float] = {}
    else:
        largest_k = min(maximum_clusters, len(values) - 1)
        scores: dict[int, float] = {}
        bic_values: dict[int, float] = {}
        minimum_sizes: dict[int, int] = {}
        mixture_labels: dict[int, np.ndarray] = {}
        # Unlike silhouette-only selection, diagonal-Gaussian BIC includes the
        # one-cluster null model.  This prevents the analysis from forcing a
        # partition onto a simple unimodal cloud merely because k>=2 was the
        # only choice offered.
        for k in range(1, largest_k + 1):
            mixture = GaussianMixture(
                n_components=k,
                covariance_type="diag",
                reg_covar=1.0e-5,
                n_init=10,
                random_state=seed,
            ).fit(coordinates)
            candidate_labels = mixture.predict(coordinates).astype(int)
            mixture_labels[k] = candidate_labels
            bic_values[k] = float(mixture.bic(coordinates))
            if k < 2:
                continue
            if len(np.unique(candidate_labels)) > 1:
                scores[k] = float(silhouette_score(coordinates, candidate_labels))
                minimum_sizes[k] = int(
                    np.min(np.bincount(candidate_labels, minlength=k))
                )
        minimum_cluster_size = max(4, int(math.ceil(0.10 * len(values))))
        # A weak or tiny partition is not useful enough to name as a cluster,
        # even if a flexible mixture improves BIC.  k=1 is always feasible.
        feasible = [1] + [
            k
            for k in range(2, largest_k + 1)
            if scores.get(k, -math.inf) >= 0.20
            and minimum_sizes.get(k, 0) >= minimum_cluster_size
        ]
        selected_k = min(feasible, key=lambda k: (bic_values[k], k))
        if selected_k == 1:
            labels = np.zeros(len(values), dtype=int)
        else:
            labels = mixture_labels[selected_k].copy()
        silhouette_by_k = {str(k): float(value) for k, value in sorted(scores.items())}
        bic_by_k = {str(k): float(value) for k, value in sorted(bic_values.items())}

    if len(values) >= 5:
        isolation = IsolationForest(
            n_estimators=400,
            contamination="auto",
            random_state=seed,
            n_jobs=1,
        )
        isolation.fit(coordinates)
        outlier_score = -isolation.score_samples(coordinates)
    else:
        center = np.median(coordinates, axis=0)
        outlier_score = np.linalg.norm(coordinates - center[None, :], axis=1)
    order = np.argsort(np.argsort(outlier_score, kind="stable"), kind="stable")
    outlier_percentile = (order + 1) / len(values)

    rng = np.random.default_rng(seed + 1777)
    agreement = np.ones((max(1, bootstrap_replicates), len(values)), dtype=bool)
    ari_values: list[float] = []
    if selected_k > 1 and bootstrap_replicates:
        agreement = np.zeros((bootstrap_replicates, len(values)), dtype=bool)
        for replicate in range(bootstrap_replicates):
            sampled_groups = rng.choice(
                unique_groups, size=len(unique_groups), replace=True
            )
            sample = np.concatenate(
                [np.flatnonzero(groups == group) for group in sampled_groups]
            )
            model = GaussianMixture(
                n_components=selected_k,
                covariance_type="diag",
                reg_covar=1.0e-5,
                n_init=5,
                random_state=seed + replicate + 1,
            ).fit(coordinates[sample])
            predicted = model.predict(coordinates)
            aligned = _aligned_labels(labels, predicted, selected_k)
            agreement[replicate] = aligned == labels
            ari_values.append(float(adjusted_rand_score(labels, predicted)))
    assignment_stability = agreement.mean(axis=0)
    summary = {
        "samples": int(len(values)),
        "input_dimensions": int(values.shape[1]),
        "pca_components": int(coordinates.shape[1]),
        "pca_explained_variance_ratio": explained.tolist(),
        "pca_explained_variance_total": float(np.sum(explained)),
        "selected_clusters": int(selected_k),
        "selection_method": (
            "minimum diagonal-Gaussian BIC including the k=1 null model, with "
            "a 0.20 silhouette floor and minimum cluster-size guard for k>1; "
            "no event labels used"
        ),
        "assignment_model": (
            "selected diagonal-covariance GaussianMixture; the same model family "
            "is used for bootstrap stability"
        ),
        "bootstrap_unit": "group" if group_ids is not None else "sample",
        "bootstrap_groups": int(len(unique_groups)),
        "minimum_cluster_size": int(
            minimum_cluster_size if len(values) >= 4 else len(values)
        ),
        "minimum_cluster_size_by_k": {
            str(k): int(value) for k, value in sorted(minimum_sizes.items())
        }
        if len(values) >= 4
        else {},
        "bic_by_k": bic_by_k,
        "silhouette_by_k": silhouette_by_k,
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_adjusted_rand_median": float(np.median(ari_values))
        if ari_values
        else None,
        "bootstrap_adjusted_rand_05": float(np.quantile(ari_values, 0.05))
        if ari_values
        else None,
        "bootstrap_adjusted_rand_95": float(np.quantile(ari_values, 0.95))
        if ari_values
        else None,
        "assignment_stability_median": float(np.median(assignment_stability)),
        "outlier_method": "IsolationForest on standardized PCA coordinates",
    }
    return ClusteringOutput(
        labels=labels,
        outlier_score=outlier_score,
        outlier_percentile=outlier_percentile,
        assignment_stability=assignment_stability,
        pca_coordinates=coordinates,
        summary=summary,
    )


def aggregate_time_aligned_embeddings(
    embedding_values: np.ndarray,
    embedding_shot_ids: np.ndarray,
    embedding_centre_times_s: np.ndarray,
    *,
    shot_id: str,
    start_time_s: float,
    end_time_s: float,
) -> tuple[np.ndarray | None, int]:
    """Average label-free window embeddings whose centres lie in a candidate."""

    values = np.asarray(embedding_values, dtype=float)
    shots = np.asarray(embedding_shot_ids).astype(str)
    times = np.asarray(embedding_centre_times_s, dtype=float)
    if values.ndim != 2 or shots.shape != (len(values),) or times.shape != (len(values),):
        raise ValueError("Embedding values, shot IDs, and centre times do not align")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(times)):
        raise ValueError("Embedding archive contains non-finite values")
    if not math.isfinite(start_time_s) or not math.isfinite(end_time_s) or end_time_s <= start_time_s:
        raise ValueError("Candidate interval must be finite and increasing")
    selected = (
        (shots == str(shot_id))
        & (times >= start_time_s)
        & (times <= end_time_s)
    )
    count = int(selected.sum())
    if not count:
        return None, 0
    return np.mean(values[selected], axis=0), count


def _predict_with_representations(
    model: torch.nn.Module,
    features: np.ndarray,
    *,
    batch_size: int,
    score_slope: float,
    score_intercept: float,
) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    logits: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[begin : begin + batch_size]).to(device)
            batch_logits = model(batch)
            embedding = model.extract_embedding(batch)
            logits.append(batch_logits.cpu().numpy())
            embeddings.append(embedding.cpu().numpy())
    probabilities = calibrated_probabilities_from_logits(
        np.concatenate(logits).reshape(-1),
        slope=score_slope,
        intercept=score_intercept,
    )
    return probabilities, np.concatenate(embeddings)


def _split_roles(report: Mapping[str, Any]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for role, shot_ids in report.get("split", {}).items():
        for shot_id in shot_ids:
            roles[str(shot_id)] = str(role)
    return roles


def _candidate_crash_summary(
    interval: CandidateInterval,
    proxies: Sequence[Any],
) -> dict[str, Any]:
    """Describe time containment only, without implying physical survival.

    A proxy selected here is inside a contiguous above-threshold CNN candidate by
    construction.  Comparing probability immediately before and after that point
    would therefore be nearly tautological and is not a resilience measurement.
    """

    selected = [
        proxy
        for proxy in proxies
        if interval.start_time_s <= proxy.time_s <= interval.end_time_s
    ]
    return {
        "density_crash_proxy_count": len(selected),
        "cnn_candidate_spans_density_crash_proxy": bool(selected),
        "cnn_proxy_relation_definition": (
            "proxy timestamp lies inside the contiguous above-threshold candidate"
        ),
    }


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for record in records:
        for key in record:
            if key not in fields:
                fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def load_verified_self_supervised_archive(
    embedding_path: str | Path,
    report_path: str | Path,
    *,
    weak_teacher_cache_sha256: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load SSL embeddings only after checkpoint-authoritative verification."""

    embedding_file = Path(embedding_path).resolve()
    ssl_report_file = Path(report_path).resolve()
    if not embedding_file.is_file() or not ssl_report_file.is_file():
        raise FileNotFoundError("Self-supervised embedding archive/report pair is incomplete")
    with ssl_report_file.open(encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("schema") != SSL_REPORT_SCHEMA:
        raise ValueError("Unsupported self-supervised report schema")
    checkpoint = Path(str(report.get("checkpoint", ""))).resolve()
    if not checkpoint.is_file() or _file_sha256(checkpoint) != report.get(
        "checkpoint_sha256"
    ):
        raise ValueError("Self-supervised checkpoint provenance cannot be verified")

    checkpoint_payload = torch.load(
        checkpoint, map_location="cpu", weights_only=True
    )
    if (
        not isinstance(checkpoint_payload, Mapping)
        or checkpoint_payload.get("schema") != SSL_CHECKPOINT_SCHEMA
    ):
        raise ValueError("Unsupported self-supervised checkpoint schema")
    for field in SSL_CANONICAL_CHECKPOINT_REPORT_FIELDS:
        if _json_safe(report.get(field)) != _json_safe(
            checkpoint_payload.get(field)
        ):
            raise ValueError(
                "Self-supervised report disagrees with checkpoint canonical "
                f"field: {field}"
            )

    binding = checkpoint_payload.get("artifact_binding")
    if (
        not isinstance(binding, Mapping)
        or binding.get("schema") != SSL_ARTIFACT_BINDING_SCHEMA
    ):
        raise ValueError("Self-supervised checkpoint lacks an artifact binding")
    bound_report_metadata = binding.get("report_metadata")
    if not isinstance(bound_report_metadata, Mapping):
        raise ValueError("Self-supervised artifact report binding is malformed")
    for field in ("corpus", "embeddings", "scientific_status"):
        if _json_safe(report.get(field)) != _json_safe(
            bound_report_metadata.get(field)
        ):
            raise ValueError(
                "Self-supervised report disagrees with bound metadata field: "
                f"{field}"
            )
    if report.get("scientific_status") != checkpoint_payload.get("interpretation"):
        raise ValueError(
            "Self-supervised scientific status disagrees with its checkpoint"
        )

    embedding_hash = _file_sha256(embedding_file)
    if (
        report.get("embedding_file_sha256") != embedding_hash
        or binding.get("embedding_archive_sha256") != embedding_hash
    ):
        raise ValueError(
            "Self-supervised embedding hash disagrees with its checkpoint binding"
        )
    provenance = checkpoint_payload.get("provenance")
    if not isinstance(provenance, Mapping) or provenance.get(
        "weak_teacher_cache_sha256"
    ) != weak_teacher_cache_sha256:
        raise ValueError(
            "Self-supervised checkpoint used a different hashed shot manifest"
        )
    label_usage = checkpoint_payload.get("label_usage")
    if not isinstance(label_usage, Mapping) or any(
        label_usage.get(key) is not False
        for key in (
            "event_labels_used",
            "expert_annotations_used",
            "weak_teacher_events_used",
        )
    ):
        raise ValueError("Self-supervised checkpoint does not attest label-free training")
    verified_source_hashes = verify_ssl_source_provenance(provenance)

    with np.load(embedding_file, allow_pickle=False) as archive_file:
        required = {"embeddings", "shot_ids", "centre_times_s"}
        missing = required - set(archive_file.files)
        if missing:
            raise ValueError(f"Self-supervised archive lacks {sorted(missing)}")
        archive_manifest = {
            name: {
                "shape": list(np.asarray(archive_file[name]).shape),
                "dtype": np.asarray(archive_file[name]).dtype.str,
            }
            for name in sorted(archive_file.files)
        }
        archive = {key: np.asarray(archive_file[key]) for key in required}
    if _json_safe(binding.get("embedding_archive_arrays")) != archive_manifest:
        raise ValueError(
            "Self-supervised archive arrays disagree with checkpoint binding"
        )
    values = archive["embeddings"]
    rows = len(values)
    if values.ndim != 2 or archive["shot_ids"].shape != (rows,) or archive[
        "centre_times_s"
    ].shape != (rows,):
        raise ValueError("Self-supervised archive arrays do not align")
    if not np.all(np.isfinite(values)) or not np.all(
        np.isfinite(archive["centre_times_s"])
    ):
        raise ValueError("Self-supervised archive contains non-finite values")
    expected_shape = report.get("embeddings", {}).get("shape")
    if list(values.shape) != expected_shape:
        raise ValueError("Self-supervised archive shape disagrees with its report")
    verified = {
        "embedding_archive": str(embedding_file),
        "embedding_archive_sha256": embedding_hash,
        "report": str(ssl_report_file),
        "report_sha256": _file_sha256(ssl_report_file),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": report["checkpoint_sha256"],
        "source": str(provenance["source_file"]),
        "source_sha256": provenance["source_sha256"],
        "source_files_sha256": verified_source_hashes,
        "best_epoch": report.get("best_epoch"),
        "reconstruction_metrics": report.get("reconstruction_metrics"),
    }
    return archive, verified


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _cluster_profiles(
    candidate_rows: Sequence[Mapping[str, Any]],
    labels: np.ndarray,
) -> dict[str, Any]:
    fields = (
        "duration_ms",
        "probability_mean",
        "probability_min",
        "best_paper_overlap_iou",
        "density_crash_proxy_count",
        "matched_paper_frequency_mean_hz",
        "matched_paper_frequency_drift_hz_per_ms",
        "matched_paper_mean_amplitude_m",
        "matched_paper_contour_width_m",
        "matched_paper_quality_score",
        "matched_paper_estimated_rotation_cycles",
    )
    profiles: dict[str, Any] = {}
    for cluster in np.unique(labels):
        indices = np.flatnonzero(labels == cluster)
        profile: dict[str, Any] = {"candidate_count": int(len(indices))}
        for field in fields:
            values = np.asarray([candidate_rows[index][field] for index in indices], dtype=float)
            finite = values[np.isfinite(values)]
            profile[f"{field}_median"] = float(np.median(finite)) if len(finite) else None
        profiles[str(int(cluster))] = profile
    return profiles


def _finite_median(records: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values: list[float] = []
    for record in records:
        value = record.get(field)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            values.append(numeric)
    return float(np.median(values)) if values else None


def run_discovery(
    *,
    data_dir: str | Path,
    weak_teacher_cache: str | Path,
    checkpoint_path: str | Path,
    report_path: str | Path,
    output_dir: str | Path,
    self_supervised_embeddings: str | Path | None = None,
    self_supervised_report: str | Path | None = None,
    device: str = "auto",
    batch_size: int = 256,
    physical_bootstrap_samples: int = 300,
    cluster_bootstrap_replicates: int = 100,
    seed: int = 42,
    selected_shots: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Analyze shots and save event, proxy, candidate, and discovery tables."""

    if batch_size < 1 or physical_bootstrap_samples < 1:
        raise ValueError("batch_size and physical_bootstrap_samples must be positive")
    data_root = Path(data_dir).resolve()
    cache_path = Path(weak_teacher_cache).resolve()
    checkpoint = Path(checkpoint_path).resolve()
    training_report = Path(report_path).resolve()
    output = Path(output_dir).resolve()
    loaded = load_v3_checkpoint_report(
        checkpoint_path=checkpoint,
        report_path=training_report,
        device=device,
    )
    payload = load_weak_teacher_cache(cache_path)

    expected_hash = loaded.checkpoint_metadata["preprocessing_config"].get(
        "weak_teacher_cache_sha256"
    )
    actual_hash = _file_sha256(cache_path)
    if expected_hash is not None and expected_hash != actual_hash:
        raise ValueError("Weak-teacher cache differs from frozen checkpoint provenance")

    ssl_path = (
        None
        if self_supervised_embeddings is None
        else Path(self_supervised_embeddings).resolve()
    )
    ssl_archive: dict[str, np.ndarray] | None = None
    ssl_verified_provenance: dict[str, Any] | None = None
    if ssl_path is not None:
        if self_supervised_report is None:
            raise ValueError("A self-supervised report is required with the embedding archive")
        ssl_archive, ssl_verified_provenance = load_verified_self_supervised_archive(
            ssl_path,
            self_supervised_report,
            weak_teacher_cache_sha256=actual_hash,
        )

    records = list(payload["shots"])
    if selected_shots is not None:
        wanted = set(selected_shots)
        records = [record for record in records if record["shot_id"] in wanted]
        missing = wanted - {record["shot_id"] for record in records}
        if missing:
            raise ValueError(f"Unknown selected shots: {sorted(missing)}")
    detector_config_raw = dict(payload["detector"]["config"])
    detector_config_raw["chord_radii_m"] = tuple(detector_config_raw["chord_radii_m"])
    detector_config = DetectorConfig(**detector_config_raw)
    roles = _split_roles(loaded.report)
    event_minimum_s = float(
        loaded.report.get("training_config", {}).get("event_min_duration_s", 1.0e-3)
    )

    physical_rows: list[dict[str, Any]] = []
    crash_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    cnn_representations: list[np.ndarray] = []
    raw_representations: list[np.ndarray] = []
    ssl_representations: list[np.ndarray | None] = []

    for shot_number, record in enumerate(records, start=1):
        shot_id = str(record["shot_id"])
        print(f"[{shot_number:02d}/{len(records):02d}] {shot_id}", flush=True)
        raw_time, raw_data = load_fir_hdf5(data_root / record["file_name"])
        if _sha256_arrays(raw_time, raw_data) != str(record["content_sha256"]):
            raise ValueError(f"Current HDF5 numerical contents differ from cache: {shot_id}")

        physical_time, physical_data, _ = resample_fir(
            raw_time, raw_data, detector_config.target_sample_rate_hz
        )
        detection = detect_density_snakes(physical_time, physical_data, detector_config)
        proxies = detect_density_crash_proxies(
            physical_time, physical_data, CrashProxyConfig(), assess_stability=True
        )
        shot_physical = characterize_detection_result(
            shot_id,
            detection,
            proxies,
            bootstrap_samples=physical_bootstrap_samples,
            seed=seed + shot_number * 100_003,
        )
        for row in shot_physical:
            row["dataset_split_role"] = roles.get(shot_id, "unassigned")
        physical_rows.extend(shot_physical)

        cnn_time, cnn_data, _ = resample_fir(
            raw_time, raw_data, loaded.config.sample_rate_hz
        )
        density_relative, _, _ = preprocess_fir_shot(
            cnn_time,
            cnn_data,
            baseline_end_s=loaded.config.baseline_end_s,
            scale_percentile=loaded.config.scale_percentile,
            plasma_fraction=loaded.config.plasma_fraction,
            clip_range=loaded.config.clip_range,
        )
        features, metadata = build_inference_windows(
            density_relative,
            cnn_time,
            window_ms=loaded.config.window_ms,
            stride_ms=loaded.config.stride_ms,
        )
        probabilities, embeddings = _predict_with_representations(
            loaded.model,
            features,
            batch_size=batch_size,
            score_slope=loaded.config.score_calibration_slope,
            score_intercept=loaded.config.score_calibration_intercept,
        )
        intervals = continuous_candidate_intervals(
            metadata.centre_times,
            probabilities,
            threshold=loaded.config.threshold,
            minimum_duration_s=event_minimum_s,
        )

        shot_candidate_ids: list[str] = []
        for candidate_index, interval in enumerate(intervals):
            candidate_id = f"{shot_id}:cnn:{candidate_index:03d}"
            shot_candidate_ids.append(candidate_id)
            interval_tuple = (interval.start_time_s, interval.end_time_s)
            overlaps = [
                interval_iou(interval_tuple, (event.start_time_s, event.end_time_s))
                for event in detection.events
            ]
            raw_best_index = int(np.argmax(overlaps)) if overlaps else None
            best_iou = (
                float(overlaps[raw_best_index]) if raw_best_index is not None else 0.0
            )
            best_index = raw_best_index if best_iou > 0.0 else None
            matched_physics = shot_physical[best_index] if best_index is not None else None
            index = interval.indices
            candidate_embedding = np.mean(embeddings[index], axis=0)
            # This representation never sees a label: average the normalized
            # input windows first, then let the across-candidate PCA discover axes.
            raw_representation = np.mean(features[index], axis=0).reshape(-1)
            cnn_representations.append(candidate_embedding)
            raw_representations.append(raw_representation)
            if ssl_archive is None:
                ssl_embedding, ssl_window_count = None, 0
            else:
                ssl_embedding, ssl_window_count = aggregate_time_aligned_embeddings(
                    ssl_archive["embeddings"],
                    ssl_archive["shot_ids"],
                    ssl_archive["centre_times_s"],
                    shot_id=shot_id,
                    start_time_s=interval.start_time_s,
                    end_time_s=interval.end_time_s,
                )
            ssl_representations.append(ssl_embedding)
            row: dict[str, Any] = {
                "candidate_id": candidate_id,
                "shot_id": shot_id,
                "candidate_index": candidate_index,
                "dataset_split_role": roles.get(shot_id, "unassigned"),
                "start_time_s": interval.start_time_s,
                "end_time_s": interval.end_time_s,
                "duration_ms": 1e3 * interval.duration_s,
                "inference_windows": int(len(index)),
                "probability_mean": float(np.mean(probabilities[index])),
                "probability_median": float(np.median(probabilities[index])),
                "probability_min": float(np.min(probabilities[index])),
                "probability_max": float(np.max(probabilities[index])),
                "frozen_threshold": float(loaded.config.threshold),
                "best_paper_event_id": None
                if best_index is None
                else f"{shot_id}:paper:{best_index:03d}",
                "best_paper_overlap_iou": best_iou,
                "paper_overlap_is_ground_truth": False,
                "cnn_paper_consensus_status": (
                    "cnn_paper_strong_temporal_overlap"
                    if best_iou >= 0.50
                    else "cnn_paper_partial_temporal_overlap"
                    if best_iou > 0.0
                    else "cnn_only_no_paper_overlap"
                ),
                "consensus_is_validated_precision": False,
                "label_free_autoencoder_windows_aggregated": ssl_window_count,
                "exploratory_consensus_priority_score": float(
                    np.mean(probabilities[index])
                    * best_iou
                    * (
                        matched_physics["paper_detector_quality_score"]
                        if matched_physics is not None
                        else 0.0
                    )
                ),
                "matched_paper_frequency_mean_hz": None
                if matched_physics is None
                else matched_physics["frequency_mean_hz"],
                "matched_paper_frequency_drift_hz_per_ms": None
                if matched_physics is None
                else matched_physics["frequency_drift_hz_per_ms"],
                "matched_paper_mean_amplitude_m": None
                if matched_physics is None
                else 0.5
                * (
                    matched_physics["inboard_amplitude_m"]
                    + matched_physics["outboard_amplitude_m"]
                ),
                "matched_paper_contour_width_m": None
                if matched_physics is None
                else matched_physics["contour_width_median_m"],
                "matched_paper_quality_score": None
                if matched_physics is None
                else matched_physics["paper_detector_quality_score"],
                "matched_paper_estimated_rotation_cycles": None
                if matched_physics is None
                else matched_physics["estimated_rotation_cycles"],
                "matched_paper_event_spans_density_crash_proxy_fraction": None
                if matched_physics is None
                else matched_physics[
                    "event_contour_present_both_sides_fraction"
                ],
            }
            row.update(
                _candidate_crash_summary(
                    interval,
                    proxies,
                )
            )
            candidate_rows.append(row)

        # Give every contour event the reciprocal consensus state.  These
        # categories are triage signals only; neither detector is ground truth.
        for paper_index, paper_row in enumerate(shot_physical):
            paper_interval = (
                float(paper_row["start_time_s"]),
                float(paper_row["end_time_s"]),
            )
            candidate_overlaps = [
                interval_iou(
                    paper_interval,
                    (interval.start_time_s, interval.end_time_s),
                )
                for interval in intervals
            ]
            raw_candidate_index = (
                int(np.argmax(candidate_overlaps)) if candidate_overlaps else None
            )
            overlap = (
                float(candidate_overlaps[raw_candidate_index])
                if raw_candidate_index is not None
                else 0.0
            )
            candidate_index = raw_candidate_index if overlap > 0.0 else None
            paper_row.update(
                {
                    "best_cnn_candidate_id": None
                    if candidate_index is None
                    else shot_candidate_ids[candidate_index],
                    "best_cnn_overlap_iou": overlap,
                    "cnn_paper_consensus_status": (
                        "cnn_paper_strong_temporal_overlap"
                        if overlap >= 0.50
                        else "cnn_paper_partial_temporal_overlap"
                        if overlap > 0.0
                        else "paper_only_no_cnn_overlap"
                    ),
                    "consensus_is_validated_precision": False,
                }
            )

        for proxy in proxies:
            matching_paper = [
                f"{shot_id}:paper:{index:03d}"
                for index, event in enumerate(detection.events)
                if event.start_time_s <= proxy.time_s <= event.end_time_s
            ]
            matching_cnn = [
                candidate_id
                for candidate_id, interval in zip(shot_candidate_ids, intervals, strict=True)
                if interval.start_time_s <= proxy.time_s <= interval.end_time_s
            ]
            crash_row = {
                "proxy_id": f"{shot_id}:density_crash_proxy:{proxy.proxy_index:03d}",
                "shot_id": shot_id,
                "dataset_split_role": roles.get(shot_id, "unassigned"),
                **asdict(proxy),
                "containing_paper_event_ids": ";".join(matching_paper),
                "containing_cnn_candidate_ids": ";".join(matching_cnn),
            }
            crash_rows.append(crash_row)

    if not candidate_rows:
        raise RuntimeError("The frozen model produced no continuous candidates")
    cnn_matrix = np.stack(cnn_representations)
    raw_matrix = np.stack(raw_representations)
    candidate_shot_ids = np.asarray(
        [str(row["shot_id"]) for row in candidate_rows], dtype=str
    )
    cnn_clusters = exploratory_clustering(
        cnn_matrix,
        group_ids=candidate_shot_ids,
        seed=seed,
        bootstrap_replicates=cluster_bootstrap_replicates,
    )
    raw_clusters = exploratory_clustering(
        raw_matrix,
        group_ids=candidate_shot_ids,
        seed=seed + 1,
        bootstrap_replicates=cluster_bootstrap_replicates,
    )
    ssl_valid_indices = np.asarray(
        [index for index, value in enumerate(ssl_representations) if value is not None],
        dtype=int,
    )
    ssl_clusters: ClusteringOutput | None = None
    ssl_matrix: np.ndarray | None = None
    if len(ssl_valid_indices):
        ssl_matrix = np.stack(
            [ssl_representations[index] for index in ssl_valid_indices]
        )
        ssl_clusters = exploratory_clustering(
            ssl_matrix,
            group_ids=candidate_shot_ids[ssl_valid_indices],
            seed=seed + 2,
            bootstrap_replicates=cluster_bootstrap_replicates,
        )
    ssl_position = {int(original): local for local, original in enumerate(ssl_valid_indices)}
    for index, row in enumerate(candidate_rows):
        row.update(
            {
                "cnn_embedding_cluster": int(cnn_clusters.labels[index]),
                "cnn_embedding_cluster_assignment_stability": float(
                    cnn_clusters.assignment_stability[index]
                ),
                "cnn_embedding_outlier_score": float(cnn_clusters.outlier_score[index]),
                "cnn_embedding_outlier_percentile": float(
                    cnn_clusters.outlier_percentile[index]
                ),
                "unlabeled_input_pca_cluster": int(raw_clusters.labels[index]),
                "unlabeled_input_pca_cluster_assignment_stability": float(
                    raw_clusters.assignment_stability[index]
                ),
                "unlabeled_input_pca_outlier_score": float(
                    raw_clusters.outlier_score[index]
                ),
                "unlabeled_input_pca_outlier_percentile": float(
                    raw_clusters.outlier_percentile[index]
                ),
            }
        )
        for coordinate in range(cnn_matrix.shape[1]):
            row[f"cnn_embedding_{coordinate:03d}"] = float(cnn_matrix[index, coordinate])
        for coordinate in range(min(10, raw_clusters.pca_coordinates.shape[1])):
            row[f"unlabeled_input_pc_{coordinate + 1:02d}"] = float(
                raw_clusters.pca_coordinates[index, coordinate]
            )
        if ssl_clusters is not None and ssl_matrix is not None and index in ssl_position:
            local = ssl_position[index]
            row.update(
                {
                    "label_free_autoencoder_cluster": int(ssl_clusters.labels[local]),
                    "label_free_autoencoder_cluster_assignment_stability": float(
                        ssl_clusters.assignment_stability[local]
                    ),
                    "label_free_autoencoder_outlier_score": float(
                        ssl_clusters.outlier_score[local]
                    ),
                    "label_free_autoencoder_outlier_percentile": float(
                        ssl_clusters.outlier_percentile[local]
                    ),
                }
            )
            for coordinate in range(ssl_matrix.shape[1]):
                row[f"label_free_autoencoder_embedding_{coordinate:03d}"] = float(
                    ssl_matrix[local, coordinate]
                )
            for coordinate in range(min(10, ssl_clusters.pca_coordinates.shape[1])):
                row[f"label_free_autoencoder_pc_{coordinate + 1:02d}"] = float(
                    ssl_clusters.pca_coordinates[local, coordinate]
                )
        else:
            row.update(
                {
                    "label_free_autoencoder_cluster": None,
                    "label_free_autoencoder_cluster_assignment_stability": None,
                    "label_free_autoencoder_outlier_score": None,
                    "label_free_autoencoder_outlier_percentile": None,
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    physical_path = output / "physical_event_characteristics.csv"
    crash_path = output / "density_crash_proxies.csv"
    candidate_path = output / "cnn_candidate_discovery.csv"
    report_path_out = output / "discovery_report.json"
    _write_csv(physical_path, physical_rows)
    _write_csv(crash_path, crash_rows)
    _write_csv(candidate_path, candidate_rows)
    workflow_sources = {
        name: _file_sha256(Path(__file__).resolve().parent / name)
        for name in ("discovery_v3.py", "event_characterization.py")
    }

    report_payload: dict[str, Any] = {
        "schema": DISCOVERY_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "shots_analyzed": len(records),
        "shot_ids": [record["shot_id"] for record in records],
        "run_config": {
            "seed": int(seed),
            "batch_size": int(batch_size),
            "physical_bootstrap_samples": int(physical_bootstrap_samples),
            "cluster_bootstrap_replicates": int(cluster_bootstrap_replicates),
            "selected_shots": (
                None if selected_shots is None else sorted(set(selected_shots))
            ),
            "detector_config": asdict(detector_config),
            "density_crash_proxy_config": asdict(CrashProxyConfig()),
        },
        "counts": {
            "paper_contour_events": len(physical_rows),
            "cnn_continuous_candidates": len(candidate_rows),
            "density_crash_proxies": len(crash_rows),
        },
        "consensus_triage": {
            "candidate_status_counts": {
                status: sum(
                    row["cnn_paper_consensus_status"] == status
                    for row in candidate_rows
                )
                for status in sorted(
                    {row["cnn_paper_consensus_status"] for row in candidate_rows}
                )
            },
            "paper_event_status_counts": {
                status: sum(
                    row["cnn_paper_consensus_status"] == status
                    for row in physical_rows
                )
                for status in sorted(
                    {row["cnn_paper_consensus_status"] for row in physical_rows}
                )
            },
            "strong_overlap_definition": "temporal intersection-over-union >= 0.50",
            "priority_score_definition": (
                "CNN mean probability x temporal IoU x paper fit quality"
            ),
            "caveat": (
                "Consensus ranks candidates supported by two related methods. The CNN was "
                "trained on the paper detector, so this is correlated evidence, not "
                "independent validation and not an estimate of scientific precision."
            ),
        },
        "descriptive_observations": {
            "paper_contour_event_medians": {
                field: _finite_median(physical_rows, field)
                for field in (
                    "duration_ms",
                    "estimated_rotation_cycles",
                    "frequency_mean_hz",
                    "frequency_drift_hz_per_ms",
                    "inboard_amplitude_m",
                    "outboard_amplitude_m",
                    "contour_width_median_m",
                    "fit_r_squared_mean",
                )
            },
            "correlation_aware_frequency_drift": {
                "events_with_estimable_block_bootstrap_interval": sum(
                    math.isfinite(
                        float(row["frequency_bootstrap_drift_ci_low_hz_per_ms"])
                    )
                    and math.isfinite(
                        float(row["frequency_bootstrap_drift_ci_high_hz_per_ms"])
                    )
                    for row in physical_rows
                ),
                "events_whose_95_percent_interval_excludes_zero": sum(
                    (
                        math.isfinite(
                            float(row["frequency_bootstrap_drift_ci_low_hz_per_ms"])
                        )
                        and math.isfinite(
                            float(row["frequency_bootstrap_drift_ci_high_hz_per_ms"])
                        )
                    )
                    and (
                        float(row["frequency_bootstrap_drift_ci_low_hz_per_ms"]) > 0.0
                        or float(row["frequency_bootstrap_drift_ci_high_hz_per_ms"]) < 0.0
                    )
                    for row in physical_rows
                ),
                "method_note": (
                    "Residual blocks span at least one overlapping 1 ms fit window; "
                    "events with fewer than two such blocks are left unestimated."
                ),
            },
            "density_crash_proxy_overlap": {
                "all_shot_proxies": len(crash_rows),
                "paper_events_containing_proxy": sum(
                    int(row["density_crash_proxy_count"]) > 0 for row in physical_rows
                ),
                "paper_events_with_signature_on_both_sides": sum(
                    row["event_contour_present_both_sides_fraction"] == 1.0
                    for row in physical_rows
                ),
                "cnn_candidates_containing_proxy": sum(
                    int(row["density_crash_proxy_count"]) > 0 for row in candidate_rows
                ),
                "cnn_candidates_spanning_proxy": sum(
                    bool(row["cnn_candidate_spans_density_crash_proxy"])
                    for row in candidate_rows
                ),
                "interpretation": (
                    "CNN candidate counts report timestamp containment only: the proxy "
                    "lies inside a contiguous above-threshold interval. This is true by "
                    "the selection rule and is neither survival nor resistance. The "
                    "paper-event field is likewise limited to qualifying fits from that "
                    "same detector event on both sides. The density-crash proxy is not a "
                    "confirmed sawtooth, so neither field is a resilience label."
                ),
            },
        },
        "files": {
            "physical_event_characteristics_csv": str(physical_path),
            "physical_event_characteristics_sha256": _file_sha256(physical_path),
            "density_crash_proxies_csv": str(crash_path),
            "density_crash_proxies_sha256": _file_sha256(crash_path),
            "cnn_candidate_discovery_csv": str(candidate_path),
            "cnn_candidate_discovery_sha256": _file_sha256(candidate_path),
        },
        "provenance": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _file_sha256(checkpoint),
            "training_report": str(training_report),
            "training_report_sha256": _file_sha256(training_report),
            "artifact_binding": loaded.artifact_binding,
            "weak_teacher_cache": str(cache_path),
            "weak_teacher_cache_sha256": actual_hash,
            "frozen_probability_threshold": loaded.config.threshold,
            "frozen_score_calibration": loaded.config.score_calibration,
            "minimum_candidate_duration_s": event_minimum_s,
            "current_hdf5_numerical_hashes_verified_against_cache": True,
            "workflow_source_sha256": workflow_sources,
        },
        "representations": {
            "cnn_penultimate_embedding": {
                "dimensions": int(cnn_matrix.shape[1]),
                "clustering": cnn_clusters.summary,
                "cluster_profiles": _cluster_profiles(candidate_rows, cnn_clusters.labels),
                "caveat": (
                    "The CNN was supervised by the contour weak teacher. Its embeddings "
                    "are teacher-biased and may encode teacher artifacts rather than new physics."
                ),
                "event_labels_used_for_clustering": False,
                "train_calibration_test_roles_used_for_clustering": False,
            },
            "unlabeled_input_window_pca": {
                "input_dimensions": int(raw_matrix.shape[1]),
                "clustering": raw_clusters.summary,
                "cluster_profiles": _cluster_profiles(candidate_rows, raw_clusters.labels),
                "caveat": (
                    "PCA and clustering use no event labels, but the analyzed intervals were "
                    "selected by the teacher-trained CNN and therefore are not fully selection-independent."
                ),
                "autoencoder_ready_api": (
                    "Candidate-averaged arrays are formed before PCA in run_discovery; "
                    "the same finite matrix can be passed to a future self-supervised encoder."
                ),
                "event_labels_used_for_clustering": False,
                "train_calibration_test_roles_used_for_clustering": False,
            },
            "label_free_masked_autoencoder": (
                {
                    "available": True,
                    "verified_provenance": ssl_verified_provenance,
                    "archive_window_embeddings": int(len(ssl_archive["embeddings"])),
                    "archive_embedding_dimensions": int(
                        ssl_archive["embeddings"].shape[1]
                    ),
                    "candidates_with_time_aligned_embeddings": int(
                        len(ssl_valid_indices)
                    ),
                    "candidates_without_time_aligned_embeddings": int(
                        len(candidate_rows) - len(ssl_valid_indices)
                    ),
                    "clustering": ssl_clusters.summary,
                    "cluster_profiles": _cluster_profiles(
                        [candidate_rows[index] for index in ssl_valid_indices],
                        ssl_clusters.labels,
                    ),
                    "event_labels_used_for_representation_training": False,
                    "event_labels_used_for_clustering": False,
                    "train_calibration_test_roles_used_for_clustering": False,
                    "caveat": (
                        "The masked-reconstruction objective and clustering use no event "
                        "labels. Time aggregation is label-free, but intervals are still "
                        "selected by the teacher-trained CNN, so discovery remains "
                        "selection-biased and exploratory."
                    ),
                }
                if ssl_clusters is not None
                and ssl_matrix is not None
                and ssl_archive is not None
                and ssl_path is not None
                and ssl_verified_provenance is not None
                else {
                    "available": False,
                    "caveat": "No self-supervised embedding archive was supplied.",
                }
            ),
        },
        "density_crash_proxy_definition": {
            "name": "fir_global_density_crash_proxy",
            "config": asdict(CrashProxyConfig()),
            "caveat": DENSITY_CRASH_PROXY_CAVEAT,
            "selection_note": (
                "The 50%-of-shot-density floor and 4 ms eroded in-plasma guard are "
                "heuristic, intentionally censor onset/termination, and can also censor "
                "real internal crashes. External crash timing must replace this proxy."
            ),
            "cnn_candidate_relation": (
                "Only whether a proxy timestamp falls inside a contiguous CNN candidate "
                "is reported. No CNN survival or resilience statistic is computed."
            ),
        },
        "interpretation": (
            "Rankings identify stable recurrent patterns and unusual candidates for expert "
            "review and cross-diagnostic analysis; they are not discovered snake classes."
        ),
        "limitations": [
            "There is no independently adjudicated shot-level or interval-level ground truth.",
            "Paper-contour events are weak-teacher outputs, not human labels.",
            "The supervised CNN embedding inherits the weak teacher's selection bias.",
            "The unlabeled PCA path avoids label fitting but still analyzes CNN-selected intervals.",
            "FIR abrupt density drops are not confirmed sawteeth without independent diagnostics.",
            "The CNN proxy relation is interval containment only; no survival or "
            "resilience conclusion is computed from it.",
            "Paper-event proxy fields only record same-event contour fits on both sides; "
            "they do not establish physical identity or sawtooth survival.",
            "Cluster count, membership, and outlier rank require replication on more campaigns.",
        ],
    }
    _write_json(report_path_out, report_payload)
    print(f"Saved {physical_path}")
    print(f"Saved {crash_path}")
    print(f"Saved {candidate_path}")
    print(f"Saved {report_path_out}")
    return report_payload


def _default_paths() -> tuple[Path, Path, Path, Path, Path, Path, Path]:
    root = Path(__file__).resolve().parent
    return (
        root.parent / "fir_snakes",
        root / "results" / "v3" / "weak_teacher_events.json",
        root / "checkpoints" / "v3_best_model.pt",
        root / "results" / "v3" / "training_report.json",
        root / "results" / "v3" / "discovery",
        root / "results" / "v3" / "self_supervised_embeddings.npz",
        root / "results" / "v3" / "self_supervised_report.json",
    )


def _parser() -> argparse.ArgumentParser:
    data, cache, checkpoint, report, output, ssl_embeddings, ssl_report = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=data)
    parser.add_argument("--weak-teacher-cache", type=Path, default=cache)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    parser.add_argument("--report", type=Path, default=report)
    parser.add_argument("--output-dir", type=Path, default=output)
    parser.add_argument(
        "--self-supervised-embeddings",
        type=Path,
        default=ssl_embeddings,
        help="label-free masked-autoencoder embedding archive",
    )
    parser.add_argument(
        "--self-supervised-report",
        type=Path,
        default=ssl_report,
        help="provenance report for the label-free embedding archive",
    )
    parser.add_argument(
        "--skip-self-supervised",
        action="store_true",
        help="omit the optional label-free masked-autoencoder comparison",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--physical-bootstrap-samples", type=int, default=300)
    parser.add_argument("--cluster-bootstrap-replicates", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--shot",
        action="append",
        dest="selected_shots",
        help="analyze one shot ID; repeat the option for multiple shots",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    run_discovery(
        data_dir=args.data_dir,
        weak_teacher_cache=args.weak_teacher_cache,
        checkpoint_path=args.checkpoint,
        report_path=args.report,
        output_dir=args.output_dir,
        self_supervised_embeddings=(
            None if args.skip_self_supervised else args.self_supervised_embeddings
        ),
        self_supervised_report=(
            None if args.skip_self_supervised else args.self_supervised_report
        ),
        device=args.device,
        batch_size=args.batch_size,
        physical_bootstrap_samples=args.physical_bootstrap_samples,
        cluster_bootstrap_replicates=args.cluster_bootstrap_replicates,
        seed=args.seed,
        selected_shots=args.selected_shots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__: Sequence[str] = (
    "DISCOVERY_SCHEMA",
    "CandidateInterval",
    "ClusteringOutput",
    "continuous_candidate_intervals",
    "interval_iou",
    "exploratory_clustering",
    "aggregate_time_aligned_embeddings",
    "load_verified_self_supervised_archive",
    "run_discovery",
    "main",
)
