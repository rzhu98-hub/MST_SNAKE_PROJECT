"""Label-free masked reconstruction for MST FIR phenotype discovery.

The supervised v3 detector answers a deliberately narrow question: whether a
window resembles the contour-detector events used as its weak labels.  This
module provides a complementary representation learner whose objective never
uses event labels.  It masks contiguous time blocks and complete FIR chords,
then reconstructs the missing calibrated signal from the remaining context.

The weak-teacher JSON is used only as a versioned shot manifest and to verify the
SHA-256 fingerprint of every HDF5 file.  Its ``events`` entries are not consulted
when selecting windows, splitting shots, masking inputs, computing loss, or
choosing a checkpoint.  Learned embeddings can therefore be used to propose
latent phenotypes for expert study.  A cluster in this space is a hypothesis,
not a density-snake label or a validated physical regime.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from artifact_binding_v3 import validate_artifact_output_paths
from cnn_v3 import build_inference_windows, preprocess_fir_shot
from paper_detector import load_fir_hdf5, resample_fir
from training_v3 import seed_everything
from v3_pipeline import load_weak_teacher_cache


SSL_CHECKPOINT_SCHEMA = "mst-snake-masked-autoencoder-v3/2"
SSL_REPORT_SCHEMA = "mst-snake-self-supervised-report-v3/2"
SSL_ARTIFACT_BINDING_SCHEMA = "mst-snake-ssl-artifact-binding-v3/1"
SSL_TEST_CORRUPTION_REPEATS = 5
SSL_SOURCE_FILES: tuple[str, ...] = (
    "artifact_binding_v3.py",
    "cnn_v3.py",
    "paper_detector.py",
    "self_supervised_v3.py",
    "training_v3.py",
    "v3_pipeline.py",
)
PHENOTYPE_CAVEAT = (
    "Embeddings, nearest neighbours, and clusters are exploratory hypotheses, "
    "not physical ground truth, density-snake labels, or evidence of a distinct "
    "plasma regime. They require blinded expert review and comparison with "
    "independent diagnostics."
)


@dataclass(frozen=True)
class MaskingConfig:
    """Structured corruptions used by the label-free reconstruction objective."""

    temporal_blocks: int = 2
    temporal_block_fraction: float = 0.08
    chords_per_window: int = 2
    noise_std: float = 0.01

    def validate(self) -> None:
        if self.temporal_blocks < 0 or self.chords_per_window < 0:
            raise ValueError("Mask counts must be non-negative")
        if not 0.0 <= self.temporal_block_fraction <= 1.0:
            raise ValueError("temporal_block_fraction must lie in [0, 1]")
        if self.noise_std < 0.0:
            raise ValueError("noise_std must be non-negative")
        if self.temporal_blocks == 0 and self.chords_per_window == 0:
            raise ValueError("At least one temporal block or chord must be masked")


@dataclass(frozen=True)
class SSLTrainingConfig:
    """Deterministic masked-autoencoder fitting settings."""

    seed: int = 42
    max_epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 8e-4
    weight_decay: float = 1e-4
    patience: int = 8
    min_delta: float = 1e-5
    calibration_fraction: float = 0.15
    test_fraction: float = 0.15
    split_mode: str = "grouped"
    num_workers: int = 0
    device: str = "auto"
    deterministic: bool = True

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.max_epochs < 1 or self.batch_size < 1:
            raise ValueError("max_epochs and batch_size must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("Invalid optimiser settings")
        if self.patience < 1 or self.min_delta < 0.0:
            raise ValueError("Invalid early-stopping settings")
        if not 0.0 < self.calibration_fraction < 1.0:
            raise ValueError("calibration_fraction must lie in (0, 1)")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must lie in (0, 1)")
        if self.calibration_fraction + self.test_fraction >= 1.0:
            raise ValueError(
                "calibration_fraction + test_fraction must be less than 1"
            )
        if self.split_mode not in {"grouped", "all"}:
            raise ValueError("split_mode must be 'grouped' or 'all'")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")


@dataclass(frozen=True)
class ReconstructionSplit:
    """Shot-level fitting, checkpoint-selection, and final-test groups."""

    train: tuple[str, ...]
    calibration: tuple[str, ...]
    mode: str = "grouped"
    test: tuple[str, ...] = ()

    def validate(self) -> None:
        if self.mode not in {"grouped", "all"}:
            raise ValueError("Unknown reconstruction split mode")
        if not self.train or len(self.train) != len(set(self.train)):
            raise ValueError("Training shots must be non-empty and unique")
        if len(self.calibration) != len(set(self.calibration)):
            raise ValueError("Calibration shots must be unique")
        if len(self.test) != len(set(self.test)):
            raise ValueError("Test shots must be unique")
        if self.mode == "grouped":
            if not self.calibration:
                raise ValueError("Grouped mode requires calibration shots")
            if not self.test:
                raise ValueError("Grouped mode requires test shots")
            groups = (set(self.train), set(self.calibration), set(self.test))
            if any(
                groups[left] & groups[right]
                for left in range(3)
                for right in range(left + 1, 3)
            ):
                raise ValueError("Training, calibration, and test shots overlap")
        elif self.calibration or self.test:
            raise ValueError(
                "All-shots mode does not have calibration or test groups"
            )

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "mode": self.mode,
            "train": list(self.train),
            "calibration": list(self.calibration),
            "test": list(self.test),
        }


@dataclass(frozen=True)
class SSLWindowBundle:
    """Continuous, label-free FIR windows and their physical coordinates."""

    features: np.ndarray
    shot_ids: np.ndarray
    centre_times_s: np.ndarray

    def __post_init__(self) -> None:
        if self.features.ndim != 4 or self.features.shape[1] != 2:
            raise ValueError("features must have shape (N, 2, time, chord)")
        if self.shot_ids.shape != (len(self.features),):
            raise ValueError("shot_ids must have shape (N,)")
        if self.centre_times_s.shape != (len(self.features),):
            raise ValueError("centre_times_s must have shape (N,)")


@dataclass
class SSLTrainingResult:
    model: "MaskedFIRAutoencoder"
    split: ReconstructionSplit
    best_epoch: int
    history: list[dict[str, float]]
    channel_scales: np.ndarray
    reconstruction_metrics: dict[str, Any]
    checkpoint_path: Path | None
    checkpoint_metadata: dict[str, Any]


def _sha256_arrays(time_s: np.ndarray, data: np.ndarray) -> str:
    """Match the numerical-content fingerprint used by :mod:`v3_pipeline`."""

    digest = hashlib.sha256()
    for array in (np.asarray(time_s), np.asarray(data)):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_ssl_source_provenance(
    provenance: Mapping[str, Any],
    *,
    source_root: str | Path | None = None,
) -> dict[str, str]:
    """Verify every source hash required to reproduce an SSL checkpoint.

    Paths recorded during training may become stale when an otherwise intact
    project is moved.  Verification therefore resolves the manifest's relative
    file names against the current module directory by default, or an explicit
    ``source_root`` in tests and controlled deployments.  Unsafe absolute or
    parent-traversing manifest entries are rejected.
    """

    if not isinstance(provenance, Mapping):
        raise ValueError("Self-supervised checkpoint lacks provenance metadata")
    expected_raw = provenance.get("source_files_sha256")
    if not isinstance(expected_raw, Mapping):
        raise ValueError("Self-supervised provenance lacks source_files_sha256")
    missing = sorted(set(SSL_SOURCE_FILES) - {str(key) for key in expected_raw})
    if missing:
        raise ValueError(f"Self-supervised source manifest lacks {missing}")

    root = (
        Path(__file__).resolve().parent
        if source_root is None
        else Path(source_root).resolve()
    )
    verified: dict[str, str] = {}
    for raw_name, raw_expected in sorted(
        expected_raw.items(), key=lambda item: str(item[0])
    ):
        name = str(raw_name)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe self-supervised source path: {name!r}")
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise ValueError(
                f"Self-supervised source path leaves source_root: {name!r}"
            ) from error
        if not candidate.is_file():
            raise ValueError(f"Self-supervised source file is missing: {name}")
        expected = str(raw_expected).lower()
        if len(expected) != 64 or any(
            character not in "0123456789abcdef" for character in expected
        ):
            raise ValueError(f"Invalid SHA-256 in source manifest: {name}")
        actual = _file_sha256(candidate)
        if actual != expected:
            raise ValueError(f"Self-supervised source hash mismatch: {name}")
        verified[name] = actual

    declared_source = provenance.get("source_file")
    if declared_source is None or Path(str(declared_source)).name != Path(__file__).name:
        raise ValueError("Self-supervised provenance has an invalid source_file")
    source_sha256 = str(provenance.get("source_sha256", "")).lower()
    if source_sha256 != verified["self_supervised_v3.py"]:
        raise ValueError(
            "Self-supervised source_sha256 disagrees with source_files_sha256"
        )
    return verified


def build_label_free_windows(
    payload: Mapping[str, Any],
    data_dir: str | Path,
    *,
    sample_rate_hz: float = 20_000.0,
    window_ms: float = 6.0,
    stride_ms: float = 0.5,
    plasma_only: bool = True,
    verify_hashes: bool = True,
    verbose: bool = True,
) -> tuple[SSLWindowBundle, dict[str, dict[str, Any]]]:
    """Rebuild continuous windows without reading event intervals or labels.

    ``payload`` supplies only ``file_name``, ``shot_id``, and
    ``content_sha256``.  In particular, the value of every ``events`` field has
    no effect on the returned arrays.
    """

    records = payload.get("shots")
    if not isinstance(records, list) or not records:
        raise ValueError("The hashed shot manifest is empty")
    if sample_rate_hz <= 0.0 or window_ms <= 0.0 or stride_ms <= 0.0:
        raise ValueError("Sampling rate, window, and stride must be positive")

    directory = Path(data_dir).resolve()
    feature_parts: list[np.ndarray] = []
    shot_parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    preprocessing: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        # Deliberately name the only consumed manifest fields.  Do not use
        # record["events"] here or downstream.
        shot_id = str(record["shot_id"])
        path = directory / str(record["file_name"])
        time_raw, data_raw = load_fir_hdf5(path)
        if verify_hashes:
            actual = _sha256_arrays(time_raw, data_raw)
            if actual != str(record["content_sha256"]):
                raise ValueError(f"Data hash mismatch for {shot_id}")

        time_s, data, effective_rate = resample_fir(
            time_raw, data_raw, sample_rate_hz
        )
        density, plasma_on, prep = preprocess_fir_shot(time_s, data)
        features, metadata = build_inference_windows(
            density, time_s, window_ms=window_ms, stride_ms=stride_ms
        )
        if plasma_only:
            keep = plasma_on[metadata.centre_indices]
            features = features[keep]
            centre_times = metadata.centre_times[keep]
        else:
            centre_times = metadata.centre_times
        if not len(features):
            raise ValueError(f"No accepted label-free windows for {shot_id}")

        feature_parts.append(features)
        shot_parts.append(np.full(len(features), shot_id, dtype=object))
        time_parts.append(np.asarray(centre_times, dtype=np.float64))
        preprocessing[shot_id] = {
            "effective_sample_rate_hz": float(effective_rate),
            "baseline": prep.baseline.tolist(),
            "density_scale": float(prep.density_scale),
            "plasma_threshold_fraction": float(prep.plasma_threshold),
            "windows": int(len(features)),
        }
        if verbose:
            print(
                f"[{index:02d}/{len(records):02d}] {shot_id}: "
                f"{len(features)} label-free windows"
            )

    bundle = SSLWindowBundle(
        features=np.concatenate(feature_parts).astype(np.float32, copy=False),
        shot_ids=np.concatenate(shot_parts),
        centre_times_s=np.concatenate(time_parts),
    )
    return bundle, preprocessing


def grouped_reconstruction_split(
    shot_ids: Sequence[str],
    *,
    seed: int = 42,
    calibration_fraction: float = 0.15,
    test_fraction: float = 0.15,
    mode: str = "grouped",
) -> ReconstructionSplit:
    """Split whole shots without consulting any event label or class balance.

    Grouped mode reserves independent calibration and test shots.  Calibration
    is the only held-out group inspected during checkpoint selection; test is
    untouched until the best model state has been restored.  ``mode='all'`` is
    an explicitly in-sample exploratory fit and therefore has neither group.
    """

    unique = np.unique(np.asarray(shot_ids, dtype=str))
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must lie in (0, 1)")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must lie in (0, 1)")
    if calibration_fraction + test_fraction >= 1.0:
        raise ValueError(
            "calibration_fraction + test_fraction must be less than 1"
        )
    if mode == "all":
        split = ReconstructionSplit(
            tuple(sorted(unique.tolist())), (), mode="all", test=()
        )
        split.validate()
        return split
    if mode != "grouped":
        raise ValueError("mode must be 'grouped' or 'all'")
    if len(unique) < 3:
        raise ValueError("Grouped reconstruction requires at least three shots")
    shuffled = unique.copy()
    np.random.default_rng(int(seed)).shuffle(shuffled)
    n_test = min(
        len(shuffled) - 2,
        max(1, int(round(len(shuffled) * test_fraction))),
    )
    n_calibration = min(
        len(shuffled) - n_test - 1,
        max(1, int(round(len(shuffled) * calibration_fraction))),
    )
    test = tuple(sorted(shuffled[:n_test].tolist()))
    calibration = tuple(
        sorted(shuffled[n_test : n_test + n_calibration].tolist())
    )
    train = tuple(sorted(shuffled[n_test + n_calibration :].tolist()))
    split = ReconstructionSplit(train, calibration, mode="grouped", test=test)
    split.validate()
    return split


def mask_fir_batch(
    features: torch.Tensor,
    config: MaskingConfig,
    *,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply shared-channel temporal blocks and complete-chord masking.

    The returned mask has shape ``(batch, 1, time, chord)`` and is broadcast to
    both input channels.  This prevents one derived channel from trivially
    revealing values hidden in the other.  Instrument noise is sampled only for
    the measured density channel.  The fluctuation channel is then derived from
    that noisy density before the shared mask is applied, preserving the exact
    physical relationship used by :func:`cnn_v3.build_inference_windows`.
    """

    config.validate()
    if features.ndim != 4 or features.shape[1] != 2:
        raise ValueError("features must have shape (batch, 2, time, chord)")
    batch, _, n_time, n_chords = features.shape
    if config.chords_per_window > n_chords:
        raise ValueError("chords_per_window exceeds the available chords")

    mask_cpu = torch.zeros((batch, 1, n_time, n_chords), dtype=torch.bool)
    block_n = max(1, int(round(config.temporal_block_fraction * n_time)))
    block_n = min(block_n, n_time)
    for sample in range(batch):
        for _ in range(config.temporal_blocks):
            high = n_time - block_n + 1
            start = int(torch.randint(high, (), generator=generator).item())
            mask_cpu[sample, 0, start : start + block_n, :] = True
        if config.chords_per_window:
            chord_order = torch.randperm(n_chords, generator=generator)
            chosen = chord_order[: config.chords_per_window]
            mask_cpu[sample, 0, :, chosen] = True

    mask = mask_cpu.to(features.device)
    expanded = mask.expand(-1, features.shape[1], -1, -1)
    density = features[:, 0]
    if config.noise_std:
        noise_cpu = torch.randn(
            tuple(density.shape), dtype=features.dtype, generator=generator
        )
        noise = noise_cpu.to(features.device)
        density = density + config.noise_std * noise
    fluctuation = density - density.mean(dim=1, keepdim=True)
    physically_consistent = torch.stack((density, fluctuation), dim=1)
    corrupted = physically_consistent.masked_fill(expanded, 0.0)
    return corrupted, mask


def _normalisation_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _normalisation_groups(channels)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.block(x))


class MaskedFIRAutoencoder(nn.Module):
    """Compact convolutional masked autoencoder for two-channel FIR windows."""

    def __init__(
        self,
        *,
        in_channels: int = 2,
        base_channels: int = 12,
        bottleneck_channels: int = 48,
    ) -> None:
        super().__init__()
        if in_channels != 2 or base_channels < 2 or bottleneck_channels < 2:
            raise ValueError("Expected two inputs and positive encoder widths")
        self.constructor_config = {
            "in_channels": int(in_channels),
            "base_channels": int(base_channels),
            "bottleneck_channels": int(bottleneck_channels),
        }
        base = int(base_channels)
        bottleneck = int(bottleneck_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 1, base, (7, 3), padding=(3, 1), bias=False),
            nn.GroupNorm(_normalisation_groups(base), base),
            nn.GELU(),
            _ResidualBlock(base),
        )
        self.down_one = nn.Sequential(
            nn.Conv2d(base, 2 * base, (5, 3), stride=(2, 1), padding=(2, 1), bias=False),
            nn.GroupNorm(_normalisation_groups(2 * base), 2 * base),
            nn.GELU(),
            _ResidualBlock(2 * base),
        )
        self.down_two = nn.Sequential(
            nn.Conv2d(2 * base, bottleneck, 3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(_normalisation_groups(bottleneck), bottleneck),
            nn.GELU(),
            _ResidualBlock(bottleneck),
        )
        self.decode_two = nn.Sequential(
            nn.Conv2d(bottleneck + 2 * base, 2 * base, 3, padding=1, bias=False),
            nn.GroupNorm(_normalisation_groups(2 * base), 2 * base),
            nn.GELU(),
            _ResidualBlock(2 * base),
        )
        self.decode_one = nn.Sequential(
            nn.Conv2d(3 * base, base, 3, padding=1, bias=False),
            nn.GroupNorm(_normalisation_groups(base), base),
            nn.GELU(),
            _ResidualBlock(base),
            nn.Conv2d(base, in_channels, 1),
        )
        self.embedding_dim = 2 * bottleneck
        self.apply(self._initialise)

    @staticmethod
    def _initialise(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _validate_inputs(x: torch.Tensor, mask: torch.Tensor) -> None:
        if x.ndim != 4 or x.shape[1] != 2:
            raise ValueError("x must have shape (batch, 2, time, chord)")
        expected = (x.shape[0], 1, x.shape[2], x.shape[3])
        if tuple(mask.shape) != expected:
            raise ValueError(f"mask must have shape {expected}")

    def encode_grid(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self._validate_inputs(x, mask)
        stem = self.stem(torch.cat([x, mask.to(dtype=x.dtype)], dim=1))
        middle = self.down_one(stem)
        return self.down_two(middle)

    def extract_embedding(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return a reconstruction-trained global embedding without labels."""

        if mask is None:
            mask = torch.zeros(
                (x.shape[0], 1, x.shape[2], x.shape[3]),
                dtype=torch.bool,
                device=x.device,
            )
        grid = self.encode_grid(x, mask)
        mean = grid.mean(dim=(-2, -1))
        spread = grid.std(dim=(-2, -1), unbiased=False)
        return torch.cat([mean, spread], dim=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self._validate_inputs(x, mask)
        stem = self.stem(torch.cat([x, mask.to(dtype=x.dtype)], dim=1))
        middle = self.down_one(stem)
        latent = self.down_two(middle)
        up_middle = F.interpolate(
            latent, size=middle.shape[-2:], mode="bilinear", align_corners=False
        )
        decoded_middle = self.decode_two(torch.cat([up_middle, middle], dim=1))
        up_stem = F.interpolate(
            decoded_middle, size=stem.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.decode_one(torch.cat([up_stem, stem], dim=1))


def _masked_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    channel_scales: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    expanded = mask.expand_as(target)
    count = int(expanded.sum().item())
    if count == 0:
        raise ValueError("The structured mask contains no elements")
    scale = channel_scales.view(1, -1, 1, 1)
    squared = ((reconstruction - target) / scale).square()
    return squared.masked_select(expanded).mean(), count


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_loader(
    features: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(features[indices]))
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker if num_workers else None,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def _evaluate_reconstruction(
    model: MaskedFIRAutoencoder,
    loader: DataLoader,
    *,
    masking_config: MaskingConfig,
    channel_scales: torch.Tensor,
    device: torch.device,
    mask_seed: int,
) -> dict[str, float | int]:
    model.eval()
    generator = torch.Generator().manual_seed(int(mask_seed))
    squared_raw = np.zeros(2, dtype=np.float64)
    squared_zero = np.zeros(2, dtype=np.float64)
    counts = np.zeros(2, dtype=np.int64)
    mask_count = 0
    total_count = 0
    with torch.inference_mode():
        for (target_cpu,) in loader:
            corrupted_cpu, mask_cpu = mask_fir_batch(
                target_cpu, masking_config, generator=generator
            )
            target = target_cpu.to(device, non_blocking=True)
            corrupted = corrupted_cpu.to(device, non_blocking=True)
            mask = mask_cpu.to(device, non_blocking=True)
            reconstruction = model(corrupted, mask)
            expanded = mask.expand_as(target)
            error = (reconstruction - target).square()
            zero_error = target.square()
            for channel in range(2):
                selected = expanded[:, channel]
                squared_raw[channel] += float(error[:, channel][selected].sum().item())
                squared_zero[channel] += float(
                    zero_error[:, channel][selected].sum().item()
                )
                counts[channel] += int(selected.sum().item())
            mask_count += int(mask.sum().item())
            total_count += int(mask.numel())

    if np.any(counts == 0):
        raise ValueError("Evaluation mask did not cover both channels")
    mse = squared_raw / counts
    baseline_mse = squared_zero / counts
    scales = channel_scales.detach().cpu().numpy().astype(np.float64)
    normalised_mse = mse / np.square(scales)
    return {
        "normalised_masked_mse": float(normalised_mse.mean()),
        "normalised_masked_rmse": float(np.sqrt(normalised_mse.mean())),
        "density_masked_rmse": float(np.sqrt(mse[0])),
        "fluctuation_masked_rmse": float(np.sqrt(mse[1])),
        "density_zero_fill_rmse": float(np.sqrt(baseline_mse[0])),
        "fluctuation_zero_fill_rmse": float(np.sqrt(baseline_mse[1])),
        "density_improvement_over_zero": float(1.0 - mse[0] / max(baseline_mse[0], 1e-12)),
        "fluctuation_improvement_over_zero": float(1.0 - mse[1] / max(baseline_mse[1], 1e-12)),
        "mask_fraction": float(mask_count / max(total_count, 1)),
        "masked_values": int(counts.sum()),
    }


def _aggregate_reconstruction_evaluations(
    evaluations: Sequence[tuple[int, Mapping[str, float | int]]],
    *,
    evaluation_scope: str,
    evaluation_windows: int,
    evaluation_protocol: str,
) -> dict[str, Any]:
    """Summarise several frozen corruption draws without hiding variability."""

    if not evaluations:
        raise ValueError("At least one reconstruction evaluation is required")
    seeds = [int(seed) for seed, _ in evaluations]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Reconstruction evaluation seeds must be unique")
    metric_names = tuple(evaluations[0][1])
    if any(tuple(metrics) != metric_names for _, metrics in evaluations):
        raise ValueError("Reconstruction evaluations expose inconsistent metrics")

    aggregate: dict[str, dict[str, float]] = {}
    summary: dict[str, Any] = {}
    for name in metric_names:
        values = np.asarray(
            [float(metrics[name]) for _, metrics in evaluations], dtype=np.float64
        )
        mean = float(values.mean())
        standard_deviation = float(values.std(ddof=0))
        aggregate[name] = {"mean": mean, "std": standard_deviation}
        # Keep the historical top-level metric names usable by downstream
        # consumers while adding an adjacent uncertainty field.
        summary[name] = (
            int(round(mean)) if name == "masked_values" else mean
        )
        summary[f"{name}_std"] = standard_deviation

    summary.update(
        {
            "evaluation_scope": evaluation_scope,
            "evaluation_protocol": evaluation_protocol,
            "evaluation_windows": int(evaluation_windows),
            "corruption_repeats": int(len(evaluations)),
            "corruption_seeds": seeds,
            "per_corruption_seed": [
                {"mask_seed": int(seed), **dict(metrics)}
                for seed, metrics in evaluations
            ],
            "aggregate_mean_std": aggregate,
        }
    )
    return summary


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_npz(destination: Path, **arrays: np.ndarray) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def bind_ssl_embedding_archive(
    checkpoint_path: str | Path,
    embedding_path: str | Path,
    *,
    corpus: Mapping[str, Any],
    embeddings: Mapping[str, Any],
    scientific_status: str = PHENOTYPE_CAVEAT,
    source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Bind a finished embedding archive and report metadata to a checkpoint.

    The checkpoint is loaded with PyTorch's restricted unpickler, its source
    provenance is reverified, and it is atomically replaced only after the
    archive hash remains stable across inspection.  The returned mapping is
    the final checkpoint metadata, excluding model tensors, and is suitable as
    the canonical basis of the adjacent JSON report.
    """

    checkpoint = Path(checkpoint_path).resolve()
    archive_path = Path(embedding_path).resolve()
    if not checkpoint.is_file() or not archive_path.is_file():
        raise FileNotFoundError("SSL checkpoint/embedding archive pair is incomplete")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("schema") != SSL_CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported self-supervised checkpoint schema")
    verify_ssl_source_provenance(
        payload.get("provenance"), source_root=source_root
    )
    if scientific_status != PHENOTYPE_CAVEAT:
        raise ValueError("SSL scientific_status must retain the phenotype caveat")

    # JSON round-tripping both validates finite, serialisable report metadata
    # and normalises tuples/scalars before it is saved in the checkpoint.
    try:
        canonical_report_metadata = json.loads(
            json.dumps(
                {
                    "corpus": dict(corpus),
                    "embeddings": dict(embeddings),
                    "scientific_status": scientific_status,
                },
                allow_nan=False,
                sort_keys=True,
            )
        )
    except (TypeError, ValueError) as error:
        raise ValueError("SSL report metadata is not finite JSON data") from error

    hash_before = _file_sha256(archive_path)
    array_manifest: dict[str, dict[str, Any]] = {}
    with np.load(archive_path, allow_pickle=False) as archive:
        required = {"embeddings", "shot_ids", "centre_times_s"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Self-supervised archive lacks {sorted(missing)}")
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
        for name, values in sorted(arrays.items()):
            array_manifest[name] = {
                "shape": list(values.shape),
                "dtype": values.dtype.str,
            }
    hash_after = _file_sha256(archive_path)
    if hash_after != hash_before:
        raise RuntimeError("Self-supervised archive changed while it was inspected")

    embedding_values = arrays["embeddings"]
    rows = len(embedding_values)
    if (
        embedding_values.ndim != 2
        or arrays["shot_ids"].shape != (rows,)
        or arrays["centre_times_s"].shape != (rows,)
    ):
        raise ValueError("Self-supervised archive arrays do not align")
    if canonical_report_metadata["embeddings"].get("shape") != list(
        embedding_values.shape
    ):
        raise ValueError("Embedding metadata shape disagrees with the archive")
    if canonical_report_metadata["corpus"].get("windows") != rows:
        raise ValueError("Corpus window count disagrees with the embedding archive")
    if canonical_report_metadata["corpus"].get("shots") != int(
        len(np.unique(arrays["shot_ids"].astype(str)))
    ):
        raise ValueError("Corpus shot count disagrees with the embedding archive")

    binding = {
        "schema": SSL_ARTIFACT_BINDING_SCHEMA,
        "embedding_archive_sha256": hash_after,
        "embedding_archive_arrays": array_manifest,
        "report_metadata": canonical_report_metadata,
    }
    final_payload = dict(payload)
    final_payload["artifact_binding"] = binding
    _atomic_torch_save(final_payload, checkpoint)
    return {
        key: value for key, value in final_payload.items() if key != "model_state_dict"
    }


def train_masked_autoencoder(
    features: np.ndarray,
    shot_ids: Sequence[str],
    *,
    masking_config: MaskingConfig = MaskingConfig(),
    training_config: SSLTrainingConfig = SSLTrainingConfig(),
    split: ReconstructionSplit | None = None,
    model: MaskedFIRAutoencoder | None = None,
    checkpoint_path: str | Path | None = None,
    window_config: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    verbose: bool = True,
) -> SSLTrainingResult:
    """Fit a deterministic masked reconstructor with no label input."""

    masking_config.validate()
    training_config.validate()
    x = np.asarray(features, dtype=np.float32)
    shots = np.asarray(shot_ids, dtype=str)
    if x.ndim != 4 or x.shape[1] != 2 or shots.shape != (len(x),):
        raise ValueError("Expected features=(N,2,T,C) and shot_ids=(N,)")
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("Features must be non-empty and finite")
    seed_everything(training_config.seed, deterministic=training_config.deterministic)

    if split is None:
        split = grouped_reconstruction_split(
            shots,
            seed=training_config.seed,
            calibration_fraction=training_config.calibration_fraction,
            test_fraction=training_config.test_fraction,
            mode=training_config.split_mode,
        )
    split.validate()
    known = set(split.train) | set(split.calibration) | set(split.test)
    missing = sorted(set(shots.tolist()) - known)
    if missing:
        raise ValueError(f"Windows belong to shots absent from split: {missing}")
    train_indices = np.flatnonzero(np.isin(shots, split.train))
    if split.mode == "grouped":
        calibration_indices = np.flatnonzero(np.isin(shots, split.calibration))
        test_indices = np.flatnonzero(np.isin(shots, split.test))
        selection_scope = "shot-disjoint reconstruction calibration"
        evaluation_scope = "shot-disjoint reconstruction test"
        evaluation_protocol = "held-out grouped test after checkpoint selection"
    else:
        calibration_indices = train_indices
        test_indices = train_indices
        selection_scope = "training corpus (in-sample checkpoint selection)"
        evaluation_scope = "training corpus (in-sample; no held-out test)"
        evaluation_protocol = "explicitly in-sample all-shots evaluation"
    if (
        not len(train_indices)
        or not len(calibration_indices)
        or not len(test_indices)
    ):
        raise ValueError(
            "Training, reconstruction-calibration, and reconstruction-test "
            "corpora must be non-empty"
        )

    channel_scales_np = np.sqrt(
        np.mean(np.square(x[train_indices].astype(np.float64)), axis=(0, 2, 3))
    )
    channel_scales_np = np.maximum(channel_scales_np, 1e-3).astype(np.float32)
    device = _resolve_device(training_config.device)
    if model is None:
        model = MaskedFIRAutoencoder()
    model = model.to(device)
    channel_scales = torch.from_numpy(channel_scales_np).to(device)

    loader_kwargs = {
        "batch_size": training_config.batch_size,
        "num_workers": training_config.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = _make_loader(
        x,
        train_indices,
        shuffle=True,
        seed=training_config.seed + 11,
        **loader_kwargs,
    )
    calibration_loader = _make_loader(
        x,
        calibration_indices,
        shuffle=False,
        seed=training_config.seed + 17,
        **loader_kwargs,
    )
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    for epoch in range(1, training_config.max_epochs + 1):
        model.train()
        mask_generator = torch.Generator().manual_seed(
            training_config.seed + 10_007 * epoch
        )
        loss_sum = 0.0
        loss_weight = 0
        for (target_cpu,) in train_loader:
            corrupted_cpu, mask_cpu = mask_fir_batch(
                target_cpu, masking_config, generator=mask_generator
            )
            target = target_cpu.to(device, non_blocking=True)
            corrupted = corrupted_cpu.to(device, non_blocking=True)
            mask = mask_cpu.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            reconstruction = model(corrupted, mask)
            loss, count = _masked_loss(
                reconstruction, target, mask, channel_scales
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()
            loss_sum += float(loss.detach().item()) * count
            loss_weight += count

        train_loss = loss_sum / max(loss_weight, 1)
        calibration = _evaluate_reconstruction(
            model,
            calibration_loader,
            masking_config=masking_config,
            channel_scales=channel_scales,
            device=device,
            mask_seed=training_config.seed + 900_001,
        )
        evaluation_loss = float(calibration["normalised_masked_mse"])
        history.append(
            {
                "epoch": float(epoch),
                "train_normalised_masked_mse": float(train_loss),
                "calibration_normalised_masked_mse": evaluation_loss,
                "evaluation_normalised_masked_mse": evaluation_loss,
            }
        )
        improved = evaluation_loss < best_loss - training_config.min_delta
        if improved:
            best_loss = evaluation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if verbose:
            print(
                f"epoch {epoch:03d} train_mse={train_loss:.6f} "
                f"calibration_mse={evaluation_loss:.6f}"
            )
        if stale_epochs >= training_config.patience:
            break

    model.load_state_dict(best_state)
    selection_metrics = _evaluate_reconstruction(
        model,
        calibration_loader,
        masking_config=masking_config,
        channel_scales=channel_scales,
        device=device,
        mask_seed=training_config.seed + 900_001,
    )
    selection_metrics.update(
        {
            "evaluation_scope": selection_scope,
            "evaluation_windows": int(len(calibration_indices)),
            "fixed_corruption_seed": int(training_config.seed + 900_001),
        }
    )

    # Deliberately construct and iterate the test loader only after the best
    # checkpoint state has been selected and restored.  In all-shots mode this
    # is the training corpus again and is labelled as in-sample throughout.
    test_loader = _make_loader(
        x,
        test_indices,
        shuffle=False,
        seed=training_config.seed + 23,
        **loader_kwargs,
    )
    test_seeds = tuple(
        training_config.seed + 1_900_003 + 104_729 * repeat
        for repeat in range(SSL_TEST_CORRUPTION_REPEATS)
    )
    test_evaluations = [
        (
            mask_seed,
            _evaluate_reconstruction(
                model,
                test_loader,
                masking_config=masking_config,
                channel_scales=channel_scales,
                device=device,
                mask_seed=mask_seed,
            ),
        )
        for mask_seed in test_seeds
    ]
    final_metrics = _aggregate_reconstruction_evaluations(
        test_evaluations,
        evaluation_scope=evaluation_scope,
        evaluation_windows=len(test_indices),
        evaluation_protocol=evaluation_protocol,
    )
    final_metrics["selection_calibration"] = selection_metrics

    metadata: dict[str, Any] = {
        "schema": SSL_CHECKPOINT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "objective": (
            "Reconstruct jointly masked temporal blocks and full diagnostic "
            "chords; event labels are not inputs to the objective."
        ),
        "label_usage": {
            "event_labels_used": False,
            "weak_teacher_events_used": False,
            "expert_annotations_used": False,
            "hashed_cache_role": "shot manifest and numerical-file integrity only",
        },
        "model_class": type(model).__name__,
        "model_config": dict(model.constructor_config),
        "embedding_dim": int(model.embedding_dim),
        "masking_config": asdict(masking_config),
        "training_config": asdict(training_config),
        "window_config": dict(window_config or {}),
        "split": split.as_dict(),
        "channel_scales": channel_scales_np.tolist(),
        "best_epoch": int(best_epoch),
        "history": history,
        "reconstruction_metrics": final_metrics,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            # ``torch.__version__`` is a ``TorchVersion`` object in recent
            # releases.  Persist a primitive string so the checkpoint remains
            # loadable by PyTorch's restricted ``weights_only`` unpickler.
            "torch": str(torch.__version__),
            "device": str(device),
        },
        "provenance": dict(provenance or {}),
        "interpretation": PHENOTYPE_CAVEAT,
    }
    resolved_checkpoint: Path | None = None
    if checkpoint_path is not None:
        resolved_checkpoint = Path(checkpoint_path).resolve()
        checkpoint_payload = dict(metadata)
        checkpoint_payload["model_state_dict"] = best_state
        _atomic_torch_save(checkpoint_payload, resolved_checkpoint)
    return SSLTrainingResult(
        model=model,
        split=split,
        best_epoch=best_epoch,
        history=history,
        channel_scales=channel_scales_np,
        reconstruction_metrics=final_metrics,
        checkpoint_path=resolved_checkpoint,
        checkpoint_metadata=metadata,
    )


def load_frozen_autoencoder(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
    verify_source_hashes: bool = True,
    source_root: str | Path | None = None,
) -> tuple[MaskedFIRAutoencoder, dict[str, Any]]:
    """Load, source-verify, and freeze an encoder for embedding extraction.

    Set ``verify_source_hashes=False`` only for deliberately provenance-free
    fixtures.  Production loading is strict by default.
    """

    payload = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
    if payload.get("schema") != SSL_CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported self-supervised checkpoint schema")
    if verify_source_hashes:
        verify_ssl_source_provenance(
            payload.get("provenance"), source_root=source_root
        )
    model = MaskedFIRAutoencoder(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    model.to(torch.device(device)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    metadata = {key: value for key, value in payload.items() if key != "model_state_dict"}
    return model, metadata


@torch.inference_mode()
def extract_frozen_embeddings(
    model: MaskedFIRAutoencoder,
    features: np.ndarray,
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Extract deterministic embeddings from uncorrupted windows."""

    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 4 or x.shape[1] != 2:
        raise ValueError("features must have shape (N,2,time,chord)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if device is None:
        device_obj = next(model.parameters()).device
    else:
        device_obj = torch.device(device)
        model.to(device_obj)
    model.eval()
    embeddings: list[np.ndarray] = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(x[start : start + batch_size]).to(device_obj)
        embeddings.append(model.extract_embedding(batch).cpu().numpy())
    if not embeddings:
        return np.empty((0, model.embedding_dim), dtype=np.float32)
    return np.concatenate(embeddings).astype(np.float32, copy=False)


def principal_coordinates(
    embeddings: np.ndarray,
    *,
    n_components: int = 8,
) -> dict[str, np.ndarray]:
    """Fit a small deterministic PCA view using NumPy only."""

    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("At least two embedding rows are required")
    count = min(int(n_components), values.shape[1], len(values) - 1)
    if count < 1:
        raise ValueError("n_components must be positive")
    mean = values.mean(axis=0)
    centred = values - mean
    _, singular_values, right = np.linalg.svd(centred, full_matrices=False)
    total_variance = float(np.square(singular_values).sum())
    explained = np.square(singular_values[:count]) / max(total_variance, 1e-12)
    components = right[:count]
    coordinates = centred @ components.T
    return {
        "coordinates": coordinates.astype(np.float32),
        "components": components.astype(np.float32),
        "mean": mean.astype(np.float32),
        "explained_variance_ratio": explained.astype(np.float32),
    }


def _atomic_json_dump(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _default_paths() -> tuple[Path, Path, Path, Path, Path]:
    root = Path(__file__).resolve().parent
    return (
        root.parent / "fir_snakes",
        root / "results" / "v3" / "weak_teacher_events.json",
        root / "checkpoints" / "v3_ssl_autoencoder.pt",
        root / "results" / "v3" / "self_supervised_report.json",
        root / "results" / "v3" / "self_supervised_embeddings.npz",
    )


def _preflight_ssl_artifact_paths(
    *,
    data_dir: str | Path,
    cache_path: str | Path,
    checkpoint_path: str | Path,
    report_path: str | Path,
    embedding_path: str | Path,
) -> dict[str, Path]:
    """Reject aliases among SSL outputs and every hashed corpus/source input."""

    source_root = Path(__file__).resolve().parent
    data_root = Path(data_dir).expanduser().resolve()
    protected: dict[str, Path] = {
        "weak-teacher shot manifest": Path(cache_path),
        **{
            f"SSL source {name}": source_root / name
            for name in SSL_SOURCE_FILES
        },
        **{
            f"FIR input {path.name}": path
            for path in sorted(data_root.glob("*.hdf5"))
        },
    }
    return validate_artifact_output_paths(
        {
            "SSL checkpoint": checkpoint_path,
            "SSL report": report_path,
            "SSL embeddings": embedding_path,
        },
        protected_inputs=protected,
    )


def _parser() -> argparse.ArgumentParser:
    data, cache, checkpoint, report, embeddings = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=data)
    parser.add_argument("--cache", type=Path, default=cache)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    parser.add_argument("--report", type=Path, default=report)
    parser.add_argument("--embeddings", type=Path, default=embeddings)
    parser.add_argument("--sample-rate-hz", type=float, default=20_000.0)
    parser.add_argument("--window-ms", type=float, default=6.0)
    parser.add_argument("--stride-ms", type=float, default=0.5)
    parser.add_argument(
        "--plasma-only", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--verify-hashes", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--split-mode", choices=("grouped", "all"), default="grouped")
    parser.add_argument("--calibration-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--temporal-blocks", type=int, default=2)
    parser.add_argument("--temporal-block-fraction", type=float, default=0.08)
    parser.add_argument("--masked-chords", type=int, default=2)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--pca-components", type=int, default=8)
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.verify_hashes:
        raise ValueError(
            "Self-supervised artifact generation requires --verify-hashes"
        )
    _preflight_ssl_artifact_paths(
        data_dir=args.data_dir,
        cache_path=args.cache,
        checkpoint_path=args.checkpoint,
        report_path=args.report,
        embedding_path=args.embeddings,
    )
    cache_path = args.cache.resolve()
    payload = load_weak_teacher_cache(cache_path)
    print(
        "Rebuilding continuous FIR windows from the hash-verified manifest; "
        "event intervals are ignored."
    )
    bundle, preprocessing = build_label_free_windows(
        payload,
        args.data_dir,
        sample_rate_hz=args.sample_rate_hz,
        window_ms=args.window_ms,
        stride_ms=args.stride_ms,
        plasma_only=args.plasma_only,
        verify_hashes=args.verify_hashes,
    )
    masking = MaskingConfig(
        temporal_blocks=args.temporal_blocks,
        temporal_block_fraction=args.temporal_block_fraction,
        chords_per_window=args.masked_chords,
        noise_std=args.noise_std,
    )
    training = SSLTrainingConfig(
        seed=args.seed,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        calibration_fraction=args.calibration_fraction,
        test_fraction=args.test_fraction,
        split_mode=args.split_mode,
        num_workers=args.num_workers,
        device=args.device,
        deterministic=args.deterministic,
    )
    source_path = Path(__file__).resolve()
    window_config = {
        "sample_rate_hz": args.sample_rate_hz,
        "window_ms": args.window_ms,
        "stride_ms": args.stride_ms,
        "plasma_only": args.plasma_only,
        "preprocessing": "pre-plasma baselines plus one robust per-shot scale",
    }
    provenance = {
        "weak_teacher_cache": str(cache_path),
        "weak_teacher_cache_sha256": _file_sha256(cache_path),
        "data_hashes_verified": True,
        "source_file": str(source_path),
        "source_sha256": _file_sha256(source_path),
        "source_files_sha256": {
            name: _file_sha256(source_path.parent / name)
            for name in SSL_SOURCE_FILES
        },
        "data_directory": str(args.data_dir.resolve()),
        "per_shot_preprocessing": preprocessing,
    }
    result = train_masked_autoencoder(
        bundle.features,
        bundle.shot_ids,
        masking_config=masking,
        training_config=training,
        checkpoint_path=args.checkpoint,
        window_config=window_config,
        provenance=provenance,
    )

    frozen, _ = load_frozen_autoencoder(
        result.checkpoint_path, device=str(next(result.model.parameters()).device)
    )
    embedding_values = extract_frozen_embeddings(
        frozen, bundle.features, batch_size=args.batch_size
    )
    pca = principal_coordinates(embedding_values, n_components=args.pca_components)
    embedding_path = args.embeddings.resolve()
    _atomic_npz(
        embedding_path,
        embeddings=embedding_values,
        shot_ids=bundle.shot_ids.astype(str),
        centre_times_s=bundle.centre_times_s,
        pca_coordinates=pca["coordinates"],
        pca_components=pca["components"],
        pca_mean=pca["mean"],
        pca_explained_variance_ratio=pca["explained_variance_ratio"],
    )

    corpus_metadata = {
        "shots": int(len(np.unique(bundle.shot_ids))),
        "windows": int(len(bundle.features)),
        "feature_shape": list(bundle.features.shape[1:]),
        "plasma_only": bool(args.plasma_only),
    }
    embeddings_metadata = {
        "shape": list(embedding_values.shape),
        "pca_explained_variance_ratio": pca[
            "explained_variance_ratio"
        ].tolist(),
    }
    bound_checkpoint_metadata = bind_ssl_embedding_archive(
        result.checkpoint_path,
        embedding_path,
        corpus=corpus_metadata,
        embeddings=embeddings_metadata,
        scientific_status=PHENOTYPE_CAVEAT,
        source_root=source_path.parent,
    )
    report = dict(bound_checkpoint_metadata)
    report.update(
        {
            "schema": SSL_REPORT_SCHEMA,
            "checkpoint": str(result.checkpoint_path),
            "checkpoint_sha256": _file_sha256(result.checkpoint_path),
            "embedding_file": str(embedding_path),
            "embedding_file_sha256": _file_sha256(embedding_path),
            "corpus": corpus_metadata,
            "embeddings": embeddings_metadata,
            "scientific_status": PHENOTYPE_CAVEAT,
        }
    )
    report_path = args.report.resolve()
    _atomic_json_dump(report, report_path)
    print(json.dumps(result.reconstruction_metrics, indent=2))
    print(f"Checkpoint: {result.checkpoint_path}")
    print(f"Embeddings: {embedding_path}")
    print(f"Report: {report_path}")
    print(PHENOTYPE_CAVEAT)
    return 0


__all__: Sequence[str] = (
    "SSL_CHECKPOINT_SCHEMA",
    "SSL_REPORT_SCHEMA",
    "SSL_ARTIFACT_BINDING_SCHEMA",
    "SSL_TEST_CORRUPTION_REPEATS",
    "SSL_SOURCE_FILES",
    "PHENOTYPE_CAVEAT",
    "MaskingConfig",
    "SSLTrainingConfig",
    "ReconstructionSplit",
    "SSLWindowBundle",
    "SSLTrainingResult",
    "build_label_free_windows",
    "grouped_reconstruction_split",
    "mask_fir_batch",
    "MaskedFIRAutoencoder",
    "train_masked_autoencoder",
    "verify_ssl_source_provenance",
    "load_frozen_autoencoder",
    "extract_frozen_embeddings",
    "principal_coordinates",
    "bind_ssl_embedding_archive",
    "main",
)


if __name__ == "__main__":
    raise SystemExit(main())
