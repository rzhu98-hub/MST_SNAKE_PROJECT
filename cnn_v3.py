"""Detection-first CNN utilities for the paper-aligned snake pipeline.

This module intentionally does not reuse the legacy per-chord z-scoring or the
five-output regression head.  The current dataset is too small, and the existing
regression targets are not scientifically reliable.  The CNN defined here has one
job: estimate whether the *centre* of a short FIR window lies inside a snake event.

The input keeps the calibrated relative amplitudes between chords.  Two channels
are supplied to the network:

``density``
    Baseline-subtracted density divided by one robust scale for the whole shot.
``fluctuation``
    The same signal with its per-chord window mean removed.  This exposes the
    moving peak without discarding the equilibrium density profile.

Labels are expected to come from an expert event table or, provisionally, from
``paper_detector.py``.  A weak-teacher score is not a claim of scientific ground
truth; shot-grouped validation is still required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


@dataclass(frozen=True)
class PreprocessMetadata:
    """Shot-level quantities needed to reproduce preprocessing."""

    baseline: np.ndarray
    density_scale: float
    plasma_threshold: float


@dataclass(frozen=True)
class WindowMetadata:
    """Coordinates and provenance for a set of accepted CNN windows."""

    start_indices: np.ndarray
    centre_indices: np.ndarray
    centre_times: np.ndarray
    support_fraction: np.ndarray


def preprocess_fir_shot(
    time: np.ndarray,
    data_raw: np.ndarray,
    *,
    baseline_end_s: float = 0.0,
    scale_percentile: float = 95.0,
    plasma_fraction: float = 0.15,
    clip_range: tuple[float, float] = (-0.5, 3.0),
) -> tuple[np.ndarray, np.ndarray, PreprocessMetadata]:
    """Preserve chord calibration while putting different shots on one scale.

    Parameters
    ----------
    time:
        One-dimensional time array in seconds.
    data_raw:
        Calibrated line-integrated density, shape ``(time, chord)``.

    Returns
    -------
    density_relative:
        Shape ``(time, chord)``.  All chords share one shot-level scale.
    plasma_on:
        Boolean mask derived from the mean positive chord density.
    metadata:
        Baseline and scale values for checkpoint provenance.
    """

    time = np.asarray(time, dtype=np.float64)
    data = np.asarray(data_raw, dtype=np.float64)
    if time.ndim != 1 or data.ndim != 2 or len(time) != len(data):
        raise ValueError("Expected time=(T,) and data_raw=(T, C)")
    if len(time) < 2 or not np.all(np.isfinite(time)):
        raise ValueError("Time axis must contain at least two finite samples")
    if not np.all(np.isfinite(data)):
        raise ValueError("FIR data contain NaN or infinite values")

    baseline_mask = time < baseline_end_s
    if baseline_mask.sum() < 8:
        # Some exported shots may start at t=0.  Use the first 5% (at least 8
        # samples) rather than silently normalising each chord by its full shot.
        n_base = min(len(time), max(8, int(np.ceil(0.05 * len(time)))))
        baseline_mask = np.zeros(len(time), dtype=bool)
        baseline_mask[:n_base] = True

    baseline = np.median(data[baseline_mask], axis=0)
    corrected = data - baseline[None, :]
    mean_positive = np.clip(corrected, 0.0, None).mean(axis=1)
    scale = float(np.percentile(mean_positive, scale_percentile))
    if not np.isfinite(scale) or scale <= np.finfo(np.float64).eps:
        raise ValueError("Cannot determine a positive density scale for this shot")

    density_relative = np.clip(corrected / scale, *clip_range).astype(np.float32)
    plasma_threshold = float(plasma_fraction)
    plasma_on = mean_positive >= plasma_fraction * scale
    metadata = PreprocessMetadata(
        baseline=baseline.astype(np.float32),
        density_scale=scale,
        plasma_threshold=plasma_threshold,
    )
    return density_relative, plasma_on, metadata


def _infer_sample_rate(time: np.ndarray) -> float:
    dt = np.diff(np.asarray(time, dtype=np.float64))
    if len(dt) == 0 or not np.all(np.isfinite(dt)) or np.any(dt <= 0):
        raise ValueError("Time axis must be strictly increasing")
    median_dt = float(np.median(dt))
    # Native HDF5 time is float32, so a 6 MHz clock has up to roughly 7%
    # quantisation jitter after conversion to seconds.  Permit that, but reject
    # missing/irregular sampling that would invalidate millisecond window sizes.
    relative_deviation = np.abs(dt - median_dt) / median_dt
    if float(np.max(relative_deviation)) > 0.10:
        raise ValueError("Time axis must be approximately uniformly sampled")
    return float(1.0 / median_dt)


def build_cnn_windows(
    density_relative: np.ndarray,
    time: np.ndarray,
    event_mask: np.ndarray,
    *,
    window_ms: float = 6.0,
    stride_ms: float = 0.25,
    label_support_ms: float = 1.0,
    positive_support: float = 0.5,
    boundary_exclusion_ms: float = 0.5,
    plasma_on: Optional[np.ndarray] = None,
    keep_off_plasma_every: int = 4,
) -> tuple[np.ndarray, np.ndarray, WindowMetadata]:
    """Create centre-time labels without turning event boundaries into noise.

    A window is positive only when its centre is inside an event and at least
    ``positive_support`` of the central label-support interval is positive.  It is
    negative only when that support interval contains no positive sample and the
    centre lies outside a small exclusion halo.  Boundary windows are discarded.

    Off-plasma negatives are retained at a lower deterministic rate so the model
    learns to remain quiet outside a discharge without letting trivial negatives
    overwhelm the harder plasma-on examples.
    """

    x = np.asarray(density_relative, dtype=np.float32)
    t = np.asarray(time, dtype=np.float64)
    mask = np.asarray(event_mask, dtype=bool)
    if x.ndim != 2 or t.shape != (len(x),) or mask.shape != (len(x),):
        raise ValueError("Expected density=(T,C), time=(T,), event_mask=(T,)")
    if keep_off_plasma_every < 1:
        raise ValueError("keep_off_plasma_every must be >= 1")

    sample_rate = _infer_sample_rate(t)
    window_n = max(8, int(round(window_ms * 1e-3 * sample_rate)))
    stride_n = max(1, int(round(stride_ms * 1e-3 * sample_rate)))
    support_n = max(1, int(round(label_support_ms * 1e-3 * sample_rate)))
    halo_n = max(0, int(round(boundary_exclusion_ms * 1e-3 * sample_rate)))
    if window_n > len(x):
        empty_x = np.empty((0, 2, window_n, x.shape[1]), dtype=np.float32)
        empty = np.empty(0, dtype=np.int64)
        meta = WindowMetadata(empty, empty, np.empty(0), np.empty(0))
        return empty_x, empty.astype(np.float32), meta

    starts = np.arange(0, len(x) - window_n + 1, stride_n, dtype=np.int64)
    centres = starts + window_n // 2

    # Integral image gives the positive fraction of each central support region.
    half_left = support_n // 2
    half_right = support_n - half_left
    support_lo = np.clip(centres - half_left, 0, len(mask))
    support_hi = np.clip(centres + half_right, 0, len(mask))
    prefix = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    positive_count = prefix[support_hi] - prefix[support_lo]
    support_len = np.maximum(1, support_hi - support_lo)
    support_fraction = positive_count / support_len

    if halo_n:
        kernel = np.ones(2 * halo_n + 1, dtype=np.int16)
        near_event = np.convolve(mask.astype(np.int16), kernel, mode="same") > 0
    else:
        near_event = mask.copy()

    is_positive = mask[centres] & (support_fraction >= positive_support)
    is_negative = (positive_count == 0) & ~near_event[centres]

    if plasma_on is not None:
        plasma = np.asarray(plasma_on, dtype=bool)
        if plasma.shape != mask.shape:
            raise ValueError("plasma_on must have shape (T,)")
        off_plasma = ~plasma[centres]
        # Stable deterministic thinning, independent of label ordering or RNG.
        keep_off = (np.arange(len(starts)) % keep_off_plasma_every) == 0
        is_negative &= ~off_plasma | keep_off

    keep = is_positive | is_negative
    starts = starts[keep]
    centres = centres[keep]
    support_fraction = support_fraction[keep]
    labels = is_positive[keep].astype(np.float32)

    density_windows = np.stack([x[s : s + window_n] for s in starts], axis=0)
    # Remove only the local temporal equilibrium for the fluctuation channel;
    # the first channel still preserves the equilibrium profile and amplitude.
    fluctuation = density_windows - density_windows.mean(axis=1, keepdims=True)
    features = np.stack([density_windows, fluctuation], axis=1).astype(np.float32)

    meta = WindowMetadata(
        start_indices=starts,
        centre_indices=centres,
        centre_times=t[centres],
        support_fraction=support_fraction.astype(np.float32),
    )
    return features, labels, meta


def build_inference_windows(
    density_relative: np.ndarray,
    time: np.ndarray,
    *,
    window_ms: float = 6.0,
    stride_ms: float = 0.25,
) -> tuple[np.ndarray, WindowMetadata]:
    """Create every ordered sliding window for continuous-shot inference.

    Training deliberately drops uncertain weak-label boundaries and thins easy
    off-plasma negatives.  Applying those filters at inference time would leave
    holes in the probability timeline, so this companion function retains every
    valid centre.  ``support_fraction`` is NaN because inference has no label.
    """

    x = np.asarray(density_relative, dtype=np.float32)
    t = np.asarray(time, dtype=np.float64)
    if x.ndim != 2 or t.shape != (len(x),):
        raise ValueError("Expected density=(T,C) and time=(T,)")
    sample_rate = _infer_sample_rate(t)
    window_n = max(8, int(round(window_ms * 1e-3 * sample_rate)))
    stride_n = max(1, int(round(stride_ms * 1e-3 * sample_rate)))
    if window_n > len(x):
        empty = np.empty(0, dtype=np.int64)
        features = np.empty((0, 2, window_n, x.shape[1]), dtype=np.float32)
        return features, WindowMetadata(
            empty, empty, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
        )

    starts = np.arange(0, len(x) - window_n + 1, stride_n, dtype=np.int64)
    centres = starts + window_n // 2
    density_windows = np.stack([x[start : start + window_n] for start in starts])
    fluctuation = density_windows - density_windows.mean(axis=1, keepdims=True)
    features = np.stack([density_windows, fluctuation], axis=1).astype(np.float32)
    metadata = WindowMetadata(
        start_indices=starts,
        centre_indices=centres,
        centre_times=t[centres],
        support_fraction=np.full(len(starts), np.nan, dtype=np.float32),
    )
    return features, metadata


class SnakeWindowDatasetV3(Dataset):
    """Torch dataset with label-preserving FIR augmentations only."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        augment: bool = False,
        noise_std: float = 0.01,
        chord_dropout_probability: float = 0.10,
    ) -> None:
        features = np.asarray(features, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.float32)
        if features.ndim != 4 or features.shape[1] != 2:
            raise ValueError("features must have shape (N, 2, time, chord)")
        if labels.shape != (len(features),):
            raise ValueError("labels must have shape (N,)")
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)
        self.augment = augment
        self.noise_std = float(noise_std)
        self.chord_dropout_probability = float(chord_dropout_probability)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[index].clone()
        y = self.labels[index]
        if self.augment:
            density = x[0]
            if self.noise_std > 0:
                density = density + self.noise_std * torch.randn_like(density)
            # The fluctuation channel is derived, not an independent sensor.
            # Recompute it after perturbing density so augmentation cannot create
            # physically impossible disagreement between the two inputs.
            x[0] = density
            x[1] = density - density.mean(dim=0, keepdim=True)
            # Masking one diagnostic chord simulates an intermittent bad channel.
            # We do not reflect chords or circularly shift time because geometry
            # and centre-time labels have physical meaning.
            if (
                self.chord_dropout_probability > 0
                and torch.rand(()).item() < self.chord_dropout_probability
            ):
                chord = int(torch.randint(x.shape[-1], ()).item())
                x[..., chord] = 0.0
        return x, y


class _ResidualConv2D(nn.Module):
    def __init__(self, channels: int, dilation_time: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=(5, 3),
                padding=(2 * dilation_time, 1),
                dilation=(dilation_time, 1),
                bias=False,
            ),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class _ScaleEncoder(nn.Module):
    def __init__(self, in_channels: int = 2, base: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base, kernel_size=(7, 3), padding=(3, 1), bias=False),
            nn.GroupNorm(4, base),
            nn.GELU(),
            _ResidualConv2D(base, dilation_time=1),
            nn.Conv2d(base, base * 2, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1), bias=False),
            nn.GroupNorm(4, base * 2),
            nn.GELU(),
            _ResidualConv2D(base * 2, dilation_time=2),
            nn.Conv2d(base * 2, base * 3, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(4, base * 3),
            nn.GELU(),
            _ResidualConv2D(base * 3, dilation_time=1),
        )
        self.output_dim = 2 * base * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        avg = z.mean(dim=(-2, -1))
        maximum = z.amax(dim=(-2, -1))
        return torch.cat([avg, maximum], dim=1)


class SnakeCNNV3(nn.Module):
    """Small multi-scale, detection-only CNN for 11-chord FIR windows.

    The full branch sees event context; the short branch sees the central third
    at higher effective temporal resolution.  No pseudo-physical radial Fourier
    projection is imposed on the chord index.
    """

    def __init__(self, in_channels: int = 2, base: int = 12, dropout: float = 0.25) -> None:
        super().__init__()
        self.constructor_config = {
            "in_channels": int(in_channels),
            "base": int(base),
            "dropout": float(dropout),
        }
        self.full_encoder = _ScaleEncoder(in_channels, base)
        self.short_encoder = _ScaleEncoder(in_channels, base)
        combined = self.full_encoder.output_dim + self.short_encoder.output_dim
        self.head = nn.Sequential(
            nn.Linear(combined, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the deterministic multi-scale encoder representation.

        This is the 144-dimensional representation presented to the classifier
        head.  Keeping the encoder public makes post-training physical discovery
        auditable without adding hooks or changing checkpoint parameters.
        """

        if x.ndim != 4 or x.shape[1] != 2:
            raise ValueError("SnakeCNNV3 expects (batch, 2, time, chord)")
        n_time = x.shape[-2]
        short_n = max(8, n_time // 3)
        lo = (n_time - short_n) // 2
        short = x[:, :, lo : lo + short_n, :]
        return torch.cat(
            [self.full_encoder(x), self.short_encoder(short)], dim=1
        )

    def latent_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 64-dimensional penultimate classifier embedding.

        Callers should put the model in evaluation mode before comparing
        embeddings.  The method itself deliberately does not mutate model mode,
        which keeps ordinary training semantics intact.
        """

        encoded = self.encode(x)
        return self.head[1](self.head[0](encoded))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(x)
        return self.head(encoded).squeeze(-1)

    @torch.no_grad()
    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return deterministic penultimate embeddings for inference windows."""

        self.eval()
        return self.latent_embedding(x)

def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


__all__: Sequence[str] = (
    "PreprocessMetadata",
    "WindowMetadata",
    "preprocess_fir_shot",
    "build_cnn_windows",
    "build_inference_windows",
    "SnakeWindowDatasetV3",
    "SnakeCNNV3",
    "count_trainable_parameters",
)
