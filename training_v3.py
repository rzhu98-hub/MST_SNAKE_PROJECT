"""Reusable, leakage-resistant training utilities for :mod:`cnn_v3`.

The module deliberately does not load shots or manufacture labels.  Callers build
windows with ``cnn_v3.build_cnn_windows``, retain each window's shot name and
centre time, then use the grouped split and loader helpers below.  Calibration is
a first-class split: early stopping and threshold selection use calibration shots;
the test loader is evaluated exactly once after both choices are frozen.
"""

from __future__ import annotations

import copy
import os
import platform
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment, minimize
from torch import nn
from torch.utils.data import DataLoader

from artifact_binding_v3 import (
    MODEL_STATE_HASH_NAME,
    atomic_torch_save,
    build_report_artifact_binding,
    model_state_sha256,
)
from cnn_v3 import SnakeCNNV3, SnakeWindowDatasetV3


METRIC_DEFINITIONS: dict[str, str] = {
    "loss": (
        "Mean BCE-with-logits over windows, using the single pos_weight computed "
        "from the accepted-window training corpus."
    ),
    "accuracy": "(TP + TN) / all windows at the frozen probability threshold.",
    "precision": "TP / (TP + FP) at the frozen probability threshold.",
    "recall": "TP / (TP + FN) at the frozen probability threshold.",
    "specificity": "TN / (TN + FP) at the frozen probability threshold.",
    "f1": "Harmonic mean of global precision and recall; never averaged by batch.",
    "balanced_accuracy": "Mean of recall and specificity.",
    "auprc": (
        "Average precision: step integral of precision over recall after grouping "
        "tied probabilities."
    ),
    "auroc": (
        "Trapezoidal area under the ROC curve after grouping tied probabilities."
    ),
    "brier": (
        "Mean squared error between the supplied score and binary label. Final "
        "calibration/test reports use the continuous-calibration Platt mapping; "
        "epoch diagnostics use the raw weighted-BCE sigmoid. Neither is expert truth."
    ),
    "event_precision": "One-to-one interval matches / predicted event intervals.",
    "event_recall": "One-to-one interval matches / true event intervals.",
    "event_f1": "Harmonic mean of event precision and event recall.",
    "macro_event_f1": (
        "Mean per-shot event F1 over shots containing a predicted or true event; "
        "empty-empty shots are excluded."
    ),
    "mean_matched_iou": "Mean temporal IoU over one-to-one matched event intervals.",
    "duration_iou": "Intersection duration / union duration of predicted and true intervals.",
    "onset_mae_s": "Mean absolute onset-time error over matched intervals, in seconds.",
}


@dataclass(frozen=True)
class ShotSplit:
    """Disjoint shot names used for fitting, calibration, and final testing."""

    train: tuple[str, ...]
    calibration: tuple[str, ...]
    test: tuple[str, ...]

    def validate(self) -> None:
        groups = {
            "train": tuple(self.train),
            "calibration": tuple(self.calibration),
            "test": tuple(self.test),
        }
        for name, shots in groups.items():
            if not shots:
                raise ValueError(f"{name} split must contain at least one shot")
            if len(shots) != len(set(shots)):
                raise ValueError(f"{name} split contains duplicate shot names")
        if set(self.train) & set(self.calibration):
            raise ValueError("train and calibration shots overlap")
        if set(self.train) & set(self.test):
            raise ValueError("train and test shots overlap")
        if set(self.calibration) & set(self.test):
            raise ValueError("calibration and test shots overlap")

    def as_dict(self) -> dict[str, list[str]]:
        self.validate()
        return {
            "train": list(self.train),
            "calibration": list(self.calibration),
            "test": list(self.test),
        }


def seed_everything(seed: int, *, deterministic: bool = True) -> dict[str, Any]:
    """Seed Python, NumPy, torch, CUDA, and deterministic backend settings."""

    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    return {
        "seed": seed,
        "deterministic_algorithms": deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


def _seed_worker(_: int) -> None:
    """Seed NumPy/Python from the deterministic seed assigned by DataLoader."""

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def grouped_shot_split(
    window_shot_names: Sequence[str],
    *,
    seed: int,
    train_fraction: float = 0.70,
    calibration_fraction: float = 0.15,
) -> ShotSplit:
    """Split unique shots, never windows, into deterministic disjoint groups."""

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must lie strictly between zero and one")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must lie strictly between zero and one")
    if train_fraction + calibration_fraction >= 1.0:
        raise ValueError("train + calibration fractions must leave a test fraction")

    names = np.asarray(window_shot_names, dtype=str)
    unique = np.unique(names)
    if len(unique) < 3:
        raise ValueError("At least three unique shots are required")

    shuffled = unique.copy()
    np.random.default_rng(int(seed)).shuffle(shuffled)
    n_shots = len(shuffled)
    n_train = min(n_shots - 2, max(1, int(np.floor(n_shots * train_fraction))))
    n_calibration = min(
        n_shots - n_train - 1,
        max(1, int(np.floor(n_shots * calibration_fraction))),
    )
    split = ShotSplit(
        train=tuple(sorted(shuffled[:n_train].tolist())),
        calibration=tuple(
            sorted(shuffled[n_train : n_train + n_calibration].tolist())
        ),
        test=tuple(sorted(shuffled[n_train + n_calibration :].tolist())),
    )
    split.validate()
    return split


@dataclass
class LoaderBundle:
    """Natural-prevalence loaders and ordered coordinates for evaluation."""

    train: DataLoader
    calibration: DataLoader
    test: DataLoader
    pos_weight: float
    split: ShotSplit
    counts: dict[str, dict[str, int]]
    calibration_shot_names: np.ndarray = field(repr=False)
    test_shot_names: np.ndarray = field(repr=False)
    calibration_centre_times: Optional[np.ndarray] = field(default=None, repr=False)
    test_centre_times: Optional[np.ndarray] = field(default=None, repr=False)
    calibration_plasma_on: Optional[np.ndarray] = field(default=None, repr=False)
    test_plasma_on: Optional[np.ndarray] = field(default=None, repr=False)


def _split_mask(window_shots: np.ndarray, names: Sequence[str]) -> np.ndarray:
    return np.isin(window_shots, np.asarray(names, dtype=str))


def make_grouped_dataloaders(
    features: np.ndarray,
    labels: np.ndarray,
    window_shot_names: Sequence[str],
    split: ShotSplit,
    *,
    centre_times: Optional[np.ndarray] = None,
    plasma_on: Optional[np.ndarray] = None,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    augment_train: bool = True,
    train_dataset_kwargs: Optional[Mapping[str, Any]] = None,
) -> LoaderBundle:
    """Create loaders without resampling and one fixed training ``pos_weight``."""

    split.validate()
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    shots = np.asarray(window_shot_names, dtype=str)
    if x.ndim != 4 or x.shape[1] != 2:
        raise ValueError("features must have shape (N, 2, time, chord)")
    if y.shape != (len(x),) or shots.shape != (len(x),):
        raise ValueError("labels and window_shot_names must have shape (N,)")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("labels must be binary")

    all_split_shots = set(split.train) | set(split.calibration) | set(split.test)
    unknown = sorted(set(shots.tolist()) - all_split_shots)
    if unknown:
        raise ValueError(f"Windows reference shots absent from split: {unknown}")

    times = None if centre_times is None else np.asarray(centre_times, dtype=np.float64)
    if times is not None and times.shape != (len(x),):
        raise ValueError("centre_times must have shape (N,)")
    plasma = None if plasma_on is None else np.asarray(plasma_on, dtype=bool)
    if plasma is not None and plasma.shape != (len(x),):
        raise ValueError("plasma_on must have shape (N,)")

    masks = {
        "train": _split_mask(shots, split.train),
        "calibration": _split_mask(shots, split.calibration),
        "test": _split_mask(shots, split.test),
    }
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"{name} split has no windows")

    y_train = y[masks["train"]]
    n_positive = int(y_train.sum())
    n_negative = int(len(y_train) - n_positive)
    if n_positive == 0 or n_negative == 0:
        raise ValueError("Training split must contain both classes for pos_weight")
    pos_weight = float(n_negative / n_positive)
    if len(np.unique(y[masks["calibration"]])) < 2:
        raise ValueError("Calibration split must contain both classes for threshold selection")

    kwargs = dict(train_dataset_kwargs or {})
    train_dataset = SnakeWindowDatasetV3(
        x[masks["train"]], y_train, augment=augment_train, **kwargs
    )
    calibration_dataset = SnakeWindowDatasetV3(
        x[masks["calibration"]], y[masks["calibration"]], augment=False
    )
    test_dataset = SnakeWindowDatasetV3(
        x[masks["test"]], y[masks["test"]], augment=False
    )

    generator = torch.Generator().manual_seed(int(seed))
    common = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "drop_last": False,
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **common
    )
    calibration_loader = DataLoader(calibration_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    counts: dict[str, dict[str, int]] = {}
    for name, mask in masks.items():
        split_labels = y[mask]
        positives = int(split_labels.sum())
        counts[name] = {
            "windows": int(mask.sum()),
            "positive": positives,
            "negative": int(mask.sum()) - positives,
        }

    return LoaderBundle(
        train=train_loader,
        calibration=calibration_loader,
        test=test_loader,
        pos_weight=pos_weight,
        split=split,
        counts=counts,
        calibration_shot_names=shots[masks["calibration"]],
        test_shot_names=shots[masks["test"]],
        calibration_centre_times=None if times is None else times[masks["calibration"]],
        test_centre_times=None if times is None else times[masks["test"]],
        calibration_plasma_on=(
            None if plasma is None else plasma[masks["calibration"]]
        ),
        test_plasma_on=None if plasma is None else plasma[masks["test"]],
    )


def _sigmoid_numpy(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    output = np.empty_like(logits)
    positive = logits >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_logits = np.exp(logits[~positive])
    output[~positive] = exp_logits / (1.0 + exp_logits)
    return output


def calibrated_probabilities_from_logits(
    logits: np.ndarray,
    *,
    slope: float = 1.0,
    intercept: float = 0.0,
) -> np.ndarray:
    """Map raw cost-sensitive logits to monotone calibrated scores.

    The default is the ordinary sigmoid for backward-compatible utility use.
    Frozen V3 inference always supplies the Platt parameters learned only from
    the continuous calibration shots.
    """

    values = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("logits must be finite")
    if not np.isfinite(slope) or slope <= 0.0:
        raise ValueError("calibration slope must be finite and positive")
    if not np.isfinite(intercept):
        raise ValueError("calibration intercept must be finite")
    return _sigmoid_numpy(float(slope) * values + float(intercept))


def _ranking_curve(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order]
    if len(labels) == 0:
        return np.empty(0), np.empty(0)
    group_ends = np.concatenate(
        (np.flatnonzero(sorted_probabilities[:-1] != sorted_probabilities[1:]), [len(labels) - 1])
    )
    true_positive = np.cumsum(sorted_labels, dtype=np.float64)[group_ends]
    predicted_positive = group_ends.astype(np.float64) + 1.0
    false_positive = predicted_positive - true_positive
    return true_positive, false_positive


def _auprc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    positive = float(labels.sum())
    if positive == 0.0:
        return float("nan")
    true_positive, false_positive = _ranking_curve(labels, probabilities)
    recall = true_positive / positive
    precision = true_positive / (true_positive + false_positive)
    recall_previous = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_previous) * precision))


def _auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    positive = float(labels.sum())
    negative = float(len(labels) - labels.sum())
    if positive == 0.0 or negative == 0.0:
        return float("nan")
    true_positive, false_positive = _ranking_curve(labels, probabilities)
    tpr = np.concatenate(([0.0], true_positive / positive))
    fpr = np.concatenate(([0.0], false_positive / negative))
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5))


def metrics_from_probabilities(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
) -> dict[str, float]:
    """Compute one global confusion matrix and ranking metrics."""

    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if probabilities.shape != labels.shape or len(labels) == 0:
        raise ValueError("probabilities and labels must be non-empty aligned vectors")
    if not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    if not np.all(np.isin(labels, (0, 1))):
        raise ValueError("labels must be binary")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")

    predictions = probabilities >= float(threshold)
    positive = labels == 1
    negative = ~positive
    tp = int(np.sum(predictions & positive))
    fp = int(np.sum(predictions & negative))
    fn = int(np.sum(~predictions & positive))
    tn = int(np.sum(~predictions & negative))
    metrics = _confusion_metrics(tp, fp, fn, tn, threshold=float(threshold))
    metrics.update(
        {
            "auprc": _auprc(labels, probabilities),
            "auroc": _auroc(labels, probabilities),
            "brier": float(np.mean((probabilities - labels) ** 2)),
        }
    )
    return metrics


def _confusion_metrics(
    tp: int, fp: int, fn: int, tn: int, *, threshold: float
) -> dict[str, float]:
    """Threshold metrics from one already-aggregated confusion matrix."""

    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": float(n),
        "positive_fraction": float((tp + fn) / n),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "accuracy": float((tp + tn) / n),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (recall + specificity)),
        "threshold": float(threshold),
    }


def metrics_from_logits(
    logits: np.ndarray, labels: np.ndarray, *, threshold: float = 0.5
) -> dict[str, float]:
    return metrics_from_probabilities(
        _sigmoid_numpy(np.asarray(logits).reshape(-1)), labels, threshold=threshold
    )


@dataclass(frozen=True)
class EpochOutput:
    metrics: dict[str, float]
    logits: np.ndarray = field(repr=False)
    labels: np.ndarray = field(repr=False)


def _weighted_bce_from_logits(
    logits: np.ndarray, labels: np.ndarray, *, pos_weight: float
) -> float:
    """Reproduce the mean weighted BCE for an ordered evaluation subset."""

    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != targets.shape or not len(targets):
        raise ValueError("logits and labels must be a non-empty aligned subset")
    if not np.isfinite(pos_weight) or pos_weight <= 0.0:
        raise ValueError("pos_weight must be finite and positive")
    losses = np.where(
        targets == 1,
        float(pos_weight) * np.logaddexp(0.0, -values),
        np.logaddexp(0.0, values),
    )
    return float(np.mean(losses))


def _raw_epoch_metrics_for_mask(
    output: "EpochOutput", mask: np.ndarray, *, pos_weight: float
) -> dict[str, float]:
    """Calculate early-stopping diagnostics on one frozen window scope."""

    selected = np.asarray(mask, dtype=bool).reshape(-1)
    if selected.shape != output.labels.shape or not selected.any():
        raise ValueError("evaluation-scope mask must select aligned windows")
    metrics = metrics_from_logits(output.logits[selected], output.labels[selected])
    metrics["loss"] = _weighted_bce_from_logits(
        output.logits[selected], output.labels[selected], pos_weight=pos_weight
    )
    return metrics


def run_epoch_global(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device | str,
    pos_weight: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    threshold: float = 0.5,
    gradient_clip_norm: Optional[float] = None,
) -> EpochOutput:
    """Run one epoch and calculate metrics after concatenating every batch."""

    device = torch.device(device)
    training = optimizer is not None
    model.train(training)
    if not np.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("pos_weight must be a finite positive number")
    weight = torch.tensor(float(pos_weight), dtype=torch.float32, device=device)
    logits_all: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    loss_sum = 0.0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.float32, non_blocking=True).reshape(-1)
            logits = model(features).reshape(-1)
            if logits.shape != labels.shape:
                raise ValueError("Model must return one logit per label")
            losses = F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=weight, reduction="none"
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses.mean().backward()
                if gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
            loss_sum += float(losses.detach().sum().cpu())
            logits_all.append(logits.detach().cpu())
            labels_all.append(labels.detach().cpu())

    if not logits_all:
        raise ValueError("Cannot run an epoch on an empty loader")
    logits_numpy = torch.cat(logits_all).numpy()
    labels_numpy = torch.cat(labels_all).numpy().astype(np.int64)
    metrics = metrics_from_logits(logits_numpy, labels_numpy, threshold=threshold)
    metrics["loss"] = float(loss_sum / len(labels_numpy))
    return EpochOutput(metrics=metrics, logits=logits_numpy, labels=labels_numpy)


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    objective: str
    metrics: dict[str, float]
    n_calibration_windows: int
    window_scope: str


@dataclass(frozen=True)
class ScoreCalibration:
    """Monotone Platt mapping fitted against continuous weak-teacher labels."""

    method: str
    slope: float
    intercept: float
    n_calibration_windows: int
    positive_fraction: float
    optimizer_converged: bool
    objective_value: float
    fit_window_scope: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "slope": float(self.slope),
            "intercept": float(self.intercept),
            "n_calibration_windows": int(self.n_calibration_windows),
            "positive_fraction": float(self.positive_fraction),
            "optimizer_converged": bool(self.optimizer_converged),
            "objective_value": float(self.objective_value),
            "l2_regularization": 1.0e-5,
            "fit_split": "continuous_calibration",
            "fit_window_scope": self.fit_window_scope,
            "target": "weak_teacher_window_label",
            "scientific_caveat": (
                "Calibrated only to correlated weak-teacher labels, not to "
                "independently adjudicated density-snake truth."
            ),
        }


def fit_platt_score_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    fit_window_scope: str = "all_valid",
) -> ScoreCalibration:
    """Fit a positive-slope Platt map on natural-prevalence calibration data."""

    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != targets.shape or len(targets) == 0:
        raise ValueError("logits and labels must be non-empty aligned vectors")
    if not np.all(np.isfinite(values)) or not np.all(np.isin(targets, (0, 1))):
        raise ValueError("calibration logits must be finite and labels binary")
    if len(np.unique(targets)) < 2:
        raise ValueError("Score calibration requires both weak-teacher classes")
    if fit_window_scope not in {"all_valid", "plasma_on"}:
        raise ValueError("Unsupported score-calibration window scope")

    prevalence = float(targets.mean())
    initial_intercept = float(
        np.log((targets.sum() + 0.5) / (len(targets) - targets.sum() + 0.5))
        - np.median(values)
    )

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        slope, intercept = (float(parameters[0]), float(parameters[1]))
        transformed = slope * values + intercept
        # Unweighted likelihood restores natural calibration after weighted BCE.
        losses = np.logaddexp(0.0, transformed) - targets * transformed
        # A very small ridge term prevents unbounded fits on separable calibration
        # sets while leaving the deployment-scale likelihood dominant.
        regularizer = 1.0e-5 * (slope * slope + intercept * intercept)
        residual = _sigmoid_numpy(transformed) - targets
        gradient = np.asarray(
            [
                float(np.mean(residual * values)) + 2.0e-5 * slope,
                float(np.mean(residual)) + 2.0e-5 * intercept,
            ],
            dtype=np.float64,
        )
        return float(np.mean(losses) + regularizer), gradient

    fitted = minimize(
        objective,
        x0=np.asarray([0.0, initial_intercept], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=((1.0e-6, 1_000.0), (-30.0, 30.0)),
        options={"maxiter": 1_000, "ftol": 1.0e-12, "gtol": 1.0e-8},
    )
    if not fitted.success or not np.all(np.isfinite(fitted.x)):
        raise RuntimeError(f"Platt score calibration failed: {fitted.message}")
    slope = float(fitted.x[0])
    intercept = float(fitted.x[1])
    return ScoreCalibration(
        method="platt_sigmoid_v1",
        slope=slope,
        intercept=intercept,
        n_calibration_windows=len(targets),
        positive_fraction=prevalence,
        optimizer_converged=True,
        objective_value=float(fitted.fun),
        fit_window_scope=fit_window_scope,
    )


def select_threshold_on_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    objective: str = "f1",
    minimum_precision: Optional[float] = None,
    score_calibration: Optional[ScoreCalibration] = None,
    window_scope: str = "all_valid",
) -> ThresholdSelection:
    """Choose a threshold using calibration logits only.

    Ties are resolved by higher precision, then recall, then the higher threshold.
    The function name and checkpoint metadata intentionally make the provenance of
    this model-selection decision explicit.
    """

    probabilities = calibrated_probabilities_from_logits(
        np.asarray(logits).reshape(-1),
        slope=1.0 if score_calibration is None else score_calibration.slope,
        intercept=0.0 if score_calibration is None else score_calibration.intercept,
    )
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if probabilities.shape != labels.shape or len(labels) == 0:
        raise ValueError("logits and labels must be non-empty aligned vectors")
    if len(np.unique(labels)) < 2:
        raise ValueError("Calibration labels must contain both classes")
    if objective not in {"f1", "precision", "recall", "balanced_accuracy"}:
        raise ValueError(f"Unsupported threshold objective: {objective}")
    if window_scope not in {"all_valid", "plasma_on"}:
        raise ValueError("Unsupported threshold-selection window scope")
    if minimum_precision is not None and not 0.0 <= minimum_precision <= 1.0:
        raise ValueError("minimum_precision must lie in [0, 1]")

    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probabilities)))
    order = np.argsort(probabilities, kind="mergesort")
    probabilities_sorted = probabilities[order]
    labels_sorted = labels[order]
    positive_prefix = np.concatenate(([0], np.cumsum(labels_sorted, dtype=np.int64)))
    total_positive = int(labels.sum())
    total_negative = int(len(labels) - total_positive)
    best: Optional[tuple[tuple[float, float, float, float], dict[str, float]]] = None
    for threshold in candidates:
        first_predicted = int(
            np.searchsorted(probabilities_sorted, threshold, side="left")
        )
        tp = total_positive - int(positive_prefix[first_predicted])
        fp = (len(labels) - first_predicted) - tp
        fn = total_positive - tp
        tn = total_negative - fp
        metrics = _confusion_metrics(
            tp, fp, fn, tn, threshold=float(threshold)
        )
        if minimum_precision is not None and metrics["precision"] < minimum_precision:
            continue
        key = (
            metrics[objective],
            metrics["precision"],
            metrics["recall"],
            float(threshold),
        )
        if best is None or key > best[0]:
            best = (key, metrics)
    if best is None:
        raise ValueError("No calibration threshold satisfies minimum_precision")
    chosen = metrics_from_probabilities(
        probabilities, labels, threshold=float(best[1]["threshold"])
    )
    return ThresholdSelection(
        threshold=float(chosen["threshold"]),
        objective=objective,
        metrics=chosen,
        n_calibration_windows=len(labels),
        window_scope=window_scope,
    )


def intervals_from_centre_predictions(
    centre_times: np.ndarray,
    predictions: np.ndarray,
    *,
    centre_step_s: Optional[float] = None,
    max_gap_s: Optional[float] = None,
    min_duration_s: float = 0.0,
) -> list[tuple[float, float]]:
    """Turn ordered centre-time decisions into non-overlapping time intervals."""

    times = np.asarray(centre_times, dtype=np.float64).reshape(-1)
    decisions = np.asarray(predictions, dtype=bool).reshape(-1)
    if times.shape != decisions.shape:
        raise ValueError("centre_times and predictions must be aligned")
    if len(times) == 0:
        return []
    if not np.all(np.isfinite(times)) or (len(times) > 1 and np.any(np.diff(times) <= 0)):
        raise ValueError("centre_times must be finite and strictly increasing")
    if centre_step_s is None:
        if len(times) < 2:
            raise ValueError("centre_step_s is required for a single centre time")
        centre_step_s = float(np.median(np.diff(times)))
    centre_step_s = float(centre_step_s)
    if centre_step_s <= 0 or min_duration_s < 0:
        raise ValueError("centre_step_s must be positive and min_duration_s non-negative")
    if max_gap_s is None:
        max_gap_s = 1.5 * centre_step_s
    if max_gap_s <= 0:
        raise ValueError("max_gap_s must be positive")

    positive_indices = np.flatnonzero(decisions)
    if len(positive_indices) == 0:
        return []
    runs: list[tuple[int, int]] = []
    run_start = int(positive_indices[0])
    previous = run_start
    for raw_index in positive_indices[1:]:
        index = int(raw_index)
        contiguous = index == previous + 1 and times[index] - times[previous] <= max_gap_s
        if not contiguous:
            runs.append((run_start, previous))
            run_start = index
        previous = index
    runs.append((run_start, previous))

    half_step = centre_step_s / 2.0
    intervals = [
        (float(times[start] - half_step), float(times[end] + half_step))
        for start, end in runs
    ]
    # A run containing exactly ``min_duration_s / centre_step_s`` centres can
    # subtract to a value a few ulps below the requested duration when its time
    # origin is non-zero.  Admit only that floating-point boundary error; the
    # tolerance is many orders of magnitude below one sample.
    duration_tolerance_s = (
        16.0
        * np.finfo(np.float64).eps
        * max(1.0, abs(float(min_duration_s)))
    )
    return [
        interval
        for interval in intervals
        if interval[1] - interval[0] >= min_duration_s - duration_tolerance_s
    ]


def interval_iou(first: tuple[float, float], second: tuple[float, float]) -> float:
    intersection = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
    union = (first[1] - first[0]) + (second[1] - second[0]) - intersection
    return float(intersection / union) if union > 0 else 0.0


def _interval_metrics(
    predicted: Sequence[tuple[float, float]],
    truth: Sequence[tuple[float, float]],
    *,
    iou_threshold: float,
) -> dict[str, Any]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must lie in [0, 1]")
    predicted = list(predicted)
    truth = list(truth)
    matched_ious: list[float] = []
    onset_errors: list[float] = []
    if predicted and truth:
        ious = np.asarray(
            [
                [interval_iou(prediction, actual) for actual in truth]
                for prediction in predicted
            ],
            dtype=np.float64,
        )
        eligible = ious >= float(iou_threshold)
        # A cardinality bonus larger than the greatest possible total-IoU
        # difference makes the assignment maximize match count first and total
        # IoU second. Ineligible edges remain zero and are filtered afterward.
        cardinality_bonus = float(min(ious.shape) + 1)
        reward = np.where(eligible, cardinality_bonus + ious, 0.0)
        predicted_indices, truth_indices = linear_sum_assignment(
            reward, maximize=True
        )
        for pred_index, true_index in zip(
            predicted_indices.tolist(), truth_indices.tolist(), strict=True
        ):
            if not eligible[pred_index, true_index]:
                continue
            matched_ious.append(float(ious[pred_index, true_index]))
            onset_errors.append(
                abs(predicted[pred_index][0] - truth[true_index][0])
            )

    n_predicted = len(predicted)
    n_truth = len(truth)
    matched = len(matched_ious)
    if n_predicted == 0 and n_truth == 0:
        precision = recall = event_f1 = 1.0
    else:
        precision = matched / n_predicted if n_predicted else 0.0
        recall = matched / n_truth if n_truth else 0.0
        event_f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

    intersection_duration = sum(
        max(0.0, min(pred[1], actual[1]) - max(pred[0], actual[0]))
        for pred in predicted
        for actual in truth
    )
    predicted_duration = sum(end - start for start, end in predicted)
    truth_duration = sum(end - start for start, end in truth)
    union_duration = predicted_duration + truth_duration - intersection_duration
    duration_iou = (
        intersection_duration / union_duration
        if union_duration > 0
        else 1.0
    )
    return {
        "n_predicted_events": n_predicted,
        "n_true_events": n_truth,
        "n_matched_events": matched,
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(event_f1),
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "duration_iou": float(duration_iou),
        "onset_mae_s": float(np.mean(onset_errors)) if onset_errors else 0.0,
        "matched_ious": matched_ious,
        "matched_onset_errors_s": onset_errors,
        "intersection_duration_s": float(intersection_duration),
        "union_duration_s": float(union_duration),
    }


def event_interval_metrics_from_centres(
    centre_times: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    *,
    centre_step_s: Optional[float] = None,
    max_gap_s: Optional[float] = None,
    min_duration_s: float = 0.0,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute one-to-one event matching and temporal IoU for one shot."""

    predicted_intervals = intervals_from_centre_predictions(
        centre_times,
        predictions,
        centre_step_s=centre_step_s,
        max_gap_s=max_gap_s,
        min_duration_s=min_duration_s,
    )
    true_intervals = intervals_from_centre_predictions(
        centre_times,
        labels,
        centre_step_s=centre_step_s,
        max_gap_s=max_gap_s,
        # The minimum-duration rule is a detector postprocessing choice. Applying
        # it to truth could erase a short missed event and turn a miss into an
        # empty-empty perfect score.
        min_duration_s=0.0,
    )
    metrics = _interval_metrics(
        predicted_intervals, true_intervals, iou_threshold=iou_threshold
    )
    metrics["predicted_intervals"] = predicted_intervals
    metrics["true_intervals"] = true_intervals
    metrics["iou_match_threshold"] = float(iou_threshold)
    metrics["prediction_minimum_duration_s"] = float(min_duration_s)
    metrics["truth_minimum_duration_s"] = 0.0
    return metrics


def event_metrics_by_shot(
    centre_times: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    shot_names: Sequence[str],
    *,
    centre_step_s: Optional[float] = None,
    max_gap_s: Optional[float] = None,
    iou_threshold: float = 0.50,
    min_duration_s: float = 0.0,
) -> dict[str, Any]:
    """Compute event metrics within shots, then micro-aggregate event counts."""

    times = np.asarray(centre_times, dtype=np.float64)
    decisions = np.asarray(predictions, dtype=bool)
    truth = np.asarray(labels, dtype=bool)
    shots = np.asarray(shot_names, dtype=str)
    if not (times.shape == decisions.shape == truth.shape == shots.shape):
        raise ValueError("centre times, decisions, labels, and shot names must align")

    per_shot: dict[str, dict[str, Any]] = {}
    for shot in sorted(set(shots.tolist())):
        mask = shots == shot
        order = np.argsort(times[mask], kind="mergesort")
        per_shot[shot] = event_interval_metrics_from_centres(
            times[mask][order],
            decisions[mask][order],
            truth[mask][order],
            centre_step_s=centre_step_s,
            max_gap_s=max_gap_s,
            iou_threshold=iou_threshold,
            min_duration_s=min_duration_s,
        )

    n_predicted = sum(item["n_predicted_events"] for item in per_shot.values())
    n_truth = sum(item["n_true_events"] for item in per_shot.values())
    matched = sum(item["n_matched_events"] for item in per_shot.values())
    matched_ious = [iou for item in per_shot.values() for iou in item["matched_ious"]]
    onset_errors = [
        error for item in per_shot.values() for error in item["matched_onset_errors_s"]
    ]
    intersection = sum(item["intersection_duration_s"] for item in per_shot.values())
    union = sum(item["union_duration_s"] for item in per_shot.values())
    if n_predicted == 0 and n_truth == 0:
        precision = recall = event_f1 = 1.0
    else:
        precision = matched / n_predicted if n_predicted else 0.0
        recall = matched / n_truth if n_truth else 0.0
        event_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    macro_eligible = [
        item
        for item in per_shot.values()
        if item["n_predicted_events"] > 0 or item["n_true_events"] > 0
    ]
    aggregate = {
        "n_predicted_events": n_predicted,
        "n_true_events": n_truth,
        "n_matched_events": matched,
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(event_f1),
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "duration_iou": float(intersection / union) if union > 0 else 1.0,
        "onset_mae_s": float(np.mean(onset_errors)) if onset_errors else 0.0,
        # Empty-empty shots contain no event-retrieval task and are undefined for
        # macro F1.  Counting them as perfect would inflate a sparse test set.
        "macro_event_f1": (
            float(np.mean([item["event_f1"] for item in macro_eligible]))
            if macro_eligible
            else None
        ),
        "macro_event_shots": len(macro_eligible),
        "iou_match_threshold": float(iou_threshold),
    }
    return {"aggregate": aggregate, "per_shot": per_shot}


def _bootstrap_interval(
    values: Sequence[float], *, n_requested: int
) -> dict[str, Any]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return {
        "ci_low": None if not len(finite) else float(np.quantile(finite, 0.025)),
        "ci_high": None if not len(finite) else float(np.quantile(finite, 0.975)),
        "valid_replicates": int(len(finite)),
        "requested_replicates": int(n_requested),
    }


def shot_cluster_bootstrap_window_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    shot_names: Sequence[str],
    *,
    threshold: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap whole shots so within-shot windows are never independent units."""

    scores = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    truth = np.asarray(labels, dtype=np.int64).reshape(-1)
    shots = np.asarray(shot_names, dtype=str).reshape(-1)
    if not (scores.shape == truth.shape == shots.shape) or not len(scores):
        raise ValueError("probabilities, labels, and shot names must align")
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be non-negative")
    unique = np.unique(shots)
    if not len(unique):
        raise ValueError("shot names must be non-empty")
    requested_metrics = (
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auprc",
        "auroc",
        "brier",
    )
    values: dict[str, list[float]] = {name: [] for name in requested_metrics}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_bootstrap)):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(shots == shot) for shot in sampled])
        metrics = metrics_from_probabilities(
            scores[indices], truth[indices], threshold=threshold
        )
        for name in requested_metrics:
            values[name].append(float(metrics[name]))
    return {
        "resampling_unit": "shot",
        "shots": int(len(unique)),
        "seed": int(seed),
        "interval": "percentile_95",
        "metrics": {
            name: _bootstrap_interval(items, n_requested=n_bootstrap)
            for name, items in values.items()
        },
    }


def shot_cluster_bootstrap_event_metrics(
    per_shot: Mapping[str, Mapping[str, Any]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap event-retrieval aggregates by complete shot records."""

    shot_ids = np.asarray(sorted(per_shot), dtype=str)
    if not len(shot_ids) or n_bootstrap < 0:
        raise ValueError("per_shot must be non-empty and n_bootstrap non-negative")
    metric_names = (
        "event_precision",
        "event_recall",
        "event_f1",
        "macro_event_f1",
        "mean_matched_iou",
        "duration_iou",
        "onset_mae_s",
    )
    values: dict[str, list[float]] = {name: [] for name in metric_names}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_bootstrap)):
        sampled = rng.choice(shot_ids, size=len(shot_ids), replace=True)
        rows = [per_shot[str(shot)] for shot in sampled]
        n_predicted = sum(int(row["n_predicted_events"]) for row in rows)
        n_truth = sum(int(row["n_true_events"]) for row in rows)
        matched = sum(int(row["n_matched_events"]) for row in rows)
        precision = matched / n_predicted if n_predicted else (1.0 if n_truth == 0 else 0.0)
        recall = matched / n_truth if n_truth else (1.0 if n_predicted == 0 else 0.0)
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        eligible = [
            row
            for row in rows
            if int(row["n_predicted_events"]) or int(row["n_true_events"])
        ]
        matched_ious = [float(item) for row in rows for item in row["matched_ious"]]
        onset_errors = [
            float(item) for row in rows for item in row["matched_onset_errors_s"]
        ]
        intersection = sum(float(row["intersection_duration_s"]) for row in rows)
        union = sum(float(row["union_duration_s"]) for row in rows)
        if n_predicted == 0 and n_truth == 0:
            # An empty-empty draw contains no event-retrieval task. Treating it
            # as a perfect replicate would push sparse-test confidence limits
            # toward one merely because the resample missed every event-bearing
            # shot. _bootstrap_interval records how many draws remain estimable.
            replicate = {name: float("nan") for name in metric_names}
        else:
            replicate = {
                "event_precision": float(precision),
                "event_recall": float(recall),
                "event_f1": float(f1),
                "macro_event_f1": (
                    float(np.mean([float(row["event_f1"]) for row in eligible]))
                    if eligible
                    else float("nan")
                ),
                "mean_matched_iou": (
                    float(np.mean(matched_ious)) if matched_ious else 0.0
                ),
                "duration_iou": float(intersection / union) if union > 0 else 0.0,
                "onset_mae_s": (
                    float(np.mean(onset_errors)) if onset_errors else 0.0
                ),
            }
        for name in metric_names:
            values[name].append(replicate[name])
    return {
        "resampling_unit": "shot",
        "shots": int(len(shot_ids)),
        "seed": int(seed),
        "interval": "percentile_95",
        "metrics": {
            name: _bootstrap_interval(items, n_requested=n_bootstrap)
            for name, items in values.items()
        },
    }


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    max_epochs: int = 100
    learning_rate: float = 5e-4
    weight_decay: float = 5e-4
    patience: int = 15
    min_delta: float = 1e-4
    gradient_clip_norm: Optional[float] = 5.0
    calibration_monitor: str = "auprc"
    threshold_objective: str = "f1"
    minimum_precision: Optional[float] = None
    event_iou_threshold: float = 0.50
    event_iou_sensitivity_thresholds: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70)
    test_bootstrap_replicates: int = 500
    event_min_duration_s: float = 0.0
    device: str = "auto"
    deterministic: bool = True

    def validate(self) -> None:
        if self.seed < 0 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("seed must be non-negative; epochs and patience must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.min_delta < 0:
            raise ValueError("learning rate must be positive and penalties non-negative")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive when supplied")
        if self.calibration_monitor not in {"loss", "f1", "auprc", "auroc"}:
            raise ValueError("Unsupported calibration monitor")
        if not 0.0 <= self.event_iou_threshold <= 1.0:
            raise ValueError("event_iou_threshold must lie in [0, 1]")
        if (
            not self.event_iou_sensitivity_thresholds
            or any(
                not 0.0 <= value <= 1.0
                for value in self.event_iou_sensitivity_thresholds
            )
            or self.event_iou_threshold not in self.event_iou_sensitivity_thresholds
        ):
            raise ValueError(
                "event_iou_sensitivity_thresholds must include the primary threshold"
            )
        if self.event_min_duration_s < 0:
            raise ValueError("event_min_duration_s must be non-negative")
        if self.test_bootstrap_replicates < 0:
            raise ValueError("test_bootstrap_replicates must be non-negative")


@dataclass
class TrainingResult:
    model: nn.Module = field(repr=False)
    threshold: float
    best_epoch: int
    history: list[dict[str, Any]]
    calibration_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    test_event_metrics: Optional[dict[str, Any]]
    score_calibration: dict[str, Any]
    checkpoint_metadata: dict[str, Any]
    checkpoint_path: Optional[str]
    checkpoint_artifact_binding: Optional[dict[str, Any]]


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def build_checkpoint_metadata(
    *,
    split: ShotSplit,
    preprocessing_config: Mapping[str, Any],
    window_config: Mapping[str, Any],
    training_config: TrainingConfig,
    threshold_selection: ThresholdSelection,
    pos_weight: float,
    counts: Mapping[str, Mapping[str, int]],
    best_epoch: int,
    model_class: str,
    model_constructor_config: Mapping[str, Any],
    runtime_provenance: Mapping[str, Any],
    source_provenance: Mapping[str, Any],
    reference_provenance: Mapping[str, Any],
    model_state_hash: str,
    score_calibration: ScoreCalibration,
    evaluation_scope_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Build explicit, serializable provenance for a v3 checkpoint."""

    return {
        "schema_version": 2,
        "model_class": model_class,
        "model_constructor_config": _plain(dict(model_constructor_config)),
        "model_state_hash_schema": MODEL_STATE_HASH_NAME,
        "model_state_sha256": str(model_state_hash),
        "feature_schema": {
            "features": [
                "shot_relative_density",
                "window_mean_subtracted_density",
            ],
            "input_layout": "N,2,time,chord",
            "chords": 11,
        },
        "seed": int(training_config.seed),
        "deterministic": bool(training_config.deterministic),
        "split_shot_names": split.as_dict(),
        "preprocessing_config": _plain(dict(preprocessing_config)),
        "window_config": _plain(dict(window_config)),
        "training_config": _plain(asdict(training_config)),
        "train_pos_weight": float(pos_weight),
        "split_counts": _plain(counts),
        "best_epoch": int(best_epoch),
        "early_stopping_split": "calibration",
        "test_used_for_model_or_threshold_selection": False,
        "decision_threshold": float(threshold_selection.threshold),
        "score_calibration": score_calibration.as_dict(),
        "postprocessing_config": {
            "threshold_comparison": ">=",
            "minimum_event_duration_s": float(training_config.event_min_duration_s),
            "maximum_gap_rule": "1.5_times_frozen_centre_step",
            "interval_endpoint_rule": "first_last_centre_plus_minus_half_step",
            "centre_step_source": "window_config.stride_ms",
        },
        "threshold_selection": {
            "split": "calibration",
            "window_scope": threshold_selection.window_scope,
            "objective": threshold_selection.objective,
            "n_windows": int(threshold_selection.n_calibration_windows),
            "metrics": _plain(threshold_selection.metrics),
        },
        "metric_definitions": dict(METRIC_DEFINITIONS),
        "runtime_provenance": _plain(dict(runtime_provenance)),
        "source_provenance": _plain(dict(source_provenance)),
        "reference_provenance": _plain(dict(reference_provenance)),
        "evaluation_scope_contract": _plain(dict(evaluation_scope_contract)),
        "history_metric_semantics": (
            "Epoch train/calibration metrics are raw weighted-BCE sigmoid diagnostics "
            "at threshold 0.5. Final reported calibration/test metrics use the frozen "
            "Platt mapping and selected threshold."
        ),
    }


def _resolved_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def train_cnn_v3(
    loaders: LoaderBundle,
    *,
    preprocessing_config: Mapping[str, Any],
    window_config: Mapping[str, Any],
    training_config: TrainingConfig = TrainingConfig(),
    model: Optional[nn.Module] = None,
    checkpoint_path: Optional[str | os.PathLike[str]] = None,
    source_provenance: Optional[Mapping[str, Any]] = None,
    reference_provenance: Optional[Mapping[str, Any]] = None,
    verbose: bool = False,
) -> TrainingResult:
    """Train with calibration-only model selection, then evaluate test once."""

    training_config.validate()
    loaders.split.validate()
    seed_everything(training_config.seed, deterministic=training_config.deterministic)
    device = _resolved_device(training_config.device)
    model = SnakeCNNV3() if model is None else model
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    if (loaders.calibration_plasma_on is None) != (loaders.test_plasma_on is None):
        raise ValueError(
            "Calibration and test plasma masks must either both be supplied or both be absent"
        )
    dual_window_scopes = loaders.calibration_plasma_on is not None
    primary_window_scope = "plasma_on" if dual_window_scopes else "all_valid"
    calibration_scope_mask = (
        np.asarray(loaders.calibration_plasma_on, dtype=bool).reshape(-1)
        if dual_window_scopes
        else np.ones(len(loaders.calibration.dataset), dtype=bool)
    )
    if (
        calibration_scope_mask.shape != (len(loaders.calibration.dataset),)
        or not calibration_scope_mask.any()
    ):
        raise ValueError("Calibration plasma mask must select aligned windows")
    evaluation_scope_contract = {
        "primary_window_scope": primary_window_scope,
        "available_window_scopes": (
            ["plasma_on", "all_valid"] if dual_window_scopes else ["all_valid"]
        ),
        "early_stopping_window_scope": primary_window_scope,
        "score_calibration_window_scope": primary_window_scope,
        "threshold_selection_window_scope": primary_window_scope,
        "event_evaluation_window_scope": "all_valid",
        "event_scope_reason": (
            "Retain the complete probability timeline so off-plasma false triggers "
            "remain visible in event retrieval."
        ),
    }

    monitor = training_config.calibration_monitor
    minimize = monitor == "loss"
    best_score = float("inf") if minimize else -float("inf")
    best_model_state: Optional[dict[str, torch.Tensor]] = None
    best_optimizer_state: Optional[dict[str, Any]] = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, training_config.max_epochs + 1):
        train_output = run_epoch_global(
            model,
            loaders.train,
            device=device,
            pos_weight=loaders.pos_weight,
            optimizer=optimizer,
            gradient_clip_norm=training_config.gradient_clip_norm,
        )
        # Only calibration is consulted inside the training loop.  The test
        # loader is intentionally not referenced until the best state and
        # decision threshold have both been frozen below.
        calibration_output = run_epoch_global(
            model,
            loaders.calibration,
            device=device,
            pos_weight=loaders.pos_weight,
        )
        calibration_primary_metrics = _raw_epoch_metrics_for_mask(
            calibration_output,
            calibration_scope_mask,
            pos_weight=loaders.pos_weight,
        )
        score = float(calibration_primary_metrics[monitor])
        if not np.isfinite(score):
            raise ValueError(f"Calibration monitor {monitor!r} is not finite")
        improvement = (
            best_score - score if minimize else score - best_score
        )
        improved = improvement > training_config.min_delta
        if best_model_state is None or improved:
            best_score = score
            best_epoch = epoch
            best_model_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "train": _plain(train_output.metrics),
                "calibration": _plain(calibration_primary_metrics),
                "calibration_primary_window_scope": primary_window_scope,
                "calibration_all_valid": _plain(calibration_output.metrics),
            }
        )
        if verbose:
            print(
                f"epoch {epoch:03d} | "
                f"train loss {train_output.metrics['loss']:.4f} | "
                f"cal loss {calibration_primary_metrics['loss']:.4f} | "
                f"cal AUPRC {calibration_primary_metrics['auprc']:.4f} "
                f"({primary_window_scope})"
            )
        if epochs_without_improvement >= training_config.patience:
            break

    if best_model_state is None or best_optimizer_state is None:
        raise RuntimeError("Training did not produce a checkpointable model state")
    model.load_state_dict(best_model_state)

    final_calibration = run_epoch_global(
        model,
        loaders.calibration,
        device=device,
        pos_weight=loaders.pos_weight,
    )
    calibration_primary_logits = final_calibration.logits[calibration_scope_mask]
    calibration_primary_labels = final_calibration.labels[calibration_scope_mask]
    score_calibration = fit_platt_score_calibration(
        calibration_primary_logits,
        calibration_primary_labels,
        fit_window_scope=primary_window_scope,
    )
    threshold_selection = select_threshold_on_calibration(
        calibration_primary_logits,
        calibration_primary_labels,
        objective=training_config.threshold_objective,
        minimum_precision=training_config.minimum_precision,
        score_calibration=score_calibration,
        window_scope=primary_window_scope,
    )
    calibration_probabilities = calibrated_probabilities_from_logits(
        final_calibration.logits,
        slope=score_calibration.slope,
        intercept=score_calibration.intercept,
    )
    calibration_all_valid = metrics_from_probabilities(
        calibration_probabilities,
        final_calibration.labels,
        threshold=threshold_selection.threshold,
    )
    calibration_all_valid["loss"] = final_calibration.metrics["loss"]
    calibration_primary = metrics_from_probabilities(
        calibration_probabilities[calibration_scope_mask],
        calibration_primary_labels,
        threshold=threshold_selection.threshold,
    )
    calibration_primary["loss"] = _weighted_bce_from_logits(
        calibration_primary_logits,
        calibration_primary_labels,
        pos_weight=loaders.pos_weight,
    )
    calibration_scope_metrics: dict[str, dict[str, Any]] = {
        "all_valid": calibration_all_valid,
    }
    if dual_window_scopes:
        calibration_scope_metrics["plasma_on"] = calibration_primary
    calibration_metrics: dict[str, Any] = dict(calibration_primary)
    calibration_metrics.update(
        {
            "primary_window_scope": primary_window_scope,
            "scope_metrics": calibration_scope_metrics,
        }
    )

    # First and only test access: all model and threshold choices are now fixed.
    test_output = run_epoch_global(
        model,
        loaders.test,
        device=device,
        pos_weight=loaders.pos_weight,
    )
    test_probabilities = calibrated_probabilities_from_logits(
        test_output.logits,
        slope=score_calibration.slope,
        intercept=score_calibration.intercept,
    )
    test_all_valid = metrics_from_probabilities(
        test_probabilities,
        test_output.labels,
        threshold=threshold_selection.threshold,
    )
    test_all_valid["loss"] = test_output.metrics["loss"]
    test_all_valid["shot_cluster_bootstrap_95_ci"] = (
        shot_cluster_bootstrap_window_metrics(
            test_probabilities,
            test_output.labels,
            loaders.test_shot_names,
            threshold=threshold_selection.threshold,
            n_bootstrap=training_config.test_bootstrap_replicates,
            seed=training_config.seed + 70_001,
        )
    )
    test_scope_mask = (
        np.asarray(loaders.test_plasma_on, dtype=bool).reshape(-1)
        if dual_window_scopes
        else np.ones(len(test_output.labels), dtype=bool)
    )
    if test_scope_mask.shape != test_output.labels.shape or not test_scope_mask.any():
        raise ValueError("Test plasma mask must select aligned windows")
    if dual_window_scopes:
        test_primary = metrics_from_probabilities(
            test_probabilities[test_scope_mask],
            test_output.labels[test_scope_mask],
            threshold=threshold_selection.threshold,
        )
        test_primary["loss"] = _weighted_bce_from_logits(
            test_output.logits[test_scope_mask],
            test_output.labels[test_scope_mask],
            pos_weight=loaders.pos_weight,
        )
        test_primary["shot_cluster_bootstrap_95_ci"] = (
            shot_cluster_bootstrap_window_metrics(
                test_probabilities[test_scope_mask],
                test_output.labels[test_scope_mask],
                loaders.test_shot_names[test_scope_mask],
                threshold=threshold_selection.threshold,
                n_bootstrap=training_config.test_bootstrap_replicates,
                seed=training_config.seed + 70_019,
            )
        )
    else:
        test_primary = test_all_valid
    test_scope_metrics: dict[str, dict[str, Any]] = {"all_valid": test_all_valid}
    if dual_window_scopes:
        test_scope_metrics["plasma_on"] = test_primary
    test_metrics: dict[str, Any] = dict(test_primary)
    test_metrics.update(
        {
            "primary_window_scope": primary_window_scope,
            "scope_metrics": test_scope_metrics,
        }
    )
    test_event_metrics: Optional[dict[str, Any]] = None
    if loaders.test_centre_times is not None:
        centre_step_s = None
        if "stride_ms" in window_config:
            centre_step_s = float(window_config["stride_ms"]) * 1e-3
        elif "stride_s" in window_config:
            centre_step_s = float(window_config["stride_s"])
        test_event_metrics = event_metrics_by_shot(
            loaders.test_centre_times,
            test_probabilities >= threshold_selection.threshold,
            test_output.labels,
            loaders.test_shot_names,
            centre_step_s=centre_step_s,
            iou_threshold=training_config.event_iou_threshold,
            min_duration_s=training_config.event_min_duration_s,
        )
        test_event_metrics["evaluation_window_scope"] = "all_valid"
        test_event_metrics["iou_sensitivity_curve"] = {
            f"{iou_threshold:.2f}": event_metrics_by_shot(
                loaders.test_centre_times,
                test_probabilities >= threshold_selection.threshold,
                test_output.labels,
                loaders.test_shot_names,
                centre_step_s=centre_step_s,
                iou_threshold=iou_threshold,
                min_duration_s=training_config.event_min_duration_s,
            )["aggregate"]
            for iou_threshold in training_config.event_iou_sensitivity_thresholds
        }
        test_event_metrics["shot_cluster_bootstrap_95_ci"] = (
            shot_cluster_bootstrap_event_metrics(
                test_event_metrics["per_shot"],
                n_bootstrap=training_config.test_bootstrap_replicates,
                seed=training_config.seed + 80_003,
            )
        )

    state_hash = model_state_sha256(best_model_state)
    metadata = build_checkpoint_metadata(
        split=loaders.split,
        preprocessing_config=preprocessing_config,
        window_config=window_config,
        training_config=training_config,
        threshold_selection=threshold_selection,
        pos_weight=loaders.pos_weight,
        counts=loaders.counts,
        best_epoch=best_epoch,
        model_class=type(model).__name__,
        model_constructor_config=getattr(model, "constructor_config", {}),
        runtime_provenance={
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "torch_version": str(torch.__version__),
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "requested_device": training_config.device,
            "resolved_device": str(device),
            "cuda_device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
        },
        source_provenance=dict(source_provenance or {}),
        reference_provenance=dict(reference_provenance or {}),
        model_state_hash=state_hash,
        score_calibration=score_calibration,
        evaluation_scope_contract=evaluation_scope_contract,
    )
    saved_path: Optional[str] = None
    checkpoint_artifact_binding: Optional[dict[str, Any]] = None
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        checkpoint_payload = {
            "model_state": best_model_state,
            "optimizer_state": best_optimizer_state,
            "history": history,
            "calibration_metrics": _plain(calibration_metrics),
            "test_metrics": _plain(test_metrics),
            "test_event_metrics": _plain(test_event_metrics),
            "metadata": metadata,
        }
        atomic_torch_save(checkpoint_payload, path)
        checkpoint_artifact_binding = build_report_artifact_binding(
            path, checkpoint_payload
        )
        saved_path = str(path)

    return TrainingResult(
        model=model,
        threshold=threshold_selection.threshold,
        best_epoch=best_epoch,
        history=history,
        calibration_metrics=calibration_metrics,
        test_metrics=test_metrics,
        test_event_metrics=test_event_metrics,
        score_calibration=score_calibration.as_dict(),
        checkpoint_metadata=metadata,
        checkpoint_path=saved_path,
        checkpoint_artifact_binding=checkpoint_artifact_binding,
    )


__all__: Sequence[str] = (
    "METRIC_DEFINITIONS",
    "ShotSplit",
    "LoaderBundle",
    "TrainingConfig",
    "TrainingResult",
    "ThresholdSelection",
    "ScoreCalibration",
    "EpochOutput",
    "seed_everything",
    "grouped_shot_split",
    "make_grouped_dataloaders",
    "metrics_from_probabilities",
    "metrics_from_logits",
    "calibrated_probabilities_from_logits",
    "fit_platt_score_calibration",
    "run_epoch_global",
    "select_threshold_on_calibration",
    "intervals_from_centre_predictions",
    "interval_iou",
    "event_interval_metrics_from_centres",
    "event_metrics_by_shot",
    "shot_cluster_bootstrap_window_metrics",
    "shot_cluster_bootstrap_event_metrics",
    "build_checkpoint_metadata",
    "train_cnn_v3",
)
