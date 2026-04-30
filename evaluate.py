"""
evaluate.py — Evaluation metrics and visualisation for the trained SnakeCNN.

Key functions
─────────────
evaluate_model()  — full quantitative evaluation on any DataLoader
plot_training()   — loss / F1 curves from training history
visualize_shot()  — overlay CNN predictions on raw interferometer data for a shot
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
from typing import Dict, List, Optional

import config
from model import SnakeCNN
from data_utils import load_shot, estimate_sample_rate, extract_windows, normalize_shot, downsample_shot


# ── Quantitative evaluation ───────────────────────────────────────────────────

def evaluate_model(
    model: SnakeCNN,
    loader,
    device: str = config.DEVICE,
    threshold: float = 0.5,
) -> dict:
    """
    Run model over a DataLoader and return:
      - detection: accuracy, precision, recall, F1, AUC-ROC
      - regression: MAE per parameter (A, f_Hz, phi, width) on snake windows
    """
    from sklearn.metrics import roc_auc_score, classification_report

    model.eval()
    device = torch.device(device)

    all_logits, all_labels, all_reg_pred, all_reg_true = [], [], [], []

    with torch.no_grad():
        for x, labels, params in loader:
            x      = x.to(device)
            logit, reg = model(x)
            all_logits.append(logit.squeeze(-1).cpu())
            all_labels.append(labels.cpu())
            all_reg_pred.append(reg.cpu())
            all_reg_true.append(params.cpu())

    logits  = torch.cat(all_logits).numpy()
    labels  = torch.cat(all_labels).numpy().astype(int)
    probs   = 1 / (1 + np.exp(-logits))    # sigmoid
    preds   = (probs >= threshold).astype(int)
    reg_pred = torch.cat(all_reg_pred).numpy()
    reg_true = torch.cat(all_reg_true).numpy()

    print("\n── Detection ────────────────────────────────────────")
    print(classification_report(labels, preds, target_names=["no-snake", "snake"]))

    try:
        auc = roc_auc_score(labels, probs)
        print(f"AUC-ROC: {auc:.4f}")
    except ValueError:
        auc = float("nan")
        print("AUC-ROC: (only one class present)")

    # Regression MAE on snake windows
    snake_mask = labels == 1
    if snake_mask.any():
        mae = np.abs(reg_pred[snake_mask] - reg_true[snake_mask]).mean(axis=0)
        param_names = ["A (amplitude)", "f_Hz (frequency)", "phi_rad (phase)", "width", "coherence"]
        print("\n── Regression MAE (snake windows only) ─────────────")
        for name, err in zip(param_names, mae):
            print(f"  {name:22s}: {err:.4f}")
    else:
        mae = np.full(config.REGRESSION_DIM, float("nan"))
        print("(No snake windows in this split — regression MAE not computed)")

    return {
        "auc":    auc,
        "preds":  preds,
        "labels": labels,
        "probs":  probs,
        "reg_pred": reg_pred,
        "reg_true": reg_true,
        "reg_mae":  mae,
    }


# ── Training curves ───────────────────────────────────────────────────────────

def plot_training(
    history_path: str = os.path.join(config.CHECKPOINT_DIR, "history.json"),
    save_path: Optional[str] = None,
) -> None:
    """Plot loss and F1 curves from the JSON history saved during training."""
    with open(history_path) as f:
        hist = json.load(f)

    epochs = range(1, len(hist["train"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Total loss
    axes[0].plot(epochs, [e["loss_total"] for e in hist["train"]], label="train")
    axes[0].plot(epochs, [e["loss_total"] for e in hist["val"]],   label="val")
    axes[0].set_title("Total Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()

    # Detection loss
    axes[1].plot(epochs, [e["loss_det"] for e in hist["train"]], label="train")
    axes[1].plot(epochs, [e["loss_det"] for e in hist["val"]],   label="val")
    axes[1].set_title("Detection Loss (BCE)"); axes[1].set_xlabel("Epoch"); axes[1].legend()

    # F1
    axes[2].plot(epochs, [e["f1"] for e in hist["train"]], label="train")
    axes[2].plot(epochs, [e["f1"] for e in hist["val"]],   label="val")
    axes[2].set_title("F1 Score"); axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1); axes[2].legend()

    plt.suptitle("SnakeCNN Training History", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to {save_path}")
    plt.show()


# ── Per-shot visualisation ────────────────────────────────────────────────────

def visualize_shot(
    model: SnakeCNN,
    shot_path: str,
    device: str = config.DEVICE,
    threshold: float = 0.5,
    save_path: Optional[str] = None,
    window_size: int = config.WINDOW_SAMPLES,
    stride: int      = config.STRIDE_SAMPLES,
) -> None:
    """
    For a single shot:
      - Top: heat-map of all 11 chord signals over time
      - Bottom: CNN snake probability over time  (red band = snake)

    Parameters
    ----------
    shot_path : path to .hdf5 file
    """
    device = torch.device(device)
    model.eval()

    # Load, downsample, and normalise (same pipeline as training)
    time, data_raw = load_shot(shot_path)
    sr             = estimate_sample_rate(time)
    time, data_raw = downsample_shot(time, data_raw, sr)
    sr             = config.TARGET_SAMPLE_RATE
    data_norm      = normalize_shot(data_raw)

    # Extract windows and run CNN
    windows, starts = extract_windows(data_norm, window_size, stride)
    # (N_windows, T, 11) → (N_windows, 1, T, 11)
    X_tensor = torch.from_numpy(windows).float().unsqueeze(1).to(device)

    with torch.no_grad():
        logit, reg = model(X_tensor)
        probs = torch.sigmoid(logit.squeeze(-1)).cpu().numpy()

    # Map per-window probability back to a per-sample probability timeline
    # (simple assignment; overlapping windows are averaged)
    prob_timeline = np.full(len(time), np.nan)
    count         = np.zeros(len(time))
    for i, s in enumerate(starts):
        prob_timeline[s : s + window_size] = np.nansum(
            [np.where(np.isnan(prob_timeline[s:s+window_size]), 0,
                      prob_timeline[s:s+window_size]),
             np.full(window_size, probs[i])], axis=0
        )
        count[s : s + window_size] += 1
    valid = count > 0
    prob_timeline[valid] /= count[valid]

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    # Heat-map of chord data
    img = ax1.imshow(
        data_raw.T,   # (11, N_t)
        aspect="auto",
        extent=[time[0]*1e3, time[-1]*1e3, -1, 1],
        origin="lower", cmap="RdBu_r",
        vmin=np.percentile(data_raw, 2),
        vmax=np.percentile(data_raw, 98),
    )
    plt.colorbar(img, ax=ax1, label="Line-integrated density [a.u.]")
    ax1.set_ylabel("Chord position (r/a)")
    ax1.set_title(f"FIR Interferometer — {os.path.basename(shot_path)}")

    # Snake probability
    t_ms = time * 1e3
    ax2.fill_between(t_ms, 0, prob_timeline, alpha=0.4, color="tomato", label="CNN P(snake)")
    ax2.plot(t_ms, prob_timeline, color="crimson", lw=1.2)
    ax2.axhline(threshold, color="k", ls="--", lw=0.8, label=f"threshold={threshold}")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("P(snake)")
    ax2.set_xlabel("Time [ms]")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Shot visualisation saved to {save_path}")
    plt.show()


def plot_snake_params(
    reg_pred: np.ndarray,
    reg_true: np.ndarray,
    snake_mask: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Scatter plots of predicted vs. true regression parameters for snake windows.
    """
    param_names  = ["Amplitude A", "Frequency f [Hz]", "Phase φ [rad]", "Width (r/a)", "Coherence"]
    pred  = reg_pred[snake_mask]
    truth = reg_true[snake_mask]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, (ax, name) in enumerate(zip(axes, param_names)):
        ax.scatter(truth[:, i], pred[:, i], alpha=0.4, s=10, color="steelblue")
        lo = min(truth[:, i].min(), pred[:, i].min())
        hi = max(truth[:, i].max(), pred[:, i].max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel("True"); ax.set_ylabel("Predicted")
        ax.set_title(name)
    plt.suptitle("Regression: Predicted vs True snake parameters", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Regression scatter saved to {save_path}")
    plt.show()
