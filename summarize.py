"""
summarize.py — CNN snake detection summary across all shots.

What this does:
  1. Loads the trained CNN and runs inference on all 53 shots
  2. Prints a ranked table: which shots have snakes, how much time, peak probability
  3. Saves results/snake_summary.csv for use in papers / sharing with Noah
  4. Reorganises results/ into clean subfolders

Run:
    python summarize.py
"""

import os
import shutil
import csv
import numpy as np
import torch

import config
from model import SnakeCNN
from data_utils import load_all_shots, normalize_shot, extract_windows

CNN_THRESHOLD = 0.60   # matches the best threshold from the sweep


# ── Inference helper ──────────────────────────────────────────────────────────

def cnn_prob_timeline(model, shot: dict, device, threshold: float = CNN_THRESHOLD):
    """Sliding-window CNN → per-sample probability array and detection mask."""
    data_norm = normalize_shot(shot["data_raw"])
    windows, starts = extract_windows(
        data_norm, config.WINDOW_SAMPLES, config.STRIDE_SAMPLES
    )
    X = torch.from_numpy(windows).float().unsqueeze(1).to(device)
    model.eval()
    with torch.no_grad():
        logit, reg = model(X)
        probs = torch.sigmoid(logit.squeeze(-1)).cpu().numpy()
        reg_out = reg.cpu().numpy()          # (N_windows, 5)

    time   = shot["time"]
    prob_tl = np.zeros(len(time))
    count   = np.zeros(len(time))
    # Also accumulate regression outputs (only for snake-positive windows)
    reg_sum  = np.zeros(config.REGRESSION_DIM)
    reg_n    = 0

    for i, s in enumerate(starts):
        prob_tl[s:s + config.WINDOW_SAMPLES] += probs[i]
        count  [s:s + config.WINDOW_SAMPLES] += 1
        if probs[i] >= threshold:
            reg_sum += reg_out[i]
            reg_n   += 1

    valid = count > 0
    prob_tl[valid] /= count[valid]
    reg_mean = reg_sum / max(reg_n, 1)
    return prob_tl, (prob_tl >= threshold), reg_mean


# ── Reorganise results folder ─────────────────────────────────────────────────

def organise_results(results_dir: str):
    """Move existing PNGs into clean subfolders."""
    subdirs = {
        "training":    ["training_curves.png", "regression_scatter.png", "explore_sample.png"],
        "shots":       lambda f: f.startswith("shot_"),
        "comparisons": lambda f: f.startswith("compare_"),
    }

    for sub in ["training", "shots", "comparisons"]:
        os.makedirs(os.path.join(results_dir, sub), exist_ok=True)

    for fname in os.listdir(results_dir):
        fpath = os.path.join(results_dir, fname)
        if not os.path.isfile(fpath) or not fname.endswith(".png"):
            continue
        if fname in subdirs["training"]:
            shutil.move(fpath, os.path.join(results_dir, "training", fname))
        elif fname.startswith("shot_"):
            shutil.move(fpath, os.path.join(results_dir, "shots", fname))
        elif fname.startswith("compare_"):
            shutil.move(fpath, os.path.join(results_dir, "comparisons", fname))

    print(f"  results/training/    — training curves, regression scatter")
    print(f"  results/shots/       — per-shot CNN visualisations")
    print(f"  results/comparisons/ — baseline vs CNN overlays")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Load shots
    print("Loading shots …")
    shots = load_all_shots(verbose=False)

    # 2. Load CNN
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    device    = torch.device(config.DEVICE)
    model     = SnakeCNN().to(device)
    ckpt      = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"CNN loaded  (best checkpoint: epoch {ckpt['epoch']}, "
          f"val F1={ckpt['val_metrics']['f1']:.3f})")
    print(f"Detection threshold: {CNN_THRESHOLD}\n")

    # 3. Run inference on every shot
    rows = []
    for name, s in shots.items():
        prob_tl, snake_mask, reg_mean = cnn_prob_timeline(model, s, device)
        duration_s   = s["time"][-1] - s["time"][0]
        snake_dur_ms = snake_mask.sum() / config.TARGET_SAMPLE_RATE * 1e3
        snake_frac   = snake_mask.mean()
        peak_prob    = float(prob_tl.max())
        mean_prob    = float(prob_tl[snake_mask].mean()) if snake_mask.any() else 0.0

        rows.append({
            "shot":            name,
            "cnn_detected":    snake_mask.any(),
            "snake_dur_ms":    round(float(snake_dur_ms), 1),
            "snake_frac_pct":  round(float(snake_frac * 100), 1),
            "peak_prob":       round(peak_prob, 3),
            "mean_prob_snake": round(mean_prob, 3),
            # mean regression outputs over snake windows
            "mean_A":          round(float(reg_mean[0]), 4),
            "mean_f_Hz":       round(float(reg_mean[1]), 1),
            "mean_coherence":  round(float(reg_mean[4]), 3),
        })

    # 4. Sort: snake shots first, then by duration descending
    rows.sort(key=lambda r: (-int(r["cnn_detected"]), -r["snake_dur_ms"]))

    # 5. Print summary table
    n_snake = sum(1 for r in rows if r["cnn_detected"])
    print(f"{'─'*85}")
    print(f"  CNN SNAKE DETECTION SUMMARY  (threshold={CNN_THRESHOLD})")
    print(f"  {n_snake}/{len(rows)} shots detected with snake activity")
    print(f"{'─'*85}")
    print(f"{'Shot':<22} {'Snake?':>7} {'Duration':>10} {'Frac%':>7} "
          f"{'PeakP':>7} {'MeanA':>8} {'MeanF_Hz':>10} {'Coh':>6}")
    print(f"{'─'*85}")
    for r in rows:
        flag = "YES ✓" if r["cnn_detected"] else "no"
        print(
            f"{r['shot']:<22} {flag:>7} {r['snake_dur_ms']:>8.1f}ms "
            f"{r['snake_frac_pct']:>6.1f}% {r['peak_prob']:>7.3f} "
            f"{r['mean_A']:>8.4f} {r['mean_f_Hz']:>10.1f} {r['mean_coherence']:>6.3f}"
        )
    print(f"{'─'*85}")
    print(f"\nTotal snake time across all shots: "
          f"{sum(r['snake_dur_ms'] for r in rows if r['cnn_detected']):.1f} ms "
          f"({n_snake} shots)")

    # 6. Save CSV
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(config.RESULTS_DIR, "snake_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSummary saved to {csv_path}")

    # 7. Reorganise results folder
    print("\nOrganising results folder …")
    organise_results(config.RESULTS_DIR)
    print("Done.")
