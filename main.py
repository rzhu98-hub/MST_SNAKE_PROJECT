"""
main.py — End-to-end pipeline: load → label → train → evaluate.

Run this script from the snake_project/ directory:
    cd snake_project
    python main.py

Stages
──────
  1. EXPLORE  — load all shots, print stats, plot a sample shot
  2. LABEL    — generate physics-based pseudo-labels (or load from cache)
  3. TRAIN    — train the SnakeCNN
  4. EVALUATE — quantitative metrics + visualisations
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless-safe; change to "TkAgg" or "Qt5Agg" for interactive

import config
from data_utils  import (load_all_shots, build_windows_dataset,
                          train_val_split_by_shot)
from mark2.labeling_v2 import (label_all_windows_v2, save_labels, load_labels)
from dataset     import make_dataloaders
from train       import train as train_model
from evaluate    import evaluate_model, plot_training, visualize_shot, plot_snake_params
from model       import SnakeCNN

import torch


def parse_args():
    p = argparse.ArgumentParser(description="Density-snake CNN pipeline")
    p.add_argument("--stage",  choices=["all", "explore", "label", "train", "eval"],
                   default="all", help="Which stage to run (default: all)")
    p.add_argument("--no-cache", action="store_true",
                   help="Regenerate labels even if cache exists")
    p.add_argument("--device", default=config.DEVICE,
                   help="Torch device (default: auto)")
    return p.parse_args()


# ── Stage 1: Explore ──────────────────────────────────────────────────────────

def stage_explore(shots: dict) -> None:
    import matplotlib.pyplot as plt

    print("\n" + "="*60)
    print("  STAGE 1: Data Exploration")
    print("="*60)

    for name, s in list(shots.items())[:3]:
        T, C = s["data_raw"].shape
        print(f"\n{name}")
        print(f"  Duration : {s['time'][-1]*1e3:.1f} ms "
              f"(N={T} samples, sr={s['sample_rate']:.0f} Hz)")
        print(f"  Data     : shape={s['data_raw'].shape}, "
              f"min={s['data_raw'].min():.3f}, max={s['data_raw'].max():.3f}")

    # Plot one shot
    name0 = list(shots.keys())[0]
    s0    = shots[name0]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    im = axes[0].imshow(
        s0["data_raw"].T, aspect="auto",
        extent=[s0["time"][0]*1e3, s0["time"][-1]*1e3, 0, 11],
        origin="lower", cmap="RdBu_r",
    )
    plt.colorbar(im, ax=axes[0], label="density [a.u.]")
    axes[0].set_ylabel("Chord"); axes[0].set_title(f"Raw data — {name0}")

    for c in range(config.N_CHORDS):
        axes[1].plot(s0["time"]*1e3, s0["data_raw"][:, c], lw=0.5, alpha=0.7)
    axes[1].set_xlabel("Time [ms]"); axes[1].set_ylabel("density [a.u.]")
    axes[1].set_title("Individual chords")
    plt.tight_layout()

    out = os.path.join(config.RESULTS_DIR, "explore_sample.png")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSample plot saved to {out}")
    plt.close()


# ── Stage 2: Label ────────────────────────────────────────────────────────────

def stage_label(shots: dict, use_cache: bool = True, device: str = config.DEVICE):
    print("\n" + "="*60)
    print("  STAGE 2: Physics-based pseudo-labeling  [v2 labeler]")
    print("="*60)

    # Build normalised windows (used by CNN training)
    from data_utils import normalize_shot, extract_windows
    print("\nExtracting sliding windows …")
    X, start_times, shot_indices, shot_names = build_windows_dataset(shots)
    print(f"Total windows: {len(X)} × {X.shape[1]} timesteps × {X.shape[2]} chords")

    # Also build raw windows (needed by v2 stability gate)
    X_raw_list = []
    for name in shot_names:
        win_raw, _ = extract_windows(shots[name]["data_raw"],
                                     config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
        X_raw_list.append(win_raw.astype(np.float32))
    X_raw = np.concatenate(X_raw_list, axis=0)

    # Labels
    if use_cache and os.path.exists(config.LABELS_CACHE):
        print(f"\nLoading labels from cache: {config.LABELS_CACHE}")
        labels, params = load_labels(config.LABELS_CACHE)
    else:
        print("\nGenerating labels with v2 labeler …")
        labels, params = label_all_windows_v2(
            X, X_raw, device_str=device, verbose=True
        )
        save_labels(config.LABELS_CACHE, labels, params)

    return X, shot_indices, shot_names, labels, params


# ── Stage 3: Train ────────────────────────────────────────────────────────────

def stage_train(X, shot_indices, shot_names, labels, params, device: str):
    print("\n" + "="*60)
    print("  STAGE 3: Model Training")
    print("="*60)

    train_shots, val_shots = train_val_split_by_shot(shot_names)
    print(f"Train shots: {len(train_shots)} | Val shots: {len(val_shots)}")

    train_loader, val_loader = make_dataloaders(
        X, labels, params, shot_indices, shot_names, train_shots
    )

    model = train_model(
        train_loader, val_loader,
        device=device,
    )
    return model, val_loader, train_shots, val_shots


# ── Stage 4: Evaluate ─────────────────────────────────────────────────────────

def stage_evaluate(model, val_loader, shots: dict, val_shots: list, device: str):
    print("\n" + "="*60)
    print("  STAGE 4: Evaluation")
    print("="*60)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    results = evaluate_model(model, val_loader, device=device)

    # Training curves
    hist_path = os.path.join(config.CHECKPOINT_DIR, "history.json")
    if os.path.exists(hist_path):
        plot_training(
            history_path=hist_path,
            save_path=os.path.join(config.RESULTS_DIR, "training_curves.png"),
        )

    # Regression scatter
    snake_mask = results["labels"] == 1
    if snake_mask.any():
        plot_snake_params(
            results["reg_pred"], results["reg_true"], snake_mask,
            save_path=os.path.join(config.RESULTS_DIR, "regression_scatter.png"),
        )

    # Visualise up to 3 val shots
    for shot_name in val_shots[:3]:
        shot_path = shots[shot_name]["filepath"]
        out_path  = os.path.join(config.RESULTS_DIR, f"shot_{shot_name}.png")
        print(f"\nVisualising {shot_name} …")
        try:
            visualize_shot(
                model, shot_path,
                device=device,
                save_path=out_path,
            )
        except Exception as e:
            print(f"  WARNING: visualise_shot failed for {shot_name}: {e}")

    print(f"\nAll results saved to {config.RESULTS_DIR}/")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    print(f"\nDevice: {args.device}")
    print(f"Data directory: {config.DATA_DIR}")

    # ── Load shots (always needed) ─────────────────────────────────────────
    print("\nLoading shots …")
    shots = load_all_shots(verbose=True)

    if args.stage in ("all", "explore"):
        stage_explore(shots)

    if args.stage in ("all", "label", "train", "eval"):
        X, shot_indices, shot_names, labels, params = stage_label(
            shots, use_cache=not args.no_cache, device=args.device
        )

    if args.stage in ("all", "train", "eval"):
        model, val_loader, train_shots, val_shots = stage_train(
            X, shot_indices, shot_names, labels, params, args.device
        )

    if args.stage in ("all", "eval"):
        stage_evaluate(model, val_loader, shots, val_shots, args.device)


if __name__ == "__main__":
    main()
