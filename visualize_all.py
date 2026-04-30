"""
visualize_all.py — Generate visual summaries for all 53 shots.

Two outputs per shot:
  1. Side-by-side panel (saved to results/shots/)
     Left  : raw 2-D interferometer heatmap  (time × 11 chords)
     Right : same heatmap with CNN snake regions highlighted in red
     Bottom: CNN probability timeline + bandpass A(t)

  2. One overview mosaic (saved to results/snake_overview.png)
     All 53 shots in a grid, ordered by CNN snake duration,
     showing the raw heatmap thumbnail + snake-fraction bar.
     Lets you scan all shots at once to build intuition.

Run:
    python visualize_all.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch

import config
from model import SnakeCNN
from data_utils import load_all_shots, normalize_shot, extract_windows

CNN_THRESHOLD = 0.60


# ── CNN inference ─────────────────────────────────────────────────────────────

def get_cnn_prob(model, data_raw, device):
    """Return per-sample probability array (N_t,)."""
    data_norm = normalize_shot(data_raw)
    windows, starts = extract_windows(
        data_norm, config.WINDOW_SAMPLES, config.STRIDE_SAMPLES
    )
    X = torch.from_numpy(windows).float().unsqueeze(1).to(device)
    with torch.no_grad():
        logit, _ = model(X)
        probs = torch.sigmoid(logit.squeeze(-1)).cpu().numpy()

    N_t     = data_raw.shape[0]
    prob_tl = np.zeros(N_t)
    count   = np.zeros(N_t)
    for i, s in enumerate(starts):
        prob_tl[s:s + config.WINDOW_SAMPLES] += probs[i]
        count  [s:s + config.WINDOW_SAMPLES] += 1
    valid = count > 0
    prob_tl[valid] /= count[valid]
    return prob_tl


# ── m=1 spatial amplitude ─────────────────────────────────────────────────────

def mode1_amplitude(data_raw):
    """Quick m=1 projection → A(t), phi(t)."""
    from scipy import signal as sig
    r  = np.linspace(-1.0, 1.0, config.N_CHORDS)
    a1 = data_raw @ np.sin(np.pi * r)
    b1 = data_raw @ np.cos(np.pi * r)
    A  = np.sqrt(a1**2 + b1**2)
    sr = config.TARGET_SAMPLE_RATE
    b, a = sig.butter(4, [config.SNAKE_FREQ_MIN_HZ / (sr / 2),
                          config.SNAKE_FREQ_MAX_HZ / (sr / 2)], btype="band")
    A_filt = sig.filtfilt(b, a, A)
    return A, A_filt


# ── Per-shot side-by-side plot ────────────────────────────────────────────────

def plot_shot(name, time, data_raw, prob_tl, save_path):
    """
    Three-row figure:
      Row 1 (tall): Raw heatmap | CNN-highlighted heatmap  (side by side)
      Row 2 (short): CNN P(snake) probability + threshold line
    """
    t_ms       = time * 1e3
    snake_mask = prob_tl >= CNN_THRESHOLD
    snake_frac = snake_mask.mean()
    A_t, A_filt = mode1_amplitude(data_raw)

    # Colour limits: symmetric around 0, robust to outliers
    vmax = np.percentile(np.abs(data_raw), 98)
    vmin = -vmax

    fig = plt.figure(figsize=(16, 8))
    fig.suptitle(
        f"{name}   |   CNN snake: {snake_frac:.1%} of shot   "
        f"({'DETECTED' if snake_mask.any() else 'no detection'})",
        fontsize=13, fontweight="bold",
        color="crimson" if snake_mask.any() else "dimgray",
    )

    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.2], hspace=0.35, wspace=0.08)

    ax_raw  = fig.add_subplot(gs[0, 0])
    ax_cnn  = fig.add_subplot(gs[0, 1], sharey=ax_raw)
    ax_prob = fig.add_subplot(gs[1, :])

    extent = [t_ms[0], t_ms[-1], -1, 1]

    # ── Left: raw heatmap ─────────────────────────────────────────────────────
    ax_raw.imshow(
        data_raw.T, aspect="auto", origin="lower",
        extent=extent, cmap="RdBu_r", vmin=vmin, vmax=vmax,
    )
    ax_raw.set_title("Raw interferometer  (11 chords × time)", fontsize=10)
    ax_raw.set_ylabel("Chord position  (r/a)")
    ax_raw.set_xlabel("Time [ms]")

    # ── Right: same heatmap + red highlight overlay ───────────────────────────
    ax_cnn.imshow(
        data_raw.T, aspect="auto", origin="lower",
        extent=extent, cmap="RdBu_r", vmin=vmin, vmax=vmax,
    )
    ax_cnn.set_title("CNN snake regions highlighted  (red = detected)", fontsize=10)
    ax_cnn.set_xlabel("Time [ms]")
    ax_cnn.tick_params(labelleft=False)

    # Build a red RGBA overlay: fully transparent where no snake, semi-opaque where snake
    overlay = np.zeros((1, len(time), 4))   # shape: (1, N_t, RGBA)
    overlay[0, snake_mask, 0] = 1.0   # R
    overlay[0, snake_mask, 3] = 0.35  # alpha (semi-transparent)
    # Stretch overlay across the full chord extent
    overlay_2d = np.repeat(overlay, 2, axis=0)   # (2, N_t, 4) for imshow extent
    ax_cnn.imshow(
        overlay_2d, aspect="auto", origin="lower",
        extent=extent, interpolation="nearest",
    )

    # ── Bottom: probability timeline ──────────────────────────────────────────
    ax_prob.fill_between(t_ms, 0, prob_tl, alpha=0.35, color="tomato", label="P(snake)")
    ax_prob.plot(t_ms, prob_tl, color="crimson", lw=1.2)
    ax_prob.axhline(CNN_THRESHOLD, color="k", ls="--", lw=0.9,
                    label=f"threshold={CNN_THRESHOLD}")

    # Overlay bandpass A(t) scaled to [0,1]
    A_scaled = np.abs(A_filt)
    if A_scaled.max() > 0:
        A_scaled = A_scaled / A_scaled.max()
    ax_prob.plot(t_ms, A_scaled * 0.9, color="steelblue", lw=0.8, alpha=0.7,
                 label="Bandpass A(t)  [scaled]")

    ax_prob.set_ylim(0, 1.05)
    ax_prob.set_ylabel("P(snake)")
    ax_prob.set_xlabel("Time [ms]")
    ax_prob.legend(loc="upper right", fontsize=8)

    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ── Overview mosaic ───────────────────────────────────────────────────────────

def plot_overview(shot_info, save_path):
    """
    Grid of 53 small heatmap thumbnails ordered by CNN snake duration.
    Snake-detected shots have a red border; others have a grey border.
    """
    n      = len(shot_info)
    n_cols = 9
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.2, n_rows * 2.0),
    )
    axes = axes.flatten()

    for i, info in enumerate(shot_info):
        ax   = axes[i]
        data = info["data_raw"]
        vmax = np.percentile(np.abs(data), 98)
        ax.imshow(
            data.T, aspect="auto", origin="lower",
            cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        )

        # Red tint overlay for snake windows
        if info["snake_mask"].any():
            mask = info["snake_mask"]
            N_t  = len(mask)
            ov   = np.zeros((11, N_t, 4))
            ov[:, mask, 0] = 1.0
            ov[:, mask, 3] = 0.4
            ax.imshow(ov, aspect="auto", origin="lower", interpolation="nearest")

        label = info["name"].replace("fir_", "")
        detected = info["snake_mask"].any()
        frac     = info["snake_mask"].mean()
        ax.set_title(
            f"{label}\n{'★ ' if detected else ''}{frac:.0%}",
            fontsize=6,
            color="crimson" if detected else "dimgray",
            pad=2,
        )
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

        # Border colour: red=detected, grey=not
        for spine in ax.spines.values():
            spine.set_edgecolor("crimson" if detected else "#aaaaaa")
            spine.set_linewidth(2.0 if detected else 0.8)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    n_detected = sum(1 for s in shot_info if s["snake_mask"].any())
    fig.suptitle(
        f"MST FIR Interferometer — All {n} Shots\n"
        f"CNN snake detected in {n_detected}/{n} shots  "
        f"(threshold={CNN_THRESHOLD}, red border = snake)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Overview mosaic saved to {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load
    print("Loading shots …")
    shots = load_all_shots(verbose=False)

    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    device    = torch.device(config.DEVICE)
    model     = SnakeCNN().to(device)
    ckpt      = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"CNN loaded  (epoch {ckpt['epoch']}, val F1={ckpt['val_metrics']['f1']:.3f})\n")

    # Output dirs
    shots_dir = os.path.join(config.RESULTS_DIR, "shots")
    os.makedirs(shots_dir, exist_ok=True)

    # Run all shots
    shot_info = []
    print(f"Generating shot visualisations …")
    for name, s in shots.items():
        prob_tl    = get_cnn_prob(model, s["data_raw"], device)
        snake_mask = prob_tl >= CNN_THRESHOLD
        snake_frac = snake_mask.mean()

        save_path = os.path.join(shots_dir, f"shot_{name}.png")
        plot_shot(name, s["time"], s["data_raw"], prob_tl, save_path)

        status = f"SNAKE {snake_frac:.0%}" if snake_mask.any() else "no snake"
        print(f"  {name:<25}  {status}")

        shot_info.append({
            "name":       name,
            "data_raw":   s["data_raw"],
            "snake_mask": snake_mask,
            "snake_frac": snake_frac,
        })

    # Sort by snake duration (descending) for the overview
    shot_info.sort(key=lambda x: -x["snake_frac"])

    # Overview mosaic
    print("\nBuilding overview mosaic …")
    overview_path = os.path.join(config.RESULTS_DIR, "snake_overview.png")
    plot_overview(shot_info, overview_path)

    n_detected = sum(1 for s in shot_info if s["snake_mask"].any())
    print(f"\nDone.  {n_detected}/53 shots with CNN snake detection.")
    print(f"Individual shots → {shots_dir}/")
    print(f"Overview mosaic  → {overview_path}")
