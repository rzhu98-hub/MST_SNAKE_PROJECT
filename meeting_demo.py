"""
meeting_demo.py — One script for the Noah meeting.

════════════════════════════════════════════════════════════════════════════════
  TO CHANGE THE DETECTION THRESHOLD: edit line below ↓
════════════════════════════════════════════════════════════════════════════════

Usage:
    python meeting_demo.py              # uses CNN_THRESHOLD = 0.60 (default)
    python meeting_demo.py 0.5          # override threshold from command line
    python meeting_demo.py 0.45         # try a lower threshold

Outputs (all saved to  results/meeting/thr_X.XX/ ):
    - One PNG per shot  (raw heatmap | CNN overlay | probability | regression)
    - snake_overview.png  (all 53 shots in one grid)
    - snake_summary.csv   (ranked table with regression outputs)
    - summary printed to terminal

════════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy import signal as sig

import config
from model import SnakeCNN
from data_utils import load_all_shots, normalize_shot, extract_windows

# ════════════════════════════════════════════════════════════════════════════════
#  ↓↓↓  CHANGE THIS NUMBER  ↓↓↓
CNN_THRESHOLD = 0.5
#  ↑↑↑  CHANGE THIS NUMBER  ↑↑↑
# ════════════════════════════════════════════════════════════════════════════════

# Override from command line if provided
if len(sys.argv) > 1:
    try:
        CNN_THRESHOLD = float(sys.argv[1])
        print(f"  [CLI] Using threshold = {CNN_THRESHOLD}")
    except ValueError:
        print(f"  [!] Could not parse '{sys.argv[1]}' as a number; using {CNN_THRESHOLD}")


# ── CNN inference ─────────────────────────────────────────────────────────────

def run_inference(model, data_raw, device):
    """
    Returns:
        prob_tl  : (N_t,)  per-sample probability
        reg_tl   : (N_t, 5)  per-sample regression [A, f_Hz, phi_rad, width, coherence]
    """
    data_norm = normalize_shot(data_raw)
    windows, starts = extract_windows(
        data_norm, config.WINDOW_SAMPLES, config.STRIDE_SAMPLES
    )
    X = torch.from_numpy(windows).float().unsqueeze(1).to(device)
    with torch.no_grad():
        logit, reg = model(X)
        probs   = torch.sigmoid(logit.squeeze(-1)).cpu().numpy()
        reg_out = reg.cpu().numpy()   # (N_windows, 5)

    N_t      = data_raw.shape[0]
    prob_tl  = np.zeros(N_t)
    reg_tl   = np.zeros((N_t, 5))
    count    = np.zeros(N_t)

    for i, s in enumerate(starts):
        e = s + config.WINDOW_SAMPLES
        prob_tl[s:e] += probs[i]
        reg_tl [s:e] += reg_out[i]
        count  [s:e] += 1

    valid = count > 0
    prob_tl[valid]    /= count[valid]
    reg_tl [valid, :] /= count[valid, np.newaxis]
    return prob_tl, reg_tl


def mode1_amplitude(data_raw):
    r  = np.linspace(-1.0, 1.0, config.N_CHORDS)
    a1 = data_raw @ np.sin(np.pi * r)
    b1 = data_raw @ np.cos(np.pi * r)
    A  = np.sqrt(a1**2 + b1**2)
    sr = config.TARGET_SAMPLE_RATE
    b, a = sig.butter(4, [config.SNAKE_FREQ_MIN_HZ / (sr / 2),
                          config.SNAKE_FREQ_MAX_HZ / (sr / 2)], btype="band")
    return sig.filtfilt(b, a, A)


# ── Per-shot plot ─────────────────────────────────────────────────────────────

def plot_shot(name, time, data_raw, prob_tl, reg_tl, save_path, threshold):
    t_ms       = time * 1e3
    snake_mask = prob_tl >= threshold
    snake_frac = snake_mask.mean()
    A_filt     = mode1_amplitude(data_raw)

    vmax   = np.percentile(np.abs(data_raw), 98)
    extent = [t_ms[0], t_ms[-1], -1, 1]

    fig = plt.figure(figsize=(18, 11), facecolor="#0e0e0e")
    fig.suptitle(
        f"{name}   |   threshold={threshold:.2f}   |   "
        f"CNN snake: {snake_frac:.1%} of shot   "
        f"({'★ DETECTED' if snake_mask.any() else 'no detection'})",
        fontsize=12, fontweight="bold",
        color="crimson" if snake_mask.any() else "dimgray",
    )

    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[2.5, 1.2, 1.0],
        hspace=0.42, wspace=0.08,
        left=0.07, right=0.97, top=0.94, bottom=0.06,
    )

    ax_raw  = fig.add_subplot(gs[0, 0])
    ax_cnn  = fig.add_subplot(gs[0, 1], sharey=ax_raw)
    ax_prob = fig.add_subplot(gs[1, :])
    ax_reg  = fig.add_subplot(gs[2, :])

    for ax in [ax_raw, ax_cnn, ax_prob, ax_reg]:
        ax.set_facecolor("#1a1a1a")
        for sp in ax.spines.values():
            sp.set_edgecolor("#444444")

    # ── Raw heatmap ───────────────────────────────────────────────────────────
    im = ax_raw.imshow(
        data_raw.T, aspect="auto", origin="lower",
        extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
    )
    ax_raw.set_title("Raw interferometer  (11 chords × time)", color="white",
                     fontsize=10)
    ax_raw.set_ylabel("Chord position  (r/a)", color="#aaaaaa", fontsize=8)
    ax_raw.set_xlabel("Time [ms]", color="#aaaaaa", fontsize=8)
    ax_raw.tick_params(colors="#aaaaaa")
    cb = fig.colorbar(im, ax=ax_raw, fraction=0.025, pad=0.02)
    cb.set_label("Density [a.u.]", color="#aaaaaa", fontsize=7)
    cb.ax.tick_params(colors="#aaaaaa")

    # ── CNN overlay ───────────────────────────────────────────────────────────
    ax_cnn.imshow(
        data_raw.T, aspect="auto", origin="lower",
        extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
    )
    overlay = np.zeros((2, len(time), 4))
    overlay[:, snake_mask, 0] = 1.0
    overlay[:, snake_mask, 3] = 0.35
    ax_cnn.imshow(overlay, aspect="auto", origin="lower",
                  extent=extent, interpolation="nearest")
    ax_cnn.set_title(f"CNN snake overlay  (red = P ≥ {threshold:.2f})",
                     color="white", fontsize=10)
    ax_cnn.set_xlabel("Time [ms]", color="#aaaaaa", fontsize=8)
    ax_cnn.tick_params(colors="#aaaaaa", labelleft=False)

    # ── Probability timeline ──────────────────────────────────────────────────
    ax_prob.fill_between(t_ms, 0, prob_tl, alpha=0.30, color="tomato")
    ax_prob.plot(t_ms, prob_tl, color="crimson", lw=1.4, label="CNN P(snake)")
    ax_prob.axhline(threshold, color="white", ls="--", lw=1.0,
                    label=f"threshold = {threshold:.2f}")
    ax_prob.fill_between(t_ms, 0, prob_tl, where=snake_mask,
                         alpha=0.55, color="crimson", label="Detected")

    # Bandpass A(t) scaled
    A_sc = np.abs(A_filt)
    if A_sc.max() > 0:
        A_sc = A_sc / A_sc.max() * 0.90
    ax_prob.plot(t_ms, A_sc, color="#44aaff", lw=0.9, alpha=0.8,
                 label="Bandpass m=1 A(t)")

    ax_prob.set_ylim(0, 1.08)
    ax_prob.set_xlim(t_ms[0], t_ms[-1])
    ax_prob.set_ylabel("P(snake) / norm. amp.", color="#aaaaaa", fontsize=8)
    ax_prob.tick_params(colors="#aaaaaa", labelbottom=False)
    ax_prob.legend(loc="upper right", fontsize=7.5,
                   facecolor="#111111", edgecolor="#444444", labelcolor="white")

    # ── Regression outputs (over snake windows only) ──────────────────────────
    # reg_tl columns: [A, f_Hz, phi_rad, width, coherence]
    # Both signals normalised to [0, 1] so they share one axis cleanly.
    # Frequency is scaled relative to the expected snake band (500-2500 Hz).
    # Coherence is already in [0, 1].

    # Green: instantaneous frequency from Hilbert transform of bandpass A(t)
    #        — pure analytics, always meaningful
    # Orange: CNN coherence estimate (clipped to [0,1]) — CNN regression output
    from scipy.signal import hilbert

    analytic   = hilbert(A_filt)
    inst_phase = np.unwrap(np.angle(analytic))
    inst_freq  = np.diff(inst_phase) / (2.0 * np.pi) * config.TARGET_SAMPLE_RATE
    inst_freq  = np.append(inst_freq, inst_freq[-1])   # same length as t_ms

    f_lo, f_hi = config.SNAKE_FREQ_MIN_HZ, config.SNAKE_FREQ_MAX_HZ
    f_norm     = np.clip((inst_freq - f_lo) / (f_hi - f_lo), 0.0, 1.0)
    f_plot     = np.where(snake_mask, f_norm, np.nan)

    if snake_mask.any():
        mean_hz = float(inst_freq[snake_mask].mean())
        ax_reg.plot(t_ms, f_plot, color="#44ffaa", lw=1.2, alpha=0.90,
                    label=f"Instantaneous freq (norm.)  mean={mean_hz:.0f} Hz  "
                          f"[0=500 Hz, 1=2500 Hz]")
        ax_reg.fill_between(t_ms, 0, f_plot, alpha=0.18, color="#44ffaa")

        coh_raw  = np.clip(reg_tl[:, 4], 0.0, 1.0)
        coh_plot = np.where(snake_mask, coh_raw, np.nan)
        ax_reg.plot(t_ms, coh_plot, color="#ff8844", lw=1.2, alpha=0.90,
                    label=f"CNN m=1 coherence  mean={coh_raw[snake_mask].mean():.2f}")
        ax_reg.fill_between(t_ms, 0, coh_plot, alpha=0.18, color="#ff8844")
    else:
        ax_reg.text(0.5, 0.5, "No snake windows detected at this threshold",
                    transform=ax_reg.transAxes, color="#888888",
                    ha="center", va="center", fontsize=9)

    ax_reg.set_ylim(0, 1.05)
    ax_reg.set_xlim(t_ms[0], t_ms[-1])
    ax_reg.set_ylabel("Normalised value", color="#aaaaaa", fontsize=8)
    ax_reg.set_xlabel("Time [ms]", color="#aaaaaa", fontsize=8)
    ax_reg.tick_params(colors="#aaaaaa")
    ax_reg.legend(loc="upper right", fontsize=7.5,
                  facecolor="#111111", edgecolor="#444444", labelcolor="white")
    ax_reg.set_title("Snake characterisation (snake windows only): "
                     "instantaneous freq (green, analytic) & CNN m=1 coherence (orange)",
                     color="white", fontsize=9)

    plt.savefig(save_path, dpi=110, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


# ── Overview mosaic ───────────────────────────────────────────────────────────

def plot_overview(shot_info, save_path, threshold):
    n      = len(shot_info)
    n_cols = 9
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.3, n_rows * 2.1),
                             facecolor="#0e0e0e")
    axes = axes.flatten()

    for i, info in enumerate(shot_info):
        ax   = axes[i]
        data = info["data_raw"]
        vmax = np.percentile(np.abs(data), 98)
        ax.set_facecolor("#1a1a1a")
        ax.imshow(data.T, aspect="auto", origin="lower",
                  cmap="RdBu_r", vmin=-vmax, vmax=vmax)

        if info["snake_mask"].any():
            mask = info["snake_mask"]
            N_t  = len(mask)
            ov   = np.zeros((11, N_t, 4))
            ov[:, mask, 0] = 1.0
            ov[:, mask, 3] = 0.4
            ax.imshow(ov, aspect="auto", origin="lower", interpolation="nearest")

        label    = info["name"].replace("fir_", "")
        detected = info["snake_mask"].any()
        frac     = info["snake_mask"].mean()
        ax.set_title(
            f"{label}\n{'★ ' if detected else ''}{frac:.0%}",
            fontsize=5.5,
            color="crimson" if detected else "#888888",
            pad=2,
        )
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for sp in ax.spines.values():
            sp.set_edgecolor("crimson" if detected else "#555555")
            sp.set_linewidth(2.0 if detected else 0.7)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    n_det = sum(1 for s in shot_info if s["snake_mask"].any())
    fig.suptitle(
        f"MST FIR — All {n} shots   |   threshold={threshold:.2f}   |   "
        f"CNN detected snake in {n_det}/{n} shots   (red border = snake, ★ = detected)",
        fontsize=11, fontweight="bold", color="white", y=1.005,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Overview mosaic → {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\n{'═'*65}")
    print(f"  MST Snake Meeting Demo   |   threshold = {CNN_THRESHOLD:.2f}")
    print(f"{'═'*65}\n")

    # Output folder
    out_dir = os.path.join(
        config.RESULTS_DIR, "meeting", f"thr_{CNN_THRESHOLD:.2f}"
    )
    os.makedirs(out_dir, exist_ok=True)
    print(f"  Output → {out_dir}\n")

    # Load data
    print("  Loading shots …")
    shots = load_all_shots(verbose=False)

    # Load CNN
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    device    = torch.device(config.DEVICE)
    model     = SnakeCNN().to(device)
    ckpt      = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  CNN loaded  (epoch {ckpt['epoch']}, "
          f"val F1={ckpt['val_metrics']['f1']:.3f})\n")

    # Run all shots
    rows      = []
    shot_info = []

    print(f"  {'Shot':<25} {'Status':<15} {'Dur ms':>8}  {'Peak P':>7}  "
          f"{'Est f [Hz]':>11}  {'Coh':>6}")
    print(f"  {'─'*72}")

    for name, s in shots.items():
        prob_tl, reg_tl = run_inference(model, s["data_raw"], device)
        snake_mask  = prob_tl >= CNN_THRESHOLD
        snake_frac  = snake_mask.mean()
        dur_ms      = snake_mask.sum() / config.TARGET_SAMPLE_RATE * 1e3
        peak_prob   = float(prob_tl.max())

        # Mean regression values over snake windows only
        if snake_mask.any():
            mean_f   = float(reg_tl[snake_mask, 1].mean())
            mean_coh = float(reg_tl[snake_mask, 4].mean())
            mean_A   = float(reg_tl[snake_mask, 0].mean())
        else:
            mean_f = mean_coh = mean_A = 0.0

        # Save per-shot plot
        plot_shot(
            name, s["time"], s["data_raw"], prob_tl, reg_tl,
            os.path.join(out_dir, f"shot_{name}.png"),
            CNN_THRESHOLD,
        )

        status = f"★ SNAKE {snake_frac:.0%}" if snake_mask.any() else "  no snake"
        print(f"  {name:<25} {status:<15} {dur_ms:>8.1f}  {peak_prob:>7.3f}  "
              f"{mean_f:>11.0f}  {mean_coh:>6.3f}")

        rows.append({
            "shot":           name,
            "cnn_detected":   snake_mask.any(),
            "snake_dur_ms":   round(float(dur_ms), 1),
            "snake_frac_pct": round(float(snake_frac * 100), 1),
            "peak_prob":      round(peak_prob, 3),
            "mean_A":         round(mean_A, 4),
            "mean_f_Hz":      round(mean_f, 1),
            "mean_coherence": round(mean_coh, 3),
            "threshold":      CNN_THRESHOLD,
        })
        shot_info.append({
            "name":       name,
            "data_raw":   s["data_raw"],
            "snake_mask": snake_mask,
            "snake_frac": snake_frac,
        })

    # Sort by snake duration for overview
    shot_info.sort(key=lambda x: -x["snake_frac"])
    rows.sort(key=lambda r: (-int(r["cnn_detected"]), -r["snake_dur_ms"]))

    # Summary stats
    n_det  = sum(1 for r in rows if r["cnn_detected"])
    tot_ms = sum(r["snake_dur_ms"] for r in rows if r["cnn_detected"])
    print(f"\n  {'─'*72}")
    print(f"  Threshold={CNN_THRESHOLD:.2f}  →  "
          f"{n_det}/{len(rows)} shots detected   "
          f"({tot_ms:.0f} ms total snake time)")

    # Overview mosaic
    print(f"\n  Building overview mosaic …")
    plot_overview(shot_info, os.path.join(out_dir, "snake_overview.png"), CNN_THRESHOLD)

    # CSV
    csv_path = os.path.join(out_dir, "snake_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Summary CSV  → {csv_path}")

    print(f"\n  All outputs in: {out_dir}")
    print(f"{'═'*65}\n")
