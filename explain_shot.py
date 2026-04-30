"""
explain_shot.py — Fully annotated educational plot for one shot.

Produces a single richly-labelled figure that explains every visual element:
  - What the raw 2-D heatmap encodes
  - What the CNN overlay means
  - What the probability curve means
  - What the bandpass A(t) oscillation means
  - Where the snake spatial pattern appears across chords

Usage:
    python explain_shot.py                      # uses default shot below
    python explain_shot.py fir_1240326024       # specify a shot name
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from scipy import signal as sig
import torch

import config
from model import SnakeCNN
from data_utils import load_all_shots, normalize_shot, extract_windows

# ── Which shot to explain ─────────────────────────────────────────────────────
DEFAULT_SHOT = "fir_1240326024"
CNN_THRESHOLD = 0.60


def get_cnn_prob(model, data_raw, device):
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


def mode1_amplitude(data_raw):
    r  = np.linspace(-1.0, 1.0, config.N_CHORDS)
    a1 = data_raw @ np.sin(np.pi * r)
    b1 = data_raw @ np.cos(np.pi * r)
    A  = np.sqrt(a1**2 + b1**2)
    sr = config.TARGET_SAMPLE_RATE
    b, a = sig.butter(4, [config.SNAKE_FREQ_MIN_HZ / (sr / 2),
                          config.SNAKE_FREQ_MAX_HZ / (sr / 2)], btype="band")
    A_filt = sig.filtfilt(b, a, A)
    return A, A_filt


def annotate(ax, xy, xytext, text, color="white", arrowcolor=None,
             fontsize=9, bold=False, ha="center"):
    """Helper: annotated arrow + label."""
    if arrowcolor is None:
        arrowcolor = color
    weight = "bold" if bold else "normal"
    ax.annotate(
        text, xy=xy, xytext=xytext,
        xycoords="data", textcoords="data",
        fontsize=fontsize, color=color, fontweight=weight, ha=ha,
        arrowprops=dict(arrowstyle="->", color=arrowcolor, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", fc="#111111", ec=arrowcolor,
                  alpha=0.75, lw=1.2),
    )


if __name__ == "__main__":
    shot_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SHOT

    print(f"Loading shots …")
    shots = load_all_shots(verbose=False)
    if shot_name not in shots:
        print(f"Shot '{shot_name}' not found. Available: {list(shots.keys())[:5]} …")
        sys.exit(1)

    s = shots[shot_name]
    time     = s["time"]
    data_raw = s["data_raw"]   # (N_t, 11)
    t_ms     = time * 1e3

    # CNN
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    device    = torch.device(config.DEVICE)
    model     = SnakeCNN().to(device)
    ckpt      = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prob_tl    = get_cnn_prob(model, data_raw, device)
    snake_mask = prob_tl >= CNN_THRESHOLD
    A_t, A_filt = mode1_amplitude(data_raw)

    vmax = np.percentile(np.abs(data_raw), 98)
    extent = [t_ms[0], t_ms[-1], 0, 11]   # chord index 0-10 on y

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 13), facecolor="#0e0e0e")
    fig.patch.set_facecolor("#0e0e0e")

    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[0.06, 2.8, 1.2],
        hspace=0.38, wspace=0.06,
        left=0.07, right=0.97, top=0.93, bottom=0.07,
    )

    # Title row
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        f"Density Snake — Annotated Interferometer Record   |   Shot {shot_name}",
        transform=ax_title.transAxes,
        fontsize=15, fontweight="bold", color="white", ha="center", va="center",
    )

    ax_raw  = fig.add_subplot(gs[1, 0])
    ax_cnn  = fig.add_subplot(gs[1, 1], sharey=ax_raw)
    ax_prob = fig.add_subplot(gs[2, :])

    for ax in [ax_raw, ax_cnn, ax_prob]:
        ax.set_facecolor("#1a1a1a")
        for spine in ax.spines.values():
            spine.set_edgecolor("#555555")

    chord_labels = [f"{r:.1f}" for r in np.linspace(-1, 1, 11)]

    # ── LEFT PANEL: Raw heatmap ───────────────────────────────────────────────
    im = ax_raw.imshow(
        data_raw.T,
        aspect="auto", origin="lower",
        extent=extent, cmap="RdBu_r",
        vmin=-vmax, vmax=vmax,
    )
    ax_raw.set_title("RAW INTERFEROMETER DATA  (no processing)", color="white",
                     fontsize=11, pad=8, fontweight="bold")
    ax_raw.set_ylabel("Chord index  (0 = outer edge, 5 = centre, 10 = outer edge)",
                      color="#aaaaaa", fontsize=8)
    ax_raw.set_xlabel("Time  [ms]", color="#aaaaaa", fontsize=9)
    ax_raw.tick_params(colors="#aaaaaa")

    # Y-axis chord labels
    ax_raw.set_yticks(np.arange(11))
    ax_raw.set_yticklabels(
        [f"Ch{i}  r/a={chord_labels[i]}" for i in range(11)],
        fontsize=6.5, color="#aaaaaa",
    )

    # Colorbar
    cbar = fig.colorbar(im, ax=ax_raw, fraction=0.025, pad=0.02)
    cbar.set_label("Line-integrated density  [a.u.]", color="#aaaaaa", fontsize=8)
    cbar.ax.tick_params(colors="#aaaaaa")

    # --- Annotation 1: main plasma discharge region
    plasma_start = t_ms[np.argmax(data_raw.mean(axis=1) > 0.05)]
    plasma_peak  = t_ms[np.argmax(data_raw.mean(axis=1))]
    annotate(ax_raw,
             xy=(plasma_peak, 5),
             xytext=(plasma_peak - 12, 9),
             text="① Main plasma discharge\nHigh density, peaked at centre\n(not a snake — just plasma ON)",
             color="#ff9966", arrowcolor="#ff9966", fontsize=8, bold=True)

    # --- Annotation 2: chord axis explanation
    ax_raw.annotate(
        "② Each ROW = one FIR chord\n    measures density along\n    a horizontal line of sight",
        xy=(t_ms[0] + 2, 2), fontsize=7.5, color="#88ccff",
        bbox=dict(boxstyle="round,pad=0.4", fc="#111133", ec="#88ccff", alpha=0.8),
    )

    # --- Annotation 3: time axis
    ax_raw.annotate(
        "③ Time runs left → right\n    Total shot ≈ 82 ms",
        xy=(t_ms[-1] - 20, 0.3), fontsize=7.5, color="#aaffaa",
        bbox=dict(boxstyle="round,pad=0.4", fc="#112211", ec="#aaffaa", alpha=0.8),
    )

    # ── RIGHT PANEL: CNN overlay ──────────────────────────────────────────────
    ax_cnn.imshow(
        data_raw.T,
        aspect="auto", origin="lower",
        extent=extent, cmap="RdBu_r",
        vmin=-vmax, vmax=vmax,
    )
    ax_cnn.set_title("CNN SNAKE DETECTION OVERLAY", color="white",
                     fontsize=11, pad=8, fontweight="bold")
    ax_cnn.set_xlabel("Time  [ms]", color="#aaaaaa", fontsize=9)
    ax_cnn.tick_params(colors="#aaaaaa", labelleft=False)

    # Red snake overlay
    overlay = np.zeros((11, len(time), 4))
    overlay[:, snake_mask, 0] = 1.0
    overlay[:, snake_mask, 3] = 0.40
    ax_cnn.imshow(overlay, aspect="auto", origin="lower",
                  extent=extent, interpolation="nearest")

    # --- Annotation 4: CNN fired region
    snake_times = t_ms[snake_mask]
    if snake_times.size > 0:
        mid_snake = snake_times[len(snake_times) // 2]
        annotate(ax_cnn,
                 xy=(mid_snake, 5),
                 xytext=(mid_snake + 8, 8.5),
                 text=f"④ CNN says SNAKE HERE\n   P(snake) ≥ {CNN_THRESHOLD}\n   Red tint = detected window",
                 color="#ff4444", arrowcolor="#ff4444", fontsize=8, bold=True)

    # --- Annotation 5: spatial stripe pattern (look in the low-density tail)
    # Find a region after main plasma where there's chord variation
    tail_start = int(0.65 * len(time))
    chord_var  = data_raw[tail_start:].std(axis=0)
    if chord_var.max() > 0.01:
        stripe_t = t_ms[tail_start + data_raw[tail_start:].std(axis=1).argmax()]
        annotate(ax_cnn,
                 xy=(stripe_t, 5),
                 xytext=(stripe_t - 15, 1.5),
                 text="⑤ Spatial snake pattern:\nChords alternate + / −\n= m=1 sinusoidal mode\nacross plasma cross-section",
                 color="#ffdd44", arrowcolor="#ffdd44", fontsize=8, bold=True)

    # --- Legend patches
    patches = [
        mpatches.Patch(color="#cc2200", alpha=0.9, label="Red = high density"),
        mpatches.Patch(color="#1144cc", alpha=0.9, label="Blue = low / negative"),
        mpatches.Patch(color=(1, 0.2, 0.2, 0.4),  label=f"Pink tint = CNN P>{CNN_THRESHOLD}"),
    ]
    ax_cnn.legend(handles=patches, loc="upper right", fontsize=7.5,
                  facecolor="#111111", edgecolor="#555555", labelcolor="white")

    # ── BOTTOM PANEL: Probability + A(t) ────────────────────────────────────
    # CNN probability
    ax_prob.fill_between(t_ms, 0, prob_tl, alpha=0.30, color="tomato")
    ax_prob.plot(t_ms, prob_tl, color="crimson", lw=1.5, label="CNN P(snake)")
    ax_prob.axhline(CNN_THRESHOLD, color="white", ls="--", lw=1.1,
                    label=f"Detection threshold = {CNN_THRESHOLD}")

    # Shade detected region
    ax_prob.fill_between(t_ms, 0, prob_tl,
                         where=snake_mask, alpha=0.55, color="crimson",
                         label="Detected as snake")

    # Bandpass A(t) scaled
    A_sc = np.abs(A_filt)
    if A_sc.max() > 0:
        A_sc = A_sc / A_sc.max() * 0.88
    ax_prob.plot(t_ms, A_sc, color="#44aaff", lw=1.0, alpha=0.85,
                 label="Bandpass A(t)  — m=1 amplitude filtered to 500–2500 Hz")

    ax_prob.set_ylim(0, 1.08)
    ax_prob.set_xlim(t_ms[0], t_ms[-1])
    ax_prob.set_ylabel("Probability / Normalised amplitude", color="#aaaaaa", fontsize=9)
    ax_prob.set_xlabel("Time  [ms]", color="#aaaaaa", fontsize=9)
    ax_prob.tick_params(colors="#aaaaaa")
    ax_prob.set_title("BOTTOM PANEL: CNN probability timeline + m=1 bandpass amplitude",
                      color="white", fontsize=10, pad=6)

    legend = ax_prob.legend(loc="upper right", fontsize=8,
                            facecolor="#111111", edgecolor="#555555", labelcolor="white")

    # --- Annotations on probability panel
    ax_prob.annotate(
        "⑥ Blue trace = bandpass-filtered m=1 amplitude\n"
        "   When this oscillates visibly → snake is rotating\n"
        "   Flat = no snake (or too weak to detect)",
        xy=(t_ms[10], 0.55), fontsize=7.5, color="#44aaff",
        bbox=dict(boxstyle="round,pad=0.4", fc="#001122", ec="#44aaff", alpha=0.85),
    )

    ax_prob.annotate(
        "⑦ Red trace = CNN confidence\n"
        "   Above dashed line → labelled SNAKE\n"
        "   Below → labelled NO SNAKE",
        xy=(t_ms[len(t_ms) // 2], 0.25), fontsize=7.5, color="#ff8888",
        bbox=dict(boxstyle="round,pad=0.4", fc="#220011", ec="#ff8888", alpha=0.85),
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir  = os.path.join(config.RESULTS_DIR, "shots")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"explained_{shot_name}.png")
    plt.savefig(out_path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\nAnnotated explanation saved to:\n  {out_path}")
