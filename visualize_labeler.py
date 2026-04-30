"""
visualize_labeler.py — Diagnostic plots showing exactly what the labeler accepts/rejects.

Layout per shot (5 rows, nothing overlapping):
  Row 1: Raw heatmap — unobscured, just the data
  Row 2: Gate timeline — one colored bar per gate showing pass/fail per window
  Row 3: Mode amplitudes A1..A4 (from raw data, DC-removed)
  Row 4: Coherence — old formula (A1/A1+A2) vs corrected (A1/A1+A2+A3+A4)
  Row 5: Mean |chord| from RAW data — the plasma-on indicator

Usage:
    python visualize_labeler.py                   # all shots
    python visualize_labeler.py fir_1240326024    # one shot
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
from scipy import signal as spsig

import config
from data_utils import load_all_shots, normalize_shot, extract_windows
from labeling import _build_design_matrix, extract_spatial_amplitudes_gpu, detect_snakes_gpu

N_MODES = 4

# Plasma-on gate: a window is "plasma on" if its mean |chord| (in RAW units)
# exceeds this fraction of the shot's 95th-percentile mean density.
# 0.15 means "must be at least 15% of peak plasma density".
# Raise if you see too many empty-plasma detections; lower if real plasma windows
# are being rejected.
PLASMA_ON_FRAC = 0.15   # fraction of shot 95th-percentile


def analyse_windows(data_raw: np.ndarray):
    """
    Run all four gates on every window using RAW (not z-scored) data.

    Returns a dict with per-sample timelines:
        gate_amp       : bool (N_t)  — amplitude gate passed
        gate_snr       : bool (N_t)  — SNR gate passed
        gate_coh_old   : bool (N_t)  — coherence gate, old formula  (A1 vs A2 only)
        gate_coh_new   : bool (N_t)  — coherence gate, corrected    (A1 vs A2+A3+A4)
        gate_plasma    : bool (N_t)  — plasma-on gate (raw mean |chord|)
        label_old      : bool (N_t)  — amp+snr+coh_old   (current labeler)
        label_new      : bool (N_t)  — amp+snr+coh_new   (corrected coherence)
        label_fixed    : bool (N_t)  — amp+snr+coh_new+plasma (full fix)
        coh_old_tl     : float (N_t) — coherence value, old
        coh_new_tl     : float (N_t) — coherence value, corrected
        amp_tl         : float (N_t) — A_peak per sample
        freq_tl        : float (N_t) — f_peak per sample
        A_modes        : dict m->float(N_t) — per-sample mode amplitudes from raw
        mean_density   : float (N_t) — mean |chord| per sample (raw)
    """
    device = torch.device(config.DEVICE)
    N_t    = data_raw.shape[0]
    sr     = config.TARGET_SAMPLE_RATE

    # Z-scored data — used for ALL FFT/SNR/coherence gates so results match
    # what labeling.py actually produces (SNAKE_AMP_MIN is calibrated for this).
    data_norm = normalize_shot(data_raw)

    # DC-removed raw data — used for mode amplitude display only (physical units)
    data_dc = data_raw - data_raw.mean(axis=0, keepdims=True)

    # ----- per-sample mode amplitudes from raw DC-removed data (display) -----
    r_np = np.linspace(-1.0, 1.0, config.N_CHORDS)
    A_modes = {}
    for m in range(1, N_MODES + 1):
        am = data_dc @ np.sin(m * np.pi * r_np)
        bm = data_dc @ np.cos(m * np.pi * r_np)
        A_modes[m] = np.sqrt(am**2 + bm**2)

    # ----- per-sample mean density from RAW (plasma indicator) ---------------
    mean_density = np.abs(data_raw).mean(axis=1)
    # Auto plasma threshold: 15% of the shot's 95th-percentile mean density
    plasma_threshold = float(np.percentile(mean_density, 95)) * PLASMA_ON_FRAC

    # ----- window-level gates using Z-SCORED data ----------------------------
    windows_norm, starts = extract_windows(data_norm, config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
    windows_raw,  _      = extract_windows(data_raw,  config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
    N_win = len(starts)

    batch_norm = torch.from_numpy(windows_norm.astype(np.float32)).to(device)
    X          = _build_design_matrix(device)
    A_t_gpu    = extract_spatial_amplitudes_gpu(batch_norm, X)         # (N_win, T)

    is_snake_fft, f_peak, A_peak, phi_peak = detect_snakes_gpu(
        A_t_gpu, sr,
        amp_threshold=config.SNAKE_AMP_MIN,
        band_snr=config.SNAKE_BAND_SNR,
    )

    amp_pass = (A_peak >= config.SNAKE_AMP_MIN).cpu().numpy()
    snr_pass = is_snake_fft.cpu().numpy()   # amp+SNR combined

    # per-window coherence using Z-SCORED data (matches actual labeler)
    r_t = torch.linspace(-1.0, 1.0, config.N_CHORDS, device=device)
    def proj(batch, m):
        a = (batch * torch.sin(m * torch.pi * r_t)).sum(dim=2)
        b = (batch * torch.cos(m * torch.pi * r_t)).sum(dim=2)
        return (a**2 + b**2).mean(dim=1)

    pA1 = proj(batch_norm, 1)
    pA2 = proj(batch_norm, 2)
    pA3 = proj(batch_norm, 3)
    pA4 = proj(batch_norm, 4)

    coh_old_w = (pA1 / (pA1 + pA2 + 1e-8)).cpu().numpy()
    coh_new_w = (pA1 / (pA1 + pA2 + pA3 + pA4 + 1e-8)).cpu().numpy()

    coh_gate_old = coh_old_w >= config.SNAKE_COHERENCE_MIN
    coh_gate_new = coh_new_w >= config.SNAKE_COHERENCE_MIN

    # per-window plasma gate from RAW data (auto-scaled threshold)
    win_density = np.array([np.abs(windows_raw[i]).mean() for i in range(N_win)])
    plasma_pass = win_density >= plasma_threshold

    label_old   = snr_pass & coh_gate_old
    label_new   = snr_pass & coh_gate_new
    label_fixed = snr_pass & coh_gate_new & plasma_pass

    # ----- map window results → per-sample timelines -------------------------
    def to_timeline_bool(arr):
        tl    = np.zeros(N_t, dtype=bool)
        count = np.zeros(N_t)
        for i, s in enumerate(starts):
            e = s + config.WINDOW_SAMPLES
            if arr[i]:
                tl[s:e] = True
            count[s:e] += 1
        return tl

    def to_timeline_float(arr):
        tl    = np.zeros(N_t)
        count = np.zeros(N_t)
        for i, s in enumerate(starts):
            e = s + config.WINDOW_SAMPLES
            tl[s:e]    += arr[i]
            count[s:e] += 1
        valid = count > 0
        tl[valid] /= count[valid]
        return tl

    return {
        "gate_amp":      to_timeline_bool(amp_pass),
        "gate_snr":      to_timeline_bool(snr_pass),
        "gate_coh_old":  to_timeline_bool(coh_gate_old),
        "gate_coh_new":  to_timeline_bool(coh_gate_new),
        "gate_plasma":   to_timeline_bool(plasma_pass),
        "label_old":     to_timeline_bool(label_old),
        "label_new":     to_timeline_bool(label_new),
        "label_fixed":   to_timeline_bool(label_fixed),
        "coh_old_tl":    to_timeline_float(coh_old_w),
        "coh_new_tl":    to_timeline_float(coh_new_w),
        "amp_tl":        to_timeline_float(A_peak.cpu().numpy()),
        "freq_tl":       to_timeline_float(f_peak.cpu().numpy()),
        "A_modes":          A_modes,
        "mean_density":     mean_density,
        "plasma_threshold": plasma_threshold,
    }


def plot_shot_labeler(name, time, data_raw, out_path):
    print(f"    analysing windows …", end=" ", flush=True)
    d    = analyse_windows(data_raw)
    t_ms = time * 1e3
    N_t  = len(time)

    # Summary stats
    frac_old   = d["label_old"].mean()
    frac_new   = d["label_new"].mean()
    frac_fixed = d["label_fixed"].mean()

    print(f"old={frac_old:.1%}  new_coh={frac_new:.1%}  fixed={frac_fixed:.1%}")

    vmax   = np.percentile(np.abs(data_raw), 98)
    extent = [t_ms[0], t_ms[-1], -1, 1]

    fig = plt.figure(figsize=(18, 16), facecolor="#0e0e0e")
    fig.suptitle(
        f"LABELER DIAGNOSTIC   |   {name}\n"
        f"Old label: {frac_old:.1%}   →   Fixed coherence: {frac_new:.1%} "
        f"(−{frac_old-frac_new:.1%})   →   +Plasma gate: {frac_fixed:.1%} "
        f"(−{frac_new-frac_fixed:.1%})",
        fontsize=11, fontweight="bold", color="white", y=0.995,
    )

    gs = fig.add_gridspec(
        5, 1,
        height_ratios=[2.2, 0.7, 1.2, 1.0, 0.9],
        hspace=0.50,
        left=0.07, right=0.97, top=0.95, bottom=0.04,
    )
    axes = [fig.add_subplot(gs[i]) for i in range(5)]
    for ax in axes:
        ax.set_facecolor("#1a1a1a")
        for sp in ax.spines.values():
            sp.set_edgecolor("#444444")
        ax.tick_params(colors="#aaaaaa")
        ax.set_xlim(t_ms[0], t_ms[-1])

    # ── Row 0: Raw heatmap — NO overlay ──────────────────────────────────────
    ax = axes[0]
    ax.imshow(data_raw.T, aspect="auto", origin="lower",
              extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title("Raw interferometer heatmap (no overlay — read the data here)",
                 color="white", fontsize=9)
    ax.set_ylabel("Chord r/a", color="#aaaaaa", fontsize=8)
    ax.tick_params(labelbottom=False)

    # ── Row 1: Gate pass/fail timeline (5 horizontal bands) ──────────────────
    ax = axes[1]
    gates = [
        ("Amp gate",       d["gate_amp"],     "#aaaaaa"),
        ("SNR gate",       d["gate_snr"],     "#ffcc44"),
        ("Coh OLD gate",   d["gate_coh_old"], "#ff6644"),
        ("Coh NEW gate",   d["gate_coh_new"], "#44ffaa"),
        ("Plasma gate",    d["gate_plasma"],  "#44aaff"),
    ]
    for row_i, (label, mask, color) in enumerate(gates):
        y = row_i + 0.5
        # Draw pass regions as filled bars
        ax.fill_between(t_ms, row_i, row_i + 1,
                        where=mask, color=color, alpha=0.75, step="mid")
        ax.text(t_ms[0] - 0.5, y, label, ha="right", va="center",
                fontsize=7, color=color)

    # Final labels as thick top band
    ax.fill_between(t_ms, 5.1, 5.9, where=d["label_old"],
                    color="#ff4444", alpha=0.85, step="mid",
                    label=f"Old label ({frac_old:.1%})")
    ax.fill_between(t_ms, 6.0, 6.8, where=d["label_new"],
                    color="#ffaa00", alpha=0.85, step="mid",
                    label=f"Fixed coh ({frac_new:.1%})")
    ax.fill_between(t_ms, 6.9, 7.7, where=d["label_fixed"],
                    color="#00ddff", alpha=0.85, step="mid",
                    label=f"+ Plasma gate ({frac_fixed:.1%})")

    ax.set_ylim(0, 8)
    ax.set_yticks([])
    ax.set_title("Gate pass/fail per window  (coloured band = PASSES gate)",
                 color="white", fontsize=9)
    ax.legend(loc="upper right", fontsize=7,
              facecolor="#111111", edgecolor="#444444", labelcolor="white",
              ncol=3)
    ax.tick_params(labelbottom=False)

    # ── Row 2: Mode amplitudes A1..A4 from raw DC-removed data ───────────────
    ax = axes[2]
    mode_colors = ["#ff4444", "#44aaff", "#ffcc44", "#cc44ff"]
    for m in range(1, N_MODES + 1):
        ax.plot(t_ms, d["A_modes"][m], color=mode_colors[m-1],
                lw=0.9, alpha=0.85, label=f"m={m}")
    ax.set_ylabel("Mode amplitude\n(raw DC-removed)", color="#aaaaaa", fontsize=8)
    ax.set_title("Mode amplitudes A₁–A₄  "
                 "— if A₃ or A₄ are comparable to A₁, old coherence was wrong",
                 color="white", fontsize=9)
    ax.legend(loc="upper right", fontsize=8,
              facecolor="#111111", edgecolor="#444444", labelcolor="white", ncol=4)
    ax.tick_params(labelbottom=False)

    # ── Row 3: Coherence comparison ──────────────────────────────────────────
    ax = axes[3]
    ax.plot(t_ms, d["coh_old_tl"], color="#44ff88", lw=1.1,
            label="Old: A₁²/(A₁²+A₂²)")
    ax.plot(t_ms, d["coh_new_tl"], color="#ffaa44", lw=1.1, ls="--",
            label="Fixed: A₁²/(A₁²+A₂²+A₃²+A₄²)")
    ax.axhline(config.SNAKE_COHERENCE_MIN, color="white", ls=":", lw=1.0,
               label=f"Gate = {config.SNAKE_COHERENCE_MIN}")
    ax.fill_between(t_ms,
                    d["coh_old_tl"], d["coh_new_tl"],
                    where=(d["coh_old_tl"] > d["coh_new_tl"]),
                    alpha=0.25, color="red",
                    label="Gap = windows wrongly passed by old gate")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Coherence", color="#aaaaaa", fontsize=8)
    ax.set_title("Coherence: old (green) vs corrected 4-mode (orange)  "
                 "— red gap = windows the old gate passed incorrectly",
                 color="white", fontsize=9)
    ax.legend(loc="lower right", fontsize=7.5,
              facecolor="#111111", edgecolor="#444444", labelcolor="white")
    ax.tick_params(labelbottom=False)

    # ── Row 4: Plasma-on indicator (RAW data) ─────────────────────────────────
    ax = axes[4]
    ax.fill_between(t_ms, 0, d["mean_density"], alpha=0.40, color="#88aaff")
    ax.plot(t_ms, d["mean_density"], color="#88aaff", lw=0.9,
            label="Mean |chord|  (raw units)")
    ax.axhline(d["plasma_threshold"], color="yellow", ls="--", lw=1.1,
               label=f"Plasma-on threshold = {d['plasma_threshold']:.3f}  "
                     f"(= {PLASMA_ON_FRAC:.0%} × 95th-pct)")
    # Highlight misfires: old label fired but plasma was off
    misfired = d["label_old"] & ~d["gate_plasma"]
    if misfired.any():
        ax.fill_between(t_ms, 0, d["mean_density"],
                        where=misfired, alpha=0.65, color="red",
                        label=f"⚠ Old label + plasma OFF ({misfired.mean():.1%} of shot)")
    ax.set_ylabel("Mean |chord|\n(raw)", color="#aaaaaa", fontsize=8)
    ax.set_xlabel("Time [ms]", color="#aaaaaa", fontsize=8)
    ax.set_title("Plasma-on gate (using RAW data)  "
                 "— red = labeler misfired outside real plasma",
                 color="white", fontsize=9)
    ax.legend(loc="upper right", fontsize=7.5,
              facecolor="#111111", edgecolor="#444444", labelcolor="white")

    plt.savefig(out_path, dpi=110, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out_dir = os.path.join(config.RESULTS_DIR, "labeler_debug")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading shots …")
    shots = load_all_shots(verbose=False)

    if len(sys.argv) > 1:
        key = sys.argv[1]
        if key not in shots:
            print(f"Shot '{key}' not found. Available: {list(shots.keys())[:5]} …")
            sys.exit(1)
        target = {key: shots[key]}
    else:
        target = shots

    print(f"\nGenerating labeler diagnostics for {len(target)} shot(s) …")
    print(f"Output → {out_dir}/\n")

    for name, s in target.items():
        out_path = os.path.join(out_dir, f"labeler_{name}.png")
        print(f"  {name}", end="  ")
        plot_shot_labeler(name, s["time"], s["data_raw"], out_path)

    print(f"\nDone. Open results/labeler_debug/ to inspect.")
    print(f"\nWhat to look for:")
    print(f"  Row 2 (gate bands): Red region = where old label fired but new ones don't")
    print(f"  Row 3 (mode amps) : If A3/A4 lines are large → Noah's concern is confirmed")
    print(f"  Row 4 (coherence) : Red fill = windows old gate passed but corrected gate rejects")
    print(f"  Row 5 (plasma)    : Red fill = labeler misfired in empty plasma regions")
