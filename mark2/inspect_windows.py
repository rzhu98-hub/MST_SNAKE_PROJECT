"""
mark2/inspect_windows.py — Show every labeled window so you can judge them yourself.

For a given shot, generates a grid of ALL windows the labeler called snake.
Each tile shows:
  - The raw 11-chord × 256-sample heatmap of that window
  - Border colour:  GREEN  = old label AND new coherence (confirmed)
                    ORANGE = old label only (removed by coherence fix)
                    (no tile shown for non-snake windows)
  - Title text: time in shot, old coherence, new coherence, freq estimate

Also generates a "borderline" page showing only the ORANGE windows
(the ones the coherence fix would remove) so you can judge them directly.

Usage:
    python mark2/inspect_windows.py fir_1240326024        # one shot, default sort
    python mark2/inspect_windows.py fir_1240326024 coh    # sort by coherence
    python mark2/inspect_windows.py fir_1240322008        # one of the 3 zero-shots

Outputs → results/mark2/<shot_name>/
    windows_all.png        all snake windows (green=kept, orange=removed)
    windows_borderline.png only the orange ones (removed by coherence fix)
    windows_nonsnake.png   sample of non-snake windows (for comparison)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch

# Add parent dir to path so we can import project modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_utils import load_all_shots, normalize_shot, extract_windows
from labeling import _build_design_matrix, extract_spatial_amplitudes_gpu, detect_snakes_gpu

COHERENCE_THRESHOLD = config.SNAKE_COHERENCE_MIN   # 0.55
N_MODES = 4
MAX_TILES = 120   # max windows per grid page (keep file size sane)


def compute_window_labels(data_raw):
    """
    Returns dict with one entry per window:
        starts       : (N_win,)  start sample indices
        t_ms         : (N_win,)  start time in ms
        snr_pass     : (N_win,)  bool — amp+SNR gate
        coh_old      : (N_win,)  float coherence, A1/(A1+A2)
        coh_new      : (N_win,)  float coherence, A1/(A1+A2+A3+A4)
        coh_gate_old : (N_win,)  bool
        coh_gate_new : (N_win,)  bool
        label_old    : (N_win,)  bool — snr+coh_old
        label_new    : (N_win,)  bool — snr+coh_new
        freq         : (N_win,)  float Hz
        windows_raw  : (N_win, T, 11) raw chord data for each window
    """
    device    = torch.device(config.DEVICE)
    data_norm = normalize_shot(data_raw)
    sr        = config.TARGET_SAMPLE_RATE

    windows_norm, starts = extract_windows(data_norm, config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
    windows_raw,  _      = extract_windows(data_raw,  config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
    N_win = len(starts)

    batch = torch.from_numpy(windows_norm.astype(np.float32)).to(device)
    X     = _build_design_matrix(device)
    A_t   = extract_spatial_amplitudes_gpu(batch, X)

    is_snake_fft, f_peak, A_peak, _ = detect_snakes_gpu(A_t, sr)
    snr_pass = is_snake_fft.cpu().numpy()

    r = torch.linspace(-1.0, 1.0, config.N_CHORDS, device=device)
    def proj(m):
        a = (batch * torch.sin(m * torch.pi * r)).sum(dim=2)
        b = (batch * torch.cos(m * torch.pi * r)).sum(dim=2)
        return (a**2 + b**2).mean(dim=1)

    pA = [proj(m) for m in range(1, N_MODES + 1)]
    A1 = pA[0]; A2 = pA[1]; A3 = pA[2]; A4 = pA[3]

    coh_old = (A1 / (A1 + A2 + 1e-8)).cpu().numpy()
    coh_new = (A1 / (A1 + A2 + A3 + A4 + 1e-8)).cpu().numpy()

    # Fake time axis from sample indices
    dt_ms = 1e3 / sr
    t_ms  = starts * dt_ms

    return {
        "starts":       starts,
        "t_ms":         t_ms,
        "snr_pass":     snr_pass,
        "coh_old":      coh_old,
        "coh_new":      coh_new,
        "coh_gate_old": coh_old >= COHERENCE_THRESHOLD,
        "coh_gate_new": coh_new >= COHERENCE_THRESHOLD,
        "label_old":    snr_pass & (coh_old >= COHERENCE_THRESHOLD),
        "label_new":    snr_pass & (coh_new >= COHERENCE_THRESHOLD),
        "freq":         f_peak.cpu().numpy(),
        "windows_raw":  windows_raw,
    }


def make_grid(windows_raw, labels, titles, border_colors, out_path, page_title,
              sort_key=None, max_tiles=MAX_TILES):
    """
    Draw a grid of window heatmaps.

    windows_raw  : list of (T, 11) arrays
    labels       : list of strings shown below each tile
    titles       : list of strings shown as title in each tile
    border_colors: list of colour strings for tile borders
    """
    if len(windows_raw) == 0:
        print(f"    (no windows to show for: {page_title})")
        return

    # Optionally sort
    if sort_key is not None:
        order = np.argsort(sort_key)
        windows_raw   = [windows_raw[i]   for i in order]
        labels        = [labels[i]        for i in order]
        titles        = [titles[i]        for i in order]
        border_colors = [border_colors[i] for i in order]

    # Trim to max_tiles
    n = min(len(windows_raw), max_tiles)
    windows_raw   = windows_raw[:n]
    labels        = labels[:n]
    titles        = titles[:n]
    border_colors = border_colors[:n]

    n_cols = 10
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.0, n_rows * 2.2),
        facecolor="#0e0e0e",
    )
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    axes_flat = axes.flatten()

    for i in range(n):
        ax  = axes_flat[i]
        win = windows_raw[i]   # (T, 11)
        vmax = np.percentile(np.abs(win), 98) + 1e-6

        ax.imshow(win.T, aspect="auto", origin="lower",
                  cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                  interpolation="nearest")
        ax.set_title(titles[i], fontsize=5.5, color="white", pad=2)
        ax.set_xlabel(labels[i], fontsize=5, color="#aaaaaa", labelpad=1)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

        for sp in ax.spines.values():
            sp.set_edgecolor(border_colors[i])
            sp.set_linewidth(2.5)
        ax.set_facecolor("#1a1a1a")

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # Legend
    patches = [
        mpatches.Patch(color="#44ff88", label="GREEN  = kept by both old + new coherence"),
        mpatches.Patch(color="#ffaa00", label="ORANGE = removed by new coherence (was false positive?)"),
        mpatches.Patch(color="#888888", label="GREY   = non-snake window (for reference)"),
    ]
    fig.legend(handles=patches, loc="lower center", fontsize=8, ncol=3,
               facecolor="#111111", edgecolor="#555555", labelcolor="white",
               bbox_to_anchor=(0.5, 0.0))

    fig.suptitle(page_title, fontsize=11, fontweight="bold", color="white", y=1.002)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(out_path, dpi=100, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    Saved ({n} tiles) → {out_path}")


def inspect_shot(name, time, data_raw, out_dir, sort_by="time"):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n  Computing window labels for {name} …")
    d = compute_window_labels(data_raw)

    N_win    = len(d["starts"])
    dt_ms    = 1e3 / config.TARGET_SAMPLE_RATE
    shot_dur = time[-1] * 1e3

    n_old = d["label_old"].sum()
    n_new = d["label_new"].sum()
    print(f"  Windows: {N_win} total | old snake: {n_old} ({n_old/N_win:.1%}) "
          f"| new snake: {n_new} ({n_new/N_win:.1%})")

    # ── Page 1: all snake windows (old label), colour by kept/removed ─────────
    snake_idx = np.where(d["label_old"])[0]

    wins, labs, titles, colors, sort_vals = [], [], [], [], []
    for i in snake_idx:
        t    = d["t_ms"][i]
        cold = d["coh_old"][i]
        cnew = d["coh_new"][i]
        freq = d["freq"][i]
        kept = d["label_new"][i]

        wins.append(d["windows_raw"][i])
        labs.append(f"t={t:.1f}ms")
        titles.append(f"c_old={cold:.2f}  c_new={cnew:.2f}\n{freq:.0f}Hz")
        colors.append("#44ff88" if kept else "#ffaa00")
        sort_vals.append(cnew if sort_by == "coh" else t)

    sort_arr = np.array(sort_vals) if sort_by != "time" else None

    make_grid(wins, labs, titles, colors,
              os.path.join(out_dir, "windows_all.png"),
              f"{name}  |  ALL snake windows (old label)  "
              f"|  green=kept  orange=removed by coherence fix  "
              f"|  {len(wins)} windows",
              sort_key=sort_arr)

    # ── Page 2: only the borderline (orange) windows ───────────────────────
    border_idx = [i for i in snake_idx if not d["label_new"][i]]
    if border_idx:
        bwins, blabs, btitles, bcolors, bsort = [], [], [], [], []
        for i in border_idx:
            t    = d["t_ms"][i]
            cold = d["coh_old"][i]
            cnew = d["coh_new"][i]
            freq = d["freq"][i]
            bwins.append(d["windows_raw"][i])
            blabs.append(f"t={t:.1f}ms")
            btitles.append(f"c_old={cold:.2f}  c_new={cnew:.2f}\n{freq:.0f}Hz")
            bcolors.append("#ffaa00")
            bsort.append(cnew)

        make_grid(bwins, blabs, btitles, bcolors,
                  os.path.join(out_dir, "windows_borderline.png"),
                  f"{name}  |  BORDERLINE windows — old said snake, new says NO  "
                  f"|  sorted by new coherence (worst first)  "
                  f"|  {len(bwins)} windows",
                  sort_key=np.array(bsort))
    else:
        print(f"    No borderline windows (coherence fix removed nothing)")

    # ── Page 3: sample of NON-snake windows (for visual comparison) ──────────
    nonsnake_idx = np.where(~d["label_old"])[0]
    # Sample evenly across the shot
    if len(nonsnake_idx) > 40:
        step = max(1, len(nonsnake_idx) // 40)
        nonsnake_idx = nonsnake_idx[::step][:40]

    if len(nonsnake_idx) > 0:
        nwins, nlabs, ntitles, ncolors = [], [], [], []
        for i in nonsnake_idx:
            t    = d["t_ms"][i]
            cold = d["coh_old"][i]
            cnew = d["coh_new"][i]
            freq = d["freq"][i]
            nwins.append(d["windows_raw"][i])
            nlabs.append(f"t={t:.1f}ms")
            ntitles.append(f"c_old={cold:.2f}  c_new={cnew:.2f}\n{freq:.0f}Hz")
            ncolors.append("#888888")

        make_grid(nwins, nlabs, ntitles, ncolors,
                  os.path.join(out_dir, "windows_nonsnake.png"),
                  f"{name}  |  NON-snake windows (for comparison)  "
                  f"|  sampled evenly across shot",
                  sort_key=None)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python mark2/inspect_windows.py <shot_name> [coh|time]")
        print("       python mark2/inspect_windows.py fir_1240326024")
        print("       python mark2/inspect_windows.py fir_1240322008 coh")
        sys.exit(1)

    shot_name = sys.argv[1]
    sort_by   = sys.argv[2] if len(sys.argv) > 2 else "time"

    print("Loading shots …")
    shots = load_all_shots(verbose=False)

    if shot_name not in shots:
        print(f"Shot '{shot_name}' not found.")
        print(f"Available: {list(shots.keys())[:8]} …")
        sys.exit(1)

    s       = shots[shot_name]
    out_dir = os.path.join(config.RESULTS_DIR, "mark2", shot_name)

    inspect_shot(shot_name, s["time"], s["data_raw"], out_dir, sort_by=sort_by)

    print(f"\nDone. Check results/mark2/{shot_name}/")
    print(f"  windows_all.png        — all snake windows (green=kept, orange=removed)")
    print(f"  windows_borderline.png — only the removed ones, sorted by coherence")
    print(f"  windows_nonsnake.png   — non-snake windows for comparison")
    print(f"\nWhat to look for in each tile:")
    print(f"  - A SNAKE looks like: vertical striping across chords, alternating + and -")
    print(f"    across the chord axis, repeating at ~1-2 kHz frequency")
    print(f"  - NOT a snake: uniform color across all chords (just density rise/fall),")
    print(f"    random noise, or no repeating pattern")
