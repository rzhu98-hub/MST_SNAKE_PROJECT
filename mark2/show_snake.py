"""
mark2/show_snake.py — High-resolution shot viewer with v2 snake windows overlaid.

Shows:
  Panel 1 (top): Full shot heatmap with snake windows highlighted as coloured bands.
  Panel 2 (bottom): Each snake window as a large individual tile so you can see
                    the vertical-striping pattern with your own eyes.

Usage:
    python mark2/show_snake.py                        # auto-picks best shot
    python mark2/show_snake.py fir_1240326024         # specific shot
    python mark2/show_snake.py fir_1240326024 coh     # sort tiles by coherence

Output:  results/mark2/<shot_name>/show_snake.png
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator
import torch

# Add parent dir so we can import project modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_utils import load_all_shots, normalize_shot, extract_windows
from mark2.labeling_v2 import label_all_windows_v2

TILE_COLS = 4   # columns in the window gallery


# ── helpers ──────────────────────────────────────────────────────────────────

def label_shot(data_norm, data_raw):
    """Run v2 labeler on a single shot and return per-window results."""
    wins_norm, starts = extract_windows(data_norm, config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
    wins_raw,  _      = extract_windows(data_raw,  config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)

    labels, params = label_all_windows_v2(
        wins_norm.astype(np.float32),
        wins_raw.astype(np.float32),
        device_str=config.DEVICE,
        verbose=False,
    )
    return wins_norm, wins_raw, starts, labels, params


def pick_best_shot(shots):
    """Return the shot name with the most v2-labeled snake windows."""
    best_name, best_count = None, -1
    for name, s in shots.items():
        data_norm = normalize_shot(s["data_raw"])
        _, _, _, labels, _ = label_shot(data_norm, s["data_raw"])
        n = int(labels.sum())
        print(f"  {name}: {n} snake windows")
        if n > best_count:
            best_count, best_name = n, name
    return best_name


# ── main plot ─────────────────────────────────────────────────────────────────

def show_snake(shot_name, shot, sort_by="time", out_dir=None):
    sr        = config.TARGET_SAMPLE_RATE
    data_raw  = shot["data_raw"]          # (T, 11)  raw
    time_ms   = shot["time"] * 1e3        # (T,)     ms
    data_norm = normalize_shot(data_raw)

    print(f"  Labeling windows for {shot_name} …")
    wins_norm, wins_raw, starts, labels, params = label_shot(data_norm, data_raw)

    snake_idx = np.where(labels == 1)[0]
    n_snake   = len(snake_idx)
    print(f"  {len(starts)} windows total | {n_snake} snake windows")

    if n_snake == 0:
        print("  No snake windows found — nothing to plot.")
        return

    # ── sort tiles ────────────────────────────────────────────────────────────
    coh_vals  = params[snake_idx, 4]   # coherence_score column
    freq_vals = params[snake_idx, 1]   # f_Hz column
    t_vals    = starts[snake_idx] / sr * 1e3

    if sort_by == "coh":
        order = np.argsort(-coh_vals)   # highest coherence first
    elif sort_by == "freq":
        order = np.argsort(freq_vals)
    else:
        order = np.argsort(t_vals)      # chronological

    snake_idx = snake_idx[order]
    coh_vals  = coh_vals[order]
    freq_vals = freq_vals[order]
    t_vals    = t_vals[order]

    # ── figure layout ─────────────────────────────────────────────────────────
    n_tiles    = n_snake
    n_rows_gal = max(1, (n_tiles + TILE_COLS - 1) // TILE_COLS)

    ZOOM_SAMPLES = 40   # ~2ms at 20kHz — enough to see 4-5 cycles at 2kHz

    # Three panels: heatmap | full tiles | zoomed tiles
    hmap_h  = 6
    tile_h  = 5.0
    zoom_h  = 3.5
    fig_h   = hmap_h + n_rows_gal * (tile_h + zoom_h) + 1.5
    fig_w   = max(22, TILE_COLS * 4.5)

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#0d0d0d")
    gs  = fig.add_gridspec(
        3, 1,
        height_ratios=[hmap_h, n_rows_gal * tile_h, n_rows_gal * zoom_h],
        hspace=0.40,
        top=0.96, bottom=0.03, left=0.06, right=0.98,
    )

    # ── Panel 1: full shot heatmap + snake bands ──────────────────────────────
    ax_hmap = fig.add_subplot(gs[0])

    vmax = np.percentile(np.abs(data_norm), 99) + 1e-6
    ax_hmap.imshow(
        data_norm.T,
        aspect="auto",
        extent=[time_ms[0], time_ms[-1], -0.5, config.N_CHORDS - 0.5],
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax, vmax=vmax,
        interpolation="bilinear",
    )
    ax_hmap.set_facecolor("#0d0d0d")

    # Chord labels
    ax_hmap.set_yticks(range(config.N_CHORDS))
    ax_hmap.set_yticklabels([f"C{c}" for c in range(config.N_CHORDS)],
                             fontsize=7, color="#cccccc")
    ax_hmap.set_xlabel("Time [ms]", color="#cccccc", fontsize=10)
    ax_hmap.set_ylabel("Chord",     color="#cccccc", fontsize=10)
    ax_hmap.tick_params(colors="#999999")
    for sp in ax_hmap.spines.values():
        sp.set_edgecolor("#444444")

    # Overlay coloured rectangles for each snake window
    win_dur_ms = config.WINDOW_SAMPLES / sr * 1e3
    cmap_coh   = plt.cm.cool      # cyan (low) → magenta (high): both pop on dark bg

    for rank, (idx, coh, freq, t) in enumerate(
            zip(snake_idx, coh_vals, freq_vals, t_vals)):
        colour = cmap_coh(np.clip((coh - 0.3) / 0.5, 0, 1))
        rect   = mpatches.FancyBboxPatch(
            (t, -0.5), win_dur_ms, config.N_CHORDS,
            boxstyle="square,pad=0",
            linewidth=1.2,
            edgecolor=colour,
            facecolor=(*colour[:3], 0.18),   # semi-transparent fill
            zorder=5,
        )
        ax_hmap.add_patch(rect)
        # Number label at top of rectangle
        ax_hmap.text(
            t + win_dur_ms * 0.5, config.N_CHORDS - 0.7,
            f"{rank+1}", color="white", fontsize=5.5,
            ha="center", va="top", zorder=6,
            bbox=dict(fc="#00000080", ec="none", pad=0.5),
        )

    # Colourbar for coherence
    sm = plt.cm.ScalarMappable(cmap=cmap_coh,
                                norm=plt.Normalize(vmin=0.3, vmax=0.8))
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax_hmap, pad=0.01, fraction=0.012)
    cb.set_label("coherence A₁/ΣAₘ  [cyan=low → magenta=high]", color="#cccccc", fontsize=8)
    cb.ax.yaxis.set_tick_params(color="#999999")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#cccccc", fontsize=7)

    ax_hmap.set_title(
        f"{shot_name}  |  {n_snake} v2-labeled snake windows  "
        f"|  rectangles coloured by coherence (plasma cmap: low→high)  "
        f"|  numbers match tiles below",
        color="white", fontsize=10, pad=6,
    )

    # ── Panel 2: individual window tiles ─────────────────────────────────────
    inner_gs = gs[1].subgridspec(
        n_rows_gal, TILE_COLS,
        hspace=0.55, wspace=0.12,
    )

    for rank in range(n_tiles):
        row_i = rank // TILE_COLS
        col_i = rank  % TILE_COLS
        ax    = fig.add_subplot(inner_gs[row_i, col_i])

        idx  = snake_idx[rank]
        win  = wins_raw[idx]                   # (256, 11) raw
        coh  = coh_vals[rank]
        freq = freq_vals[rank]
        t    = t_vals[rank]

        vmax_tile = np.percentile(np.abs(win), 99) + 1e-6
        ax.imshow(
            win.T,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax_tile, vmax=vmax_tile,
            interpolation="nearest",
        )

        # Chord axis ticks every 2
        ax.set_yticks([0, 2, 4, 6, 8, 10])
        ax.set_yticklabels(["C0","C2","C4","C6","C8","C10"],
                            fontsize=4, color="#aaaaaa")
        ax.tick_params(bottom=False, labelbottom=False,
                       left=True,   labelleft=True, length=2, width=0.5)

        # Colour border by coherence
        border_col = cmap_coh(np.clip((coh - 0.3) / 0.5, 0, 1))
        for sp in ax.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(2.0)
        ax.set_facecolor("#1a1a1a")

        ax.set_title(f"#{rank+1}  t={t:.1f}ms\n{freq:.0f}Hz  coh={coh:.2f}",
                     fontsize=5.5, color="white", pad=2)

    # Hide unused full-tile axes
    for rank in range(n_tiles, n_rows_gal * TILE_COLS):
        row_i = rank // TILE_COLS
        col_i = rank  % TILE_COLS
        fig.add_subplot(inner_gs[row_i, col_i]).set_visible(False)

    # ── Panel 3: zoomed insets (centre 40 samples ≈ 2ms) ─────────────────────
    # At 2 kHz you get ~4 full oscillation cycles in 2ms — individual
    # red/blue flips per chord become clearly visible at this zoom.
    zoom_gs = gs[2].subgridspec(
        n_rows_gal, TILE_COLS,
        hspace=0.55, wspace=0.12,
    )

    # Section label
    fig.text(0.01, gs[2].get_position(fig).y1 + 0.005,
             f"ZOOMED  (centre {ZOOM_SAMPLES} samples = {ZOOM_SAMPLES/sr*1e3:.1f} ms)  "
             "— individual oscillation cycles visible",
             color="#aaaaaa", fontsize=8, va="bottom")

    mid = config.WINDOW_SAMPLES // 2
    z0  = mid - ZOOM_SAMPLES // 2
    z1  = z0 + ZOOM_SAMPLES

    for rank in range(n_tiles):
        row_i = rank // TILE_COLS
        col_i = rank  % TILE_COLS
        ax    = fig.add_subplot(zoom_gs[row_i, col_i])

        idx  = snake_idx[rank]
        win  = wins_raw[idx][z0:z1, :]   # (40, 11)
        coh  = coh_vals[rank]
        freq = freq_vals[rank]
        t    = t_vals[rank]

        vmax_z = np.percentile(np.abs(win), 99) + 1e-6
        ax.imshow(
            win.T,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax_z, vmax=vmax_z,
            interpolation="nearest",
        )

        # Time axis in ms relative to window centre
        dt = 1e3 / sr
        xticks = [0, ZOOM_SAMPLES // 4, ZOOM_SAMPLES // 2,
                  3 * ZOOM_SAMPLES // 4, ZOOM_SAMPLES - 1]
        xlabels = [f"{(x - ZOOM_SAMPLES//2)*dt:.1f}" for x in xticks]
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=4, color="#aaaaaa")
        ax.set_xlabel("ms (centred)", fontsize=4, color="#666666", labelpad=1)

        ax.set_yticks([0, 2, 4, 6, 8, 10])
        ax.set_yticklabels(["C0","C2","C4","C6","C8","C10"],
                            fontsize=4, color="#aaaaaa")
        ax.tick_params(length=2, width=0.5)

        border_col = cmap_coh(np.clip((coh - 0.3) / 0.5, 0, 1))
        for sp in ax.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(2.0)
        ax.set_facecolor("#1a1a1a")

        # Expected cycle width in pixels at this freq
        cycle_px = sr / freq / 1.0   # samples per cycle
        ax.set_title(f"#{rank+1}  {freq:.0f}Hz → ~{cycle_px:.0f}px/cycle",
                     fontsize=5.5, color="white", pad=2)

    for rank in range(n_tiles, n_rows_gal * TILE_COLS):
        row_i = rank // TILE_COLS
        col_i = rank  % TILE_COLS
        fig.add_subplot(zoom_gs[row_i, col_i]).set_visible(False)

    # ── save ──────────────────────────────────────────────────────────────────
    if out_dir is None:
        out_dir = os.path.join(config.RESULTS_DIR, "mark2", shot_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "show_snake.png")

    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Saved → {out_path}")
    return out_path


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sort_by = "time"
    if len(sys.argv) >= 3:
        sort_by = sys.argv[2]

    print("Loading shots …")
    shots = load_all_shots(verbose=False)

    if len(sys.argv) >= 2:
        shot_name = sys.argv[1]
        if shot_name not in shots:
            print(f"Shot '{shot_name}' not found.")
            print(f"Available: {list(shots.keys())[:8]} …")
            sys.exit(1)
    else:
        print("No shot specified — scanning all shots for the richest one …")
        shot_name = pick_best_shot(shots)
        print(f"\nAuto-selected: {shot_name}")

    show_snake(shot_name, shots[shot_name], sort_by=sort_by)
    print("\nWhat to look for in each numbered tile:")
    print("  SNAKE: red & blue vertical stripes across central chords (C3-C7),")
    print("         alternating left-right, repeating rhythmically ~10-20 times")
    print("         across the 256-sample window. The pattern shifts phase chord-to-chord.")
    print("  NOT A SNAKE: uniform colour (bulk density change), random speckle (noise),")
    print("               or only edge chords active (not an m=1 mode).")
