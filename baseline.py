"""
baseline.py — Paper-style sinusoidal fitting baseline (Parke 2023).

Algorithm (follows the published MST methodology):
────────────────────────────────────────────────────
1. For each time step, project 11-chord profile onto m=1 sinusoidal mode
   → A(t) = sqrt(a1(t)² + b1(t)²)  (spatial snake amplitude)

2. Bandpass filter A(t) to the snake frequency band [0.5, 2.5] kHz

3. Slide a short fitting window over A(t).  In each window, fit:
       A(t) = A_snake · sin(2π·f·t + φ) + offset
   Accept as snake if:
     • fitted amplitude A_snake ≥ SNAKE_AMP_MIN  (0.02)
     • frequency f ∈ [SNAKE_FREQ_MIN, SNAKE_FREQ_MAX]
     • relative residual < SNAKE_FIT_ERR_MAX  (10%)

4. Merge accepted windows into snake intervals.

Compare with CNN:
    compare_with_cnn() takes the CNN probability timeline and the baseline
    binary timeline and computes agreement metrics + produces a comparison plot.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal, optimize
from typing import Dict, List, Tuple, Optional

import config
from data_utils import load_all_shots, downsample_shot, estimate_sample_rate, normalize_shot

# ── Chord geometry (same as labeling.py) ─────────────────────────────────────
CHORD_R = np.linspace(-1.0, 1.0, config.N_CHORDS)


# ── Step 1: Extract spatial m=1 amplitude A(t) ────────────────────────────────

def extract_mode1_amplitude(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Project each time step's 11-chord profile onto the m=1 sinusoidal mode.

    Parameters
    ----------
    data : (N_t, 11)  raw (not normalised) chord data

    Returns
    -------
    A_t   : (N_t,)  spatial m=1 amplitude at each time step
    phi_t : (N_t,)  spatial m=1 phase at each time step
    """
    sin_basis = np.sin(np.pi * CHORD_R)   # (11,)
    cos_basis = np.cos(np.pi * CHORD_R)   # (11,)

    a = data @ sin_basis    # (N_t,)
    b = data @ cos_basis    # (N_t,)

    A_t   = np.sqrt(a**2 + b**2)
    phi_t = np.arctan2(b, a)
    return A_t, phi_t


# ── Step 2: Bandpass filter ────────────────────────────────────────────────────

def bandpass_amplitude(
    A_t: np.ndarray,
    sample_rate: float,
    f_low:  float = config.SNAKE_FREQ_MIN_HZ,
    f_high: float = config.SNAKE_FREQ_MAX_HZ,
) -> np.ndarray:
    """Bandpass-filter A(t) to the snake frequency band."""
    nyq  = sample_rate / 2.0
    b, a = signal.butter(4, [f_low / nyq, f_high / nyq], btype="band")
    return signal.filtfilt(b, a, A_t)


# ── Step 3: Sliding window sinusoidal fit ─────────────────────────────────────

def _sin_model(t, A, f, phi, offset):
    return A * np.sin(2 * np.pi * f * t + phi) + offset


def fit_snake_window(
    t_win:   np.ndarray,
    A_win:   np.ndarray,
    f_min:   float = config.SNAKE_FREQ_MIN_HZ,
    f_max:   float = config.SNAKE_FREQ_MAX_HZ,
    amp_min: float = config.SNAKE_AMP_MIN,
) -> Tuple[bool, float, float, float, float]:
    """
    Fit A(t) = A_snake·sin(2π·f·t + φ) + offset over one window.

    Returns (is_snake, A_fit, f_fit, phi_fit, rel_residual).
    """
    A0     = (A_win.max() - A_win.min()) / 2.0
    f0     = 1500.0
    off0   = A_win.mean()

    try:
        popt, _ = optimize.curve_fit(
            _sin_model, t_win, A_win,
            p0=[A0, f0, 0.0, off0],
            bounds=(
                [amp_min * 0.1, f_min, -np.pi, -np.inf],
                [A0 * 10 + 1e-6, f_max,  np.pi,  np.inf],
            ),
            maxfev=2000,
        )
        A_fit, f_fit, phi_fit, off_fit = popt
        residual = A_win - _sin_model(t_win, *popt)
        rms_sig  = np.sqrt(np.mean(A_win**2)) + 1e-12
        rel_res  = np.sqrt(np.mean(residual**2)) / rms_sig

        is_snake = (
            A_fit >= amp_min and
            rel_res <= config.SNAKE_FIT_ERR_MAX
        )
        return is_snake, float(A_fit), float(f_fit), float(phi_fit), float(rel_res)
    except (RuntimeError, ValueError):
        return False, 0.0, 0.0, 0.0, 1.0


def detect_baseline(
    time:        np.ndarray,
    data_raw:    np.ndarray,
    sample_rate: float,
    win_ms:      float = 5.0,     # fitting window length [ms]
    stride_ms:   float = 1.0,     # stride [ms]
    amp_threshold: float = None,  # if None, auto from data (p75 of A_filt envelope)
) -> Dict:
    """
    Run the full baseline algorithm on one shot.

    Returns a dict with:
        'snake_mask'  : (N_t,) bool  — True where baseline detects snake
        'A_t'         : (N_t,) spatial amplitude time series
        'A_t_filtered': (N_t,) bandpass-filtered amplitude
        'intervals'   : list of (t_start, t_end) in seconds
        'params'      : list of (A_fit, f_fit) per accepted window
    """
    A_t, _ = extract_mode1_amplitude(data_raw)
    A_filt = bandpass_amplitude(A_t, sample_rate)

    # Auto amplitude threshold: 50th percentile of the filtered envelope
    # This adapts to each shot's own noise floor rather than using paper units
    if amp_threshold is None:
        amp_threshold = max(float(np.percentile(np.abs(A_filt), 50)), 0.001)

    win_samples    = max(8, int(win_ms    * 1e-3 * sample_rate))
    stride_samples = max(1, int(stride_ms * 1e-3 * sample_rate))

    N_t        = len(time)
    snake_mask = np.zeros(N_t, dtype=bool)
    params_out = []

    for start in range(0, N_t - win_samples + 1, stride_samples):
        end   = start + win_samples
        t_win = time[start:end] - time[start]   # relative time: always starts at 0
        A_win = A_filt[start:end]

        is_snake, A_fit, f_fit, phi_fit, rel_res = fit_snake_window(
            t_win, A_win, amp_min=amp_threshold
        )
        if is_snake:
            snake_mask[start:end] = True
            params_out.append((float(time[start]), A_fit, f_fit))

    # Extract contiguous intervals
    intervals = []
    in_snake  = False
    t_start   = 0.0
    for i, s in enumerate(snake_mask):
        if s and not in_snake:
            t_start  = time[i]
            in_snake = True
        elif not s and in_snake:
            intervals.append((t_start, time[i]))
            in_snake = False
    if in_snake:
        intervals.append((t_start, time[-1]))

    return {
        "snake_mask":   snake_mask,
        "A_t":          A_t,
        "A_t_filtered": A_filt,
        "intervals":    intervals,
        "params":       params_out,
    }


# ── Comparison with CNN ───────────────────────────────────────────────────────

def compare_with_cnn(
    shot_name:       str,
    time:            np.ndarray,
    baseline_mask:   np.ndarray,          # (N_t,) bool
    cnn_prob:        np.ndarray,          # (N_t,) float [0,1]
    A_t:             np.ndarray,          # (N_t,) raw spatial amplitude
    A_t_filt:        np.ndarray,          # (N_t,) filtered
    cnn_threshold:   float = 0.5,
    save_path:       Optional[str] = None,
) -> Dict:
    """
    Plot and compute agreement metrics between baseline and CNN.
    Treats baseline as the reference and CNN as the system under test.
    """
    cnn_mask = cnn_prob >= cnn_threshold
    t_ms     = time * 1e3

    # Agreement metrics
    both    = (baseline_mask & cnn_mask).sum()
    base_n  = baseline_mask.sum()
    cnn_n   = cnn_mask.sum()
    agree   = (baseline_mask == cnn_mask).mean()
    prec    = both / (cnn_n   + 1e-8)
    rec     = both / (base_n  + 1e-8)
    f1      = 2 * prec * rec / (prec + rec + 1e-8)

    metrics = {
        "agreement":    float(agree),
        "precision":    float(prec),
        "recall":       float(rec),
        "f1":           float(f1),
        "base_frac":    float(base_n / len(time)),
        "cnn_frac":     float(cnn_n  / len(time)),
    }

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    # Spatial amplitude
    axes[0].plot(t_ms, A_t,      lw=0.7, alpha=0.5, color="steelblue", label="A(t) raw")
    axes[0].plot(t_ms, A_t_filt, lw=1.2, color="navy", label="A(t) bandpass")
    axes[0].axhline(config.SNAKE_AMP_MIN, color="red", ls="--", lw=0.8, label="threshold")
    axes[0].set_ylabel("Spatial m=1 amplitude")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_title(f"Baseline vs CNN — {shot_name}  "
                      f"(F1={f1:.3f}, agree={agree:.1%})")

    # Baseline detection
    axes[1].fill_between(t_ms, 0, baseline_mask.astype(float),
                         color="darkorange", alpha=0.6, label="Baseline (paper algo)")
    axes[1].set_ylim(-0.05, 1.35)
    axes[1].set_ylabel("Snake detected")
    axes[1].legend(fontsize=8)

    # CNN probability
    axes[2].fill_between(t_ms, 0, cnn_prob, color="tomato", alpha=0.5, label="CNN P(snake)")
    axes[2].plot(t_ms, cnn_prob, color="crimson", lw=1.0)
    axes[2].axhline(cnn_threshold, color="k", ls="--", lw=0.8,
                    label=f"threshold={cnn_threshold}")
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("P(snake) — CNN")
    axes[2].set_xlabel("Time [ms]")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Comparison plot saved: {save_path}")
    plt.close()

    return metrics


# ── Diagnostic: what does A(t) look like? ────────────────────────────────────

def diagnose_amplitude(shots: Dict, n_shots: int = 5) -> None:
    """
    Print A(t) statistics across shots so we can set a sensible threshold.
    The paper's 0.02 m is in radial-position units; our data is in a.u.
    """
    print("\n── A(t) amplitude diagnostics (raw chord data units) ────────────")
    print(f"{'Shot':<25} {'A_mean':>8} {'A_p50':>8} {'A_p90':>8} {'A_p99':>8} {'A_max':>8}")
    print("─" * 65)
    for name, s in list(shots.items())[:n_shots]:
        A_t, _ = extract_mode1_amplitude(s["data_raw"])
        A_filt = bandpass_amplitude(A_t, s["sample_rate"])
        A_ac   = np.abs(A_filt - A_filt.mean())
        print(f"{name:<25} "
              f"{A_t.mean():>8.4f} "
              f"{np.percentile(A_t, 50):>8.4f} "
              f"{np.percentile(A_t, 90):>8.4f} "
              f"{np.percentile(A_t, 99):>8.4f} "
              f"{A_t.max():>8.4f}")
    print()
    print("Filtered AC component (what the sinusoidal fit sees):")
    print(f"{'Shot':<25} {'AC_p50':>8} {'AC_p90':>8} {'AC_p99':>8} {'AC_max':>8}")
    print("─" * 55)
    for name, s in list(shots.items())[:n_shots]:
        A_t, _  = extract_mode1_amplitude(s["data_raw"])
        A_filt  = bandpass_amplitude(A_t, s["sample_rate"])
        A_ac    = np.abs(A_filt)
        print(f"{name:<25} "
              f"{np.percentile(A_ac, 50):>8.5f} "
              f"{np.percentile(A_ac, 90):>8.5f} "
              f"{np.percentile(A_ac, 99):>8.5f} "
              f"{A_ac.max():>8.5f}")


# ── Run baseline on all shots ─────────────────────────────────────────────────

def run_baseline_all(
    shots:       Dict,
    results_dir: str = config.RESULTS_DIR,
    verbose:     bool = True,
) -> Dict[str, Dict]:
    """
    Run baseline detection on every shot and return results dict.
    """
    os.makedirs(results_dir, exist_ok=True)
    all_results = {}

    for name, s in shots.items():
        if verbose:
            print(f"  Baseline: {name} …", end=" ")
        result = detect_baseline(s["time"], s["data_raw"], s["sample_rate"])
        all_results[name] = result
        n_int = len(result["intervals"])
        dur   = sum(e - st for st, e in result["intervals"]) * 1e3
        if verbose:
            print(f"{n_int} snake interval(s), total {dur:.1f} ms")

    return all_results


# ── CLI entry point ────────────────────────────────────────────────────────────

def cnn_prob_timeline(
    model,
    shot: dict,
    device_str: str = config.DEVICE,
    window_size: int = config.WINDOW_SAMPLES,
    stride: int      = config.STRIDE_SAMPLES,
) -> np.ndarray:
    """Run sliding-window CNN inference and return per-sample probability array."""
    import torch
    from data_utils import extract_windows, normalize_shot

    device    = torch.device(device_str)
    data_norm = normalize_shot(shot["data_raw"])
    windows, starts = extract_windows(data_norm, window_size, stride)

    X = torch.from_numpy(windows).float().unsqueeze(1).to(device)
    model.eval()
    with torch.no_grad():
        logit, _ = model(X)
        probs = torch.sigmoid(logit.squeeze(-1)).cpu().numpy()

    time      = shot["time"]
    prob_tl   = np.zeros(len(time))
    count     = np.zeros(len(time))
    for i, s in enumerate(starts):
        prob_tl[s:s + window_size] += probs[i]
        count[s:s + window_size]   += 1
    valid = count > 0
    prob_tl[valid] /= count[valid]
    return prob_tl


if __name__ == "__main__":
    import torch
    from model import SnakeCNN

    print("Loading shots …")
    shots = load_all_shots(verbose=False)

    # Step 1: diagnose amplitude scale
    diagnose_amplitude(shots, n_shots=5)

    print("\nRunning baseline on all shots …")
    results = run_baseline_all(shots)

    total_shots   = len(results)
    shots_w_snake = sum(1 for r in results.values() if r["intervals"])
    print(f"\n{shots_w_snake}/{total_shots} shots have at least one snake interval.")

    # Step 2: load trained CNN
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print("No trained model found — skipping CNN comparison.")
    else:
        print(f"\nLoading CNN from {ckpt_path} …")
        device = torch.device(config.DEVICE)
        model  = SnakeCNN().to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])

        # Step 3: compute CNN probability timelines for all shots once
        print("\nRunning CNN inference on all shots …")
        all_cnn_probs = {}
        for name, s in shots.items():
            all_cnn_probs[name] = cnn_prob_timeline(model, s)

        # Step 4: threshold sweep — find precision/recall vs threshold
        # Only meaningful for shots where baseline found at least one snake interval
        shots_with_baseline = {n: r for n, r in results.items() if r["intervals"]}
        if shots_with_baseline:
            print("\n── Threshold sweep (baseline shots only) ────────────────────────")
            print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>8} {'CNN frac':>10}")
            thresholds = np.arange(0.30, 0.95, 0.05)
            best_thresh, best_f1 = 0.5, 0.0
            for thr in thresholds:
                precs, recs, f1s = [], [], []
                for name, r in shots_with_baseline.items():
                    bm   = r["snake_mask"]
                    cprob = all_cnn_probs[name]
                    cm   = cprob >= thr
                    both = (bm & cm).sum()
                    prec = both / (cm.sum() + 1e-8)
                    rec  = both / (bm.sum() + 1e-8)
                    f1   = 2 * prec * rec / (prec + rec + 1e-8)
                    precs.append(prec); recs.append(rec); f1s.append(f1)
                mp, mr, mf = np.mean(precs), np.mean(recs), np.mean(f1s)
                # also compute mean CNN detection fraction across ALL shots
                cnn_frac = np.mean([
                    (all_cnn_probs[n] >= thr).mean() for n in shots
                ])
                marker = " ◄ best" if mf > best_f1 else ""
                print(f"{thr:>10.2f} {mp:>10.3f} {mr:>10.3f} {mf:>8.3f} {cnn_frac:>10.1%}{marker}")
                if mf > best_f1:
                    best_f1, best_thresh = mf, thr
            print(f"\n  Recommended threshold: {best_thresh:.2f}  (best mean F1={best_f1:.3f} on baseline shots)")
        else:
            best_thresh = 0.5

        # Step 5: generate comparison plots for ALL shots using best threshold
        print(f"\nGenerating baseline vs CNN comparison plots (threshold={best_thresh:.2f}) …")
        all_metrics = {}
        for name, s in shots.items():
            baseline_res = results[name]
            cnn_prob     = all_cnn_probs[name]
            save_path    = os.path.join(config.RESULTS_DIR, f"compare_{name}.png")

            metrics = compare_with_cnn(
                shot_name     = name,
                time          = s["time"],
                baseline_mask = baseline_res["snake_mask"],
                cnn_prob      = cnn_prob,
                A_t           = baseline_res["A_t"],
                A_t_filt      = baseline_res["A_t_filtered"],
                cnn_threshold = best_thresh,
                save_path     = save_path,
            )
            all_metrics[name] = metrics

        # Summary table
        print(f"\n{'Shot':<25} {'Agreement':>10} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        print("─" * 67)
        for name, m in all_metrics.items():
            print(f"{name:<25} {m['agreement']:>10.1%} {m['precision']:>10.3f} "
                  f"{m['recall']:>10.3f} {m['f1']:>8.3f}")
        print(f"\nComparison plots saved to {config.RESULTS_DIR}/")
