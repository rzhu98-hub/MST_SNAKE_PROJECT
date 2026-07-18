"""
mark2/labeling_v2.py — Improved pseudo-label generation.

Three fixes over the original labeling.py:

  Fix 1 — Coherence denominator
    Old: A1² / (A1² + A2²)
    New: A1² / (A1² + A2² + A3² + A4²)
    Why: old formula ignores higher modes. If m=3 turbulence is strong, A1
         can dominate A2 alone while still being overwhelmed by A3+A4 together.

  Fix 2 — Frequency detection
    Old: FFT of A(t) = |z(t)| = sqrt(a1²+b1²)
    New: FFT of z(t) = a1(t) + i·b1(t)  (the complex projection)
    Why: for a pure rotating snake, a1(t)=A·cos(ωt) and b1(t)=A·sin(ωt),
         so A(t)=sqrt(a1²+b1²) = constant — no frequency peak at all.
         z(t) = A·e^(iωt) rotates at the snake frequency, so FFT(z) has
         a single sharp peak at f=ω/(2π). This gives the correct rotation
         frequency instead of detecting slow amplitude modulations.

  Fix 3 — Plasma stability gate
    Old: none — plasma startup/shutdown transitions were labeled as snakes
    New: compare mean |chord| in the first eighth vs last eighth of the window.
         If density drops by more than PLASMA_STABILITY_MIN (default 0.4),
         the window spans a plasma transition and is rejected.
    Why: as seen in fir_1240326022 at t=41-44ms, the plasma ramp-down creates
         a slow amplitude decay that the old labeler mistook for a 547Hz snake.
         Using eighths (instead of quarters) catches windows where the plasma
         only starts to drop in the final ~1-2ms of the window.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pickle
from typing import Tuple, List
import config

# ── Chord geometry ─────────────────────────────────────────────────────────────
CHORD_R = torch.tensor(np.linspace(-1.0, 1.0, config.N_CHORDS), dtype=torch.float32)

N_MODES_COH = 4   # number of modes in coherence denominator (fix 1)

# Plasma stability: ratio of last-eighth to first-eighth mean density.
# Using eighths (32 samples at each end of the 256-sample window) makes
# the gate sensitive to plasma turnoffs that only appear in the final ~1ms.
# 0.4 means: if density at the end of the window is less than 40% of what
# it was at the start, the window spans a plasma transition → reject.


def _complex_projections(
    windows: torch.Tensor,   # (N, T, 11)
    device: torch.device,
) -> torch.Tensor:
    """
    Compute z(t) = a1(t) + i·b1(t) for each window.

    a1(t) = sum_i  data(t,i) · sin(π·r_i)   ← sine projection onto m=1
    b1(t) = sum_i  data(t,i) · cos(π·r_i)   ← cosine projection onto m=1

    Returns z : (N, T) complex float32
    """
    r  = torch.linspace(-1.0, 1.0, config.N_CHORDS, device=device)
    s1 = torch.sin(torch.pi * r)   # (11,)
    c1 = torch.cos(torch.pi * r)   # (11,)

    a1 = windows @ s1   # (N, T)
    b1 = windows @ c1   # (N, T)

    return torch.complex(a1, b1)   # (N, T) complex


def detect_snakes_v2(
    windows_norm: torch.Tensor,    # (N, T, 11) z-scored, on device
    windows_raw:  torch.Tensor,    # (N, T, 11) raw, on device
    sample_rate:  float,
    freq_min:     float = config.SNAKE_FREQ_MIN_HZ,
    freq_max:     float = config.SNAKE_FREQ_MAX_HZ,
    amp_threshold: float = config.SNAKE_AMP_MIN,
    band_snr:      float = config.SNAKE_BAND_SNR,
    coh_min:       float = config.SNAKE_COHERENCE_MIN,
    stability_min: float = config.PLASMA_STABILITY_MIN,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """
    Run all gates on a batch of windows.

    Returns
    -------
    is_snake   : (N,) bool   — final label (all gates passed)
    f_peak     : (N,) float  — rotation frequency [Hz]  (fix 2)
    A_peak     : (N,) float  — peak amplitude in band
    coherence  : (N,) float  — 4-mode coherence score   (fix 1)
    snr        : (N,) float  — band SNR
    stable     : (N,) bool   — plasma stability gate     (fix 3)
    """
    N, T, C = windows_norm.shape
    device   = windows_norm.device

    # ── Fix 2: frequency via complex z(t) FFT ────────────────────────────────
    z   = _complex_projections(windows_norm, device)   # (N, T) complex

    # Remove DC (mean of real and imaginary parts separately)
    z   = z - z.mean(dim=1, keepdim=True)

    # Complex FFT — peaks at positive frequencies = counter-clockwise rotation
    spec  = torch.fft.fft(z, dim=1)                   # (N, T) complex
    freqs = torch.fft.fftfreq(T, d=1.0 / sample_rate).to(device)  # (T,)

    # Look at positive-frequency half (rotation direction)
    pos_band = (freqs > 0) & (freqs >= freq_min) & (freqs <= freq_max)
    # Also check negative frequencies (opposite rotation direction)
    neg_band = (freqs < 0) & (freqs.abs() >= freq_min) & (freqs.abs() <= freq_max)

    amp_full = spec.abs() / T   # (N, T) — normalised amplitude spectrum

    zeros = torch.zeros(N, device=device)

    if pos_band.any():
        band_pos = amp_full[:, pos_band]                  # (N, B+)
        peak_pos_val, peak_pos_idx = band_pos.max(dim=1)
        f_pos  = freqs[pos_band][peak_pos_idx]
        snr_pos_median = band_pos.median(dim=1).values.clamp(min=1e-10)
        snr_pos = peak_pos_val / snr_pos_median
    else:
        peak_pos_val = zeros.clone()
        f_pos        = zeros.clone()
        snr_pos      = zeros.clone()

    if neg_band.any():
        band_neg = amp_full[:, neg_band]
        peak_neg_val, peak_neg_idx = band_neg.max(dim=1)
        f_neg  = freqs[neg_band][peak_neg_idx]
        snr_neg_median = band_neg.median(dim=1).values.clamp(min=1e-10)
        snr_neg = peak_neg_val / snr_neg_median
    else:
        peak_neg_val = zeros.clone()
        f_neg        = zeros.clone()
        snr_neg      = zeros.clone()

    # Take whichever rotation direction has stronger peak
    use_pos  = peak_pos_val >= peak_neg_val
    A_peak   = torch.where(use_pos, peak_pos_val, peak_neg_val)
    f_peak   = torch.where(use_pos, f_pos.abs(), f_neg.abs())   # always positive Hz
    snr      = torch.where(use_pos, snr_pos, snr_neg)

    # Amplitude + SNR gate
    amp_pass = A_peak >= amp_threshold
    snr_pass = snr    >= band_snr
    freq_snr_pass = amp_pass & snr_pass

    # ── Fix 1: coherence with 4 modes ────────────────────────────────────────
    r = torch.linspace(-1.0, 1.0, config.N_CHORDS, device=device)

    def mode_power(m):
        a = (windows_norm * torch.sin(m * torch.pi * r)).sum(dim=2)  # (N, T)
        b = (windows_norm * torch.cos(m * torch.pi * r)).sum(dim=2)
        return (a**2 + b**2).mean(dim=1)   # (N,) — mean power over time

    Am_sq = [mode_power(m) for m in range(1, N_MODES_COH + 1)]
    A1_sq = Am_sq[0]
    denom = sum(Am_sq) + 1e-8
    coherence = A1_sq / denom
    coh_pass  = coherence >= coh_min

    # ── Fix 3: plasma stability gate ─────────────────────────────────────────
    # Use raw data so normalization doesn't mask density transitions.
    # Compare first and last eighth of window (32 samples each at 256-sample window)
    # to catch plasma turnoffs that only appear in the final ~1ms.
    eighth = max(1, T // 8)
    density_start = windows_raw[:, :eighth, :].abs().mean(dim=(1, 2))      # (N,)
    density_end   = windows_raw[:, -eighth:, :].abs().mean(dim=(1, 2))     # (N,)

    # Ratio: end/start — low ratio = plasma shutting down
    # Also check start/end — high ratio = plasma starting up (less common issue)
    ratio_down = density_end   / (density_start + 1e-8)
    ratio_up   = density_start / (density_end   + 1e-8)

    # Reject if either direction shows >stability_min drop
    stable = (ratio_down >= stability_min) & (ratio_up >= stability_min)

    # ── Combine all gates ─────────────────────────────────────────────────────
    is_snake = freq_snr_pass & coh_pass & stable

    return is_snake, f_peak, A_peak, coherence, snr, stable


def label_all_windows_v2(
    windows:      np.ndarray,    # (N, T, 11) normalised float32
    windows_raw:  np.ndarray,    # (N, T, 11) raw float32
    device_str:   str = config.DEVICE,
    batch_size:   int = 4096,
    verbose:      bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    GPU-batched labeling using all three fixes.

    Parameters
    ----------
    windows     : z-scored windows from normalize_shot()
    windows_raw : raw (un-normalised) windows for plasma stability gate

    Returns
    -------
    labels : (N,) int32   — 1=snake, 0=not snake
    params : (N, 5) float32 — [A, f_Hz, phi, width, coherence] regression targets
    """
    device = torch.device(device_str)
    N      = len(windows)
    labels = np.zeros(N, dtype=np.int32)
    params = np.zeros((N, config.REGRESSION_DIM), dtype=np.float32)

    sr = config.TARGET_SAMPLE_RATE

    if verbose:
        print(f"  Labeling {N:,} windows on {device} (batch={batch_size})")
        print(f"  Gates: amp>={config.SNAKE_AMP_MIN}, "
              f"SNR>={config.SNAKE_BAND_SNR}×, "
              f"coherence(4-mode)>={config.SNAKE_COHERENCE_MIN}, "
              f"stability>={config.PLASMA_STABILITY_MIN}")
        print(f"  Frequency: complex z(t)=a1+ib1 FFT  [fix 2]")

    gate_counts = {"amp+snr": 0, "coh": 0, "stable": 0, "all": 0}

    for start in range(0, N, batch_size):
        end        = min(start + batch_size, N)
        batch_norm = torch.from_numpy(windows[start:end]).to(device)
        batch_raw  = torch.from_numpy(windows_raw[start:end]).to(device)

        is_snake, f_peak, A_peak, coherence, snr, stable = detect_snakes_v2(
            batch_norm, batch_raw, sr,
            coh_min=config.SNAKE_COHERENCE_MIN,   # read live, not captured default
            stability_min=config.PLASMA_STABILITY_MIN,
        )

        # Spatial width: std across chords averaged over time
        chord_std = batch_norm.std(dim=2)
        max_std   = chord_std.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        width     = (chord_std / max_std).mean(dim=1)

        # Phase from z at the peak frequency (keep for regression target)
        z     = _complex_projections(batch_norm, device)
        z     = z - z.mean(dim=1, keepdim=True)
        spec  = torch.fft.fft(z, dim=1)
        freqs = torch.fft.fftfreq(z.shape[1], d=1.0 / sr).to(device)
        # Per-window phase at the dominant signed-frequency FFT bin.  argmax on
        # spec[:, band] returns an index *within the compressed band*, so map it
        # back through band_bins before indexing the full spectrum.
        band = (freqs.abs() >= config.SNAKE_FREQ_MIN_HZ) & \
               (freqs.abs() <= config.SNAKE_FREQ_MAX_HZ) & (freqs != 0)
        if band.any():
            band_bins = torch.nonzero(band, as_tuple=False).squeeze(1)
            peak_in_band = spec[:, band_bins].abs().argmax(dim=1)
            peak_k = band_bins[peak_in_band]
            batch_idx = torch.arange(end - start, device=device)
            phi_peak = torch.angle(spec[batch_idx, peak_k])
        else:
            phi_peak = torch.zeros(end - start, device=device)

        p = torch.stack([A_peak, f_peak, phi_peak, width, coherence], dim=1)

        labels[start:end] = is_snake.cpu().numpy().astype(np.int32)
        params[start:end] = p.cpu().numpy()
        params[start:end] *= is_snake.cpu().numpy()[:, None]

        # Gate audit
        B = end - start
        amp_snr_pass = ((A_peak >= config.SNAKE_AMP_MIN) & (snr >= config.SNAKE_BAND_SNR))
        gate_counts["amp+snr"] += int(amp_snr_pass.sum())
        gate_counts["coh"]     += int((amp_snr_pass & (coherence >= config.SNAKE_COHERENCE_MIN)).sum())
        gate_counts["stable"]  += int((amp_snr_pass & stable).sum())
        gate_counts["all"]     += int(is_snake.sum())

        if verbose and (start % (batch_size * 10) == 0):
            frac = labels[:end].mean()
            print(f"    {end:>7,}/{N:,}  snake_frac={frac:.1%}")

    if verbose:
        n_snake = labels.sum()
        print(f"\n  Done. {n_snake:,}/{N:,} windows labeled snake ({n_snake/N:.1%})")
        print(f"\n  Gate audit (cumulative pass counts):")
        print(f"    amp+SNR gate : {gate_counts['amp+snr']:>6,}")
        print(f"    + coh gate   : {gate_counts['coh']:>6,}")
        print(f"    + stable gate: {gate_counts['stable']:>6,}  (fix 3)")
        print(f"    all gates    : {gate_counts['all']:>6,}  ← final snake count")

    return labels, params


# ── Utility ────────────────────────────────────────────────────────────────────

def save_labels(path, labels, params):
    with open(path, "wb") as f:
        pickle.dump({"labels": labels, "params": params}, f)
    print(f"Labels saved → {path}")


def load_labels(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["labels"], d["params"]


# ── Quick test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Run the v2 labeler on all shots and compare to v1.
    Does NOT overwrite labels_cache.pkl -- saves to mark2/labels_v2_cache.pkl.

    Usage:
        python mark2/labeling_v2.py              # default coherence threshold (0.55)
        python mark2/labeling_v2.py 0.45         # try a lower threshold
        python mark2/labeling_v2.py 0.40         # even lower
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data_utils import load_all_shots, normalize_shot, extract_windows

    # Optional: override coherence threshold from command line
    if len(sys.argv) > 1:
        try:
            config.SNAKE_COHERENCE_MIN = float(sys.argv[1])
            print(f"  Coherence threshold overridden: {config.SNAKE_COHERENCE_MIN}")
        except ValueError:
            print(f"  Could not parse threshold '{sys.argv[1]}', using default {config.SNAKE_COHERENCE_MIN}")

    print("Loading shots …")
    shots = load_all_shots(verbose=False)

    all_windows_norm = []
    all_windows_raw  = []

    print("Extracting windows …")
    for name, s in shots.items():
        data_norm = normalize_shot(s["data_raw"])
        win_norm, _ = extract_windows(data_norm, config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
        win_raw,  _ = extract_windows(s["data_raw"], config.WINDOW_SAMPLES, config.STRIDE_SAMPLES)
        all_windows_norm.append(win_norm.astype(np.float32))
        all_windows_raw.append(win_raw.astype(np.float32))

    windows_norm = np.concatenate(all_windows_norm, axis=0)
    windows_raw  = np.concatenate(all_windows_raw,  axis=0)

    print(f"Total windows: {len(windows_norm):,}\n")

    labels, params = label_all_windows_v2(
        windows_norm, windows_raw, verbose=True
    )

    # Save to mark2 folder, not the main cache
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "labels_v2_cache.pkl"
    )
    save_labels(out_path, labels, params)

    # Compare to v1 if cache exists
    v1_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "labels_cache.pkl")
    if os.path.exists(v1_path):
        with open(v1_path, "rb") as f:
            v1 = pickle.load(f)
        v1_labels = v1["labels"]
        n  = min(len(v1_labels), len(labels))
        print(f"\n  v1 snake fraction : {v1_labels[:n].mean():.1%}")
        print(f"  v2 snake fraction : {labels[:n].mean():.1%}")
        agreement = (v1_labels[:n] == labels[:n]).mean()
        print(f"  Agreement v1↔v2  : {agreement:.1%}")
