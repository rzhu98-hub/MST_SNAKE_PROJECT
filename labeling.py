"""
labeling.py — GPU-accelerated physics-based pseudo-label generation.

Key idea: linearise the spatial sinusoidal fit so we can solve ALL windows
simultaneously with a single batched matrix multiply on the GPU.

For an m=1 density snake, at each time step the 11-chord profile satisfies:
    n(r) = a·sin(k·r) + b·cos(k·r) + offset

This is LINEAR in [a, b, offset], so for a window of shape (T, 11) we get
A(t) = sqrt(a(t)² + b(t)²) via one lstsq solve — no iterative curve fitting.

Then we FFT all A(t) series in one batched call to find the snake frequency.
Everything runs on the GPU.
"""

import numpy as np
import torch
import pickle
from typing import Tuple, List
import config

# ── Chord geometry ────────────────────────────────────────────────────────────
# Normalised minor radius positions of the 11 FIR chords (r/a, −1 to +1).
# Replace with the actual MST chord positions if you have them.
CHORD_R = torch.tensor(np.linspace(-1.0, 1.0, config.N_CHORDS), dtype=torch.float32)

# Wavenumber for m=1 mode: one half-wavelength across the full diameter (r/a −1→+1)
K_M1 = torch.tensor(np.pi, dtype=torch.float32)


def _build_design_matrix(device: torch.device) -> torch.Tensor:
    """
    Design matrix X of shape (11, 3):
        [sin(k·r),  cos(k·r),  1]
    Solving X β = profile gives β = [a, b, offset].
    Then A = sqrt(a²+b²), phi = atan2(b, a).
    """
    r = CHORD_R.to(device)
    k = K_M1.to(device)
    sin_kr = torch.sin(k * r)          # (11,)
    cos_kr = torch.cos(k * r)          # (11,)
    ones   = torch.ones_like(r)        # (11,)
    X = torch.stack([sin_kr, cos_kr, ones], dim=1)   # (11, 3)
    return X


def extract_spatial_amplitudes_gpu(
    windows: torch.Tensor,          # (N, T, 11)  on GPU
    X: torch.Tensor,                # (11, 3)     on GPU
) -> torch.Tensor:                  # (N, T)
    """
    For every (window, time-step) pair, solve the linear system and return A(t).

    Reshape (N, T, 11) → (N*T, 11), solve once, reshape back.
    """
    N, T, C = windows.shape
    # (N*T, 11) @ X_pinv(11→3) → (N*T, 3)
    X_pinv = torch.linalg.pinv(X)                         # (3, 11)
    data_flat = windows.reshape(N * T, C)                  # (N*T, 11)
    beta = data_flat @ X_pinv.T                            # (N*T, 3)
    a    = beta[:, 0]
    b    = beta[:, 1]
    A_flat = torch.sqrt(a ** 2 + b ** 2)                   # (N*T,)
    return A_flat.reshape(N, T)                            # (N, T)


def detect_snakes_gpu(
    A_series: torch.Tensor,          # (N, T)  on GPU
    sample_rate: float,
    freq_min: float = config.SNAKE_FREQ_MIN_HZ,
    freq_max: float = config.SNAKE_FREQ_MAX_HZ,
    amp_threshold: float = config.SNAKE_AMP_MIN,
    band_snr: float = config.SNAKE_BAND_SNR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched FFT snake detection on all N windows simultaneously.

    Three quality gates must ALL pass:
      1. FFT peak amplitude >= amp_threshold    (absolute level)
      2. Peak / median-in-band >= band_snr      (sharp peak, not broadband noise)
         → prevents "plasma-on" windows from being mislabeled as snake

    Returns (is_snake, f_peak_Hz, A_peak, phi_peak) each of shape (N,).
    """
    N, T = A_series.shape
    device = A_series.device

    # Remove DC
    A_ac = A_series - A_series.mean(dim=1, keepdim=True)

    # Batched real FFT: (N, T) → (N, T//2+1)
    spectrum  = torch.fft.rfft(A_ac, dim=1)
    freqs     = torch.fft.rfftfreq(T, d=1.0 / sample_rate).to(device)   # (T//2+1,)
    amplitude = spectrum.abs() * 2.0 / T                                  # (N, F)
    phase     = torch.angle(spectrum)                                      # (N, F)

    # Mask to snake frequency band
    band_mask = (freqs >= freq_min) & (freqs <= freq_max)                 # (F,)
    if not band_mask.any():
        zeros = torch.zeros(N, device=device)
        return zeros.bool(), zeros, zeros, zeros

    band_amp   = amplitude[:, band_mask]     # (N, B)
    band_phase = phase[:, band_mask]         # (N, B)
    band_freqs = freqs[band_mask]            # (B,)

    # Peak in band
    peak_idx = band_amp.argmax(dim=1)        # (N,)
    A_peak   = band_amp[torch.arange(N), peak_idx]       # (N,)
    f_peak   = band_freqs[peak_idx]                       # (N,)
    phi_peak = band_phase[torch.arange(N), peak_idx]     # (N,)

    # SNR gate: peak must stand out from the in-band noise floor
    # Use median of band_amp as noise estimate (robust to outliers)
    median_band = band_amp.median(dim=1).values.clamp(min=1e-8)   # (N,)
    snr         = A_peak / median_band                             # (N,)

    is_snake = (A_peak >= amp_threshold) & (snr >= band_snr)
    return is_snake, f_peak, A_peak, phi_peak


def label_all_windows_gpu(
    windows: np.ndarray,             # (N, T, 11)  CPU float32
    shot_indices: np.ndarray,        # (N,)
    shot_names: List[str],
    shots_dict: dict,
    device_str: str = config.DEVICE,
    batch_size: int = 4096,          # windows per GPU batch
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    GPU-batched labeling. Processes `batch_size` windows at a time to stay
    within VRAM. Returns labels (N,) and params (N, 4).
    """
    device = torch.device(device_str)
    N      = len(windows)
    labels = np.zeros(N, dtype=np.int32)
    params = np.zeros((N, config.REGRESSION_DIM), dtype=np.float32)

    # Pre-build design matrix once
    X = _build_design_matrix(device)

    # Sample rate (same for all shots after downsampling)
    sr = config.TARGET_SAMPLE_RATE

    if verbose:
        print(f"  Labeling {N:,} windows on {device} "
              f"(batch={batch_size}, sr={sr} Hz)")
        print(f"  Gates: amp>={config.SNAKE_AMP_MIN}, "
              f"SNR>={config.SNAKE_BAND_SNR}×, "
              f"coherence>={config.SNAKE_COHERENCE_MIN}")

    for start in range(0, N, batch_size):
        end   = min(start + batch_size, N)
        batch = torch.from_numpy(windows[start:end]).to(device)   # (B, T, 11)

        # 1. Spatial amplitude series
        A_t = extract_spatial_amplitudes_gpu(batch, X)            # (B, T)

        # 2. Frequency-domain detection
        is_snake, f_peak, A_peak, phi_peak = detect_snakes_gpu(A_t, sr)

        # 3. Spatial width: fraction of the chord span showing above-mean amplitude.
        #    For each window, compute std across chords at each time step,
        #    then take the mean std as a proxy for spatial extent.
        chord_std = batch.std(dim=2)          # (B, T) — variation across chords per timestep
        # Normalise to [0, 1] using the max across time per window
        max_std = chord_std.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        width = (chord_std / max_std).mean(dim=1)   # (B,) in [0, 1]

        # 4. Coherence score: A_1^2 / (A_1^2 + A_2^2 + eps)
        #    Use the PhysicsEncoder logic directly on the batch
        #    Quick version: compute m=1 and m=2 projections from batch
        r = torch.linspace(-1.0, 1.0, config.N_CHORDS, device=device)
        a1 = (batch * torch.sin(torch.pi * r)).sum(dim=2)        # (B, T)
        b1 = (batch * torch.cos(torch.pi * r)).sum(dim=2)
        a2 = (batch * torch.sin(2 * torch.pi * r)).sum(dim=2)
        b2 = (batch * torch.cos(2 * torch.pi * r)).sum(dim=2)
        A1 = (a1**2 + b1**2).mean(dim=1)                         # (B,) mean over time
        A2 = (a2**2 + b2**2).mean(dim=1)
        coherence_score = A1 / (A1 + A2 + 1e-8)                  # (B,) in [0,1]

        # 5. Coherence gate: m=1 must be dominant (gate 3 of 3)
        #    Applied AFTER FFT/SNR gates so we can still record coherence for all windows.
        coherence_gate = coherence_score >= config.SNAKE_COHERENCE_MIN
        is_snake = is_snake & coherence_gate                         # (B,) all three gates

        # 6. Pack regression targets [A, f_Hz, phi, width, coherence]
        p = torch.stack([A_peak, f_peak, phi_peak, width, coherence_score], dim=1)  # (B, 5)

        labels[start:end] = is_snake.cpu().numpy().astype(np.int32)
        params[start:end] = p.cpu().numpy()
        params[start:end] *= is_snake.cpu().numpy()[:, None]       # zero out non-snakes

        if verbose and (start % (batch_size * 10) == 0):
            frac = labels[:end].mean()
            print(f"    {end:>7,}/{N:,}  snake_frac={frac:.1%}")

    if verbose:
        n_snake = labels.sum()
        print(f"\n  Done. {n_snake:,}/{N:,} windows labeled as snake ({n_snake/N:.1%})")
        print(f"  (Tip: adjust SNAKE_BAND_SNR / SNAKE_COHERENCE_MIN in config.py to tune snake fraction)")

    return labels, params


# ── Utility: save / load label cache ─────────────────────────────────────────

def save_labels(path: str, labels: np.ndarray, params: np.ndarray) -> None:
    with open(path, "wb") as f:
        pickle.dump({"labels": labels, "params": params}, f)
    print(f"Labels saved to {path}")


def load_labels(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["labels"], d["params"]
