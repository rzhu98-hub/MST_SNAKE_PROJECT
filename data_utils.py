"""
data_utils.py — HDF5 loading, preprocessing, and sliding-window extraction.

Expected HDF5 layout (from Noah's description):
  file["time"]  → 1D float array, shape (N_t,), units assumed seconds
  file["data"]  → 2D float array, shape (N_t, 11) or (11, N_t)  ← auto-detected
"""

import os
import glob
import numpy as np
import h5py
from scipy.signal import decimate
from typing import Tuple, Dict, List, Optional
import config


def list_shot_files(data_dir: str = config.DATA_DIR) -> List[str]:
    """Return sorted list of all HDF5 files in data_dir."""
    pattern = os.path.join(data_dir, "*.hdf5")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No HDF5 files found in {data_dir!r}")
    return files


def load_shot(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a single shot from an HDF5 file.

    Returns
    -------
    time : (N_t,) float64 array, time axis in seconds
    data : (N_t, 11) float64 array, line-integrated density for each chord
    """
    with h5py.File(filepath, "r") as f:
        keys = list(f.keys())

        # ── Find the time key ──────────────────────────────────────────────
        time_key = None
        for candidate in ["time", "t", "Time", "T"]:
            if candidate in keys:
                time_key = candidate
                break
        if time_key is None:
            # Fall back: pick the 1-D array key
            for k in keys:
                if f[k].ndim == 1:
                    time_key = k
                    break
        if time_key is None:
            raise KeyError(f"Cannot find time array in {filepath}. Keys: {keys}")

        # ── Find the chord-data key ────────────────────────────────────────
        data_key = None
        for candidate in ["data", "Data", "fir", "ne", "density"]:
            if candidate in keys:
                data_key = candidate
                break
        if data_key is None:
            for k in keys:
                if f[k].ndim == 2:
                    data_key = k
                    break
        if data_key is None:
            raise KeyError(f"Cannot find 2-D data array in {filepath}. Keys: {keys}")

        time = f[time_key][()].astype(np.float64)
        data = f[data_key][()].astype(np.float64)

    # ── Ensure shape is (N_t, 11) ──────────────────────────────────────────
    if data.ndim == 2:
        if data.shape[0] == config.N_CHORDS and data.shape[1] != config.N_CHORDS:
            data = data.T   # was (11, N_t) → transpose
        # If both dims are 11 (unlikely), keep as-is
    else:
        raise ValueError(f"Data array has unexpected shape {data.shape} in {filepath}")

    assert data.shape == (len(time), config.N_CHORDS), (
        f"Shape mismatch: time={time.shape}, data={data.shape} in {filepath}"
    )
    return time, data


def estimate_sample_rate(time: np.ndarray) -> float:
    """Estimate sampling rate [Hz] from a time array."""
    dt_median = np.median(np.diff(time))
    return 1.0 / dt_median


def downsample_shot(
    time: np.ndarray,
    data: np.ndarray,
    original_sr: float,
    target_sr: float = config.TARGET_SAMPLE_RATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Downsample from original_sr to target_sr using scipy.signal.decimate.
    Decimation is done in stages to avoid numerical issues with large factors.
    """
    factor_total = int(round(original_sr / target_sr))
    if factor_total <= 1:
        return time, data

    # Factorise into steps of at most 10 to keep filter stable
    data_ds = data.copy()
    remaining = factor_total
    for step in [10, 10, 10, 5, 5, 2]:
        if remaining <= 1:
            break
        f = min(step, remaining)
        if remaining % f == 0 or f == remaining:
            data_ds = np.stack(
                [decimate(data_ds[:, c], f, zero_phase=True)
                 for c in range(data_ds.shape[1])], axis=1
            )
            remaining //= f
        else:
            # fallback: just use remaining directly
            data_ds = np.stack(
                [decimate(data_ds[:, c], remaining, zero_phase=True)
                 for c in range(data_ds.shape[1])], axis=1
            )
            remaining = 1
            break

    # Recompute time axis at new rate
    duration = time[-1] - time[0]
    time_ds  = np.linspace(time[0], time[-1], len(data_ds))
    return time_ds, data_ds


def normalize_shot(data: np.ndarray) -> np.ndarray:
    """
    Normalise each chord independently: subtract mean, divide by std.
    Handles zero-std chords gracefully (dead channels).
    """
    mean = data.mean(axis=0, keepdims=True)
    std  = data.std(axis=0, keepdims=True)
    std  = np.where(std < 1e-12, 1.0, std)
    return (data - mean) / std


def extract_windows(
    data: np.ndarray,
    window_size: int = config.WINDOW_SAMPLES,
    stride: int     = config.STRIDE_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slide a window over the time axis.

    Returns
    -------
    windows : (N_windows, window_size, N_chords) array
    start_indices : (N_windows,) int array — sample index of each window start
    """
    N_t = data.shape[0]
    starts = np.arange(0, N_t - window_size + 1, stride, dtype=int)
    windows = np.stack([data[s : s + window_size] for s in starts])
    return windows, starts


def load_all_shots(
    data_dir: str = config.DATA_DIR,
    normalise: bool = True,
    verbose: bool = True,
) -> Dict[str, dict]:
    """
    Load every shot in data_dir.

    Returns a dict keyed by shot filename (basename without extension):
        {
          "time":        (N_t,)        float64,
          "data":        (N_t, 11)     float64  (normalised if requested),
          "data_raw":    (N_t, 11)     float64  (always the raw values),
          "sample_rate": float  [Hz],
          "filepath":    str,
        }
    """
    files = list_shot_files(data_dir)
    shots = {}
    for fp in files:
        name = os.path.splitext(os.path.basename(fp))[0]
        try:
            time, data_raw = load_shot(fp)
            sr = estimate_sample_rate(time)

            # Downsample to TARGET_SAMPLE_RATE
            time, data_raw = downsample_shot(time, data_raw, sr)
            sr = config.TARGET_SAMPLE_RATE

            data_norm = normalize_shot(data_raw) if normalise else data_raw
            shots[name] = {
                "time":        time,
                "data":        data_norm,
                "data_raw":    data_raw,
                "sample_rate": sr,
                "filepath":    fp,
            }
            if verbose:
                print(f"  Loaded {name}: {data_raw.shape}, sr={sr:.0f} Hz")
        except Exception as e:
            print(f"  WARNING: Failed to load {fp}: {e}")
    if verbose:
        print(f"\nTotal shots loaded: {len(shots)}")
    return shots


def build_windows_dataset(
    shots: Dict[str, dict],
    window_size: int = config.WINDOW_SAMPLES,
    stride: int      = config.STRIDE_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Extract all sliding windows from all shots.

    Returns
    -------
    X            : (N_total, window_size, N_chords) float32
    start_times  : (N_total,) float64  — absolute start time of each window
    shot_indices : (N_total,) int       — which shot each window came from
    shot_names   : list[str]            — shot name for each shot index
    """
    X_list, t_list, idx_list = [], [], []
    shot_names = list(shots.keys())

    for i, name in enumerate(shot_names):
        s = shots[name]
        windows, starts = extract_windows(s["data"], window_size, stride)
        t_starts = s["time"][starts]
        X_list.append(windows)
        t_list.append(t_starts)
        idx_list.append(np.full(len(windows), i, dtype=int))

    X            = np.concatenate(X_list, axis=0).astype(np.float32)
    start_times  = np.concatenate(t_list, axis=0)
    shot_indices = np.concatenate(idx_list, axis=0)
    return X, start_times, shot_indices, shot_names


def train_val_split_by_shot(
    shot_names: List[str],
    train_frac: float = config.TRAIN_FRAC,
    seed: int = config.RANDOM_SEED,
) -> Tuple[List[str], List[str]]:
    """
    Split shot names into train / val sets.
    Split is at SHOT level to prevent data leakage between plasma discharges.
    """
    rng = np.random.default_rng(seed)
    names = list(shot_names)
    rng.shuffle(names)
    n_train = max(1, int(len(names) * train_frac))
    return names[:n_train], names[n_train:]
