"""
config.py — Central hyperparameters for density-snake detection & characterization.
Edit this file to tune everything; all other modules import from here.
"""

import os
import torch

# ─── Paths ──────────────────────────────────────────────────────────────────
# Relative to the project root (snake_project/). Adjust if you run from elsewhere.
DATA_DIR        = os.path.join(os.path.dirname(__file__), "../fir_snakes")
LABELS_CACHE    = os.path.join(os.path.dirname(__file__), "labels_cache.pkl")
CHECKPOINT_DIR  = os.path.join(os.path.dirname(__file__), "checkpoints")
RESULTS_DIR     = os.path.join(os.path.dirname(__file__), "results")

# ─── Snake physics (from Parke 2023 & Cambridge paper) ──────────────────────
SNAKE_FREQ_MIN_HZ   = 500.0    # lower bound on snake rotation frequency [Hz]
SNAKE_FREQ_MAX_HZ   = 2500.0   # upper bound [Hz]
SNAKE_AMP_MIN       = 0.02     # minimum spatial amplitude for snake detection
SNAKE_AMP_MAX       = 0.30     # maximum realistic amplitude
SNAKE_FIT_ERR_MAX   = 0.50     # max relative fitting residual (50 %) — data is in a.u. not physical units

# ─── Pseudo-label quality gates ──────────────────────────────────────────────
# These prevent the labeler from flagging every "plasma-on" window as a snake.
# A window is labeled snake only if ALL three criteria are met:
#   1. FFT peak amplitude in band >= SNAKE_AMP_MIN (above)
#   2. Peak is sharp: peak_amp / median_band_amp >= SNAKE_BAND_SNR  (not broadband noise)
#   3. m=1 mode is dominant: coherence >= SNAKE_COHERENCE_MIN  (not just any mode)
SNAKE_BAND_SNR       = 3.0    # peak must be ≥3× the median in-band amplitude
SNAKE_COHERENCE_MIN  = 0.40   # m=1 must account for ≥40% of (A1²+A2²+A3²+A4²)  [v2: 4-mode]
PLASMA_STABILITY_MIN = 0.40   # end-quarter / start-quarter density ratio  [v2: rejects transitions]

# ─── Data shape ─────────────────────────────────────────────────────────────
N_CHORDS = 11   # number of interferometer chords (fixed by hardware)

# ─── Downsampling ────────────────────────────────────────────────────────────
# Raw data is at ~6 MHz. Snake frequencies are 0.5–2.5 kHz.
# We downsample to 20 kHz (factor ~300) so windows are physically meaningful
# and labeling/training is fast. 20 kHz satisfies Nyquist for 2.5 kHz snakes
# with a comfortable 4× margin.
TARGET_SAMPLE_RATE = 20_000   # Hz — target rate after downsampling

# ─── Sliding-window parameters ──────────────────────────────────────────────
# At 20 kHz, 256 samples = 12.8 ms → ~19 full snake oscillations at 1.5 kHz.
WINDOW_SAMPLES  = 256   # samples per window (at TARGET_SAMPLE_RATE)
STRIDE_SAMPLES  = 64    # stride between windows (75% overlap)

# ─── Train / validation split ───────────────────────────────────────────────
# Split is done at the SHOT level to avoid data leakage (different plasma discharges).
TRAIN_FRAC      = 0.80   # fraction of shots used for training
RANDOM_SEED     = 42

# ─── Model ──────────────────────────────────────────────────────────────────
# The CNN has two heads:
#   (1) detection head  → binary probability of snake present
#   (2) regression head → snake parameters [amplitude A, frequency f_Hz, phase φ, spatial_width]
DETECTION_HEAD  = True
REGRESSION_HEAD = True
REGRESSION_DIM  = 5     # [A, f_Hz, phi_rad, width, coherence_score]

# ─── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE          = 32
LEARNING_RATE       = 5e-4
N_EPOCHS            = 120
WEIGHT_DECAY        = 5e-4   # stronger L2 to fight overfitting on small dataset
LR_STEP_SIZE        = 30     # StepLR: decay every N epochs
LR_GAMMA            = 0.5

# Early stopping: halt if val F1 doesn't improve for this many epochs.
EARLY_STOP_PATIENCE = 20

# Loss weights: total_loss = det_loss + CHAR_WEIGHT * reg_loss (only on snake windows)
CHAR_WEIGHT         = 0.5

# Class-imbalance: upweight the minority "snake" class in BCE loss.
# Set to None to compute automatically from label statistics.
SNAKE_POS_WEIGHT    = None   # e.g. 3.0 if ~25% windows contain snakes

# ─── Hardware ───────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0   # 0 is required on Windows to avoid multiprocessing issues
