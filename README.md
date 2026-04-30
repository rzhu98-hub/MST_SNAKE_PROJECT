# MST Density Snake CNN

A PyTorch pipeline for detecting and characterizing **density snakes** (m=1, n=1 helical rotating modes) in MST tokamak FIR interferometer data.

## What is a density snake?

A density snake is a helical rotating instability in reversed-field pinch (RFP) plasmas. It shows up in FIR interferometer data as a ~500–2500 Hz oscillation with a characteristic m=1 spatial signature: density enhanced on one side of the plasma cross-section, depleted on the other, rotating around the axis. In a chord × time heatmap it looks like vertical red/blue stripes concentrated in the central chords (C3–C7), repeating rhythmically.

## Data

53 MST plasma shots, each an 11-chord FIR interferometer time series sampled at ~6 MHz and downsampled to 20 kHz. Raw files live in `../fir_snakes/` (HDF5 format, not tracked by git).

## Project structure

```
snake_project/
├── config.py              # all hyperparameters — edit here
├── data_utils.py          # HDF5 loading, downsampling, windowing, normalisation
├── labeling.py            # v1 physics-based pseudo-labeler (reference)
├── dataset.py             # PyTorch Dataset / DataLoader
├── model.py               # SnakeCNN: PhysicsEncoder + TemporalCNN (264k params)
├── train.py               # training loop with early stopping
├── evaluate.py            # metrics, plots, shot visualisation
├── main.py                # end-to-end pipeline: explore → label → train → eval
│
├── mark2/
│   ├── labeling_v2.py     # improved labeler (3 bug fixes over v1)
│   ├── inspect_windows.py # visual audit of per-window labels
│   └── show_snake.py      # high-res shot viewer with snake windows overlaid
│
├── meeting_demo.py        # generates all-shot plots for presentations
├── visualize_labeler.py   # diagnostic: old vs new labeler decisions
├── baseline.py            # sinusoidal-fit baseline algorithm
└── summarize.py           # dataset summary statistics
```

## Labeler v2 — three bug fixes

| Bug | Old behaviour | Fix |
|-----|--------------|-----|
| **Coherence denominator** | A₁²/(A₁²+A₂²) — ignores higher modes | A₁²/(A₁²+A₂²+A₃²+A₄²) |
| **Frequency detection** | FFT of \|A(t)\| — constant for pure rotation, no peak | FFT of complex z(t)=a₁+i·b₁ — rotates at snake freq |
| **Plasma stability gate** | None — plasma ramp-down falsely labeled as snake | Reject windows where last-eighth/first-eighth density ratio < 0.4 |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy matplotlib h5py scikit-learn
```

## Usage

```powershell
# Full pipeline (label → train → evaluate)
.venv\Scripts\python.exe main.py

# Single stage
.venv\Scripts\python.exe main.py --stage train
.venv\Scripts\python.exe main.py --stage eval

# Regenerate labels (ignore cache)
.venv\Scripts\python.exe main.py --no-cache

# Visualise a specific shot with snake windows overlaid
.venv\Scripts\python.exe mark2\show_snake.py fir_1240326024

# Audit per-window labels for a shot
.venv\Scripts\python.exe mark2\inspect_windows.py fir_1240326024

# Generate presentation plots for all shots
.venv\Scripts\python.exe meeting_demo.py 0.5
```

## Results (v2 labeler)

| Metric | Value |
|--------|-------|
| Val F1 | 0.613 |
| Val AUC-ROC | 0.911 |
| Snake windows (219 / 1272 total) | 17.2% |
| Shots with snakes detected | 50 / 53 |

## Key config parameters

```python
SNAKE_FREQ_MIN_HZ    = 500.0    # snake rotation frequency band
SNAKE_FREQ_MAX_HZ    = 2500.0
SNAKE_COHERENCE_MIN  = 0.40     # A₁/ΣAₘ threshold
SNAKE_BAND_SNR       = 3.0      # FFT peak must be ≥3× median in-band
PLASMA_STABILITY_MIN = 0.40     # end/start density ratio gate
WINDOW_SAMPLES       = 256      # 12.8 ms at 20 kHz
STRIDE_SAMPLES       = 64       # 75% overlap
```
