import unittest

import numpy as np
import torch

import config
from mark2.labeling_v2 import detect_snakes_v2, label_all_windows_v2


N_SAMPLES = config.WINDOW_SAMPLES
SAMPLE_RATE = config.TARGET_SAMPLE_RATE


def _windows_from_complex_projection(z: torch.Tensor) -> torch.Tensor:
    """Build real chord data whose m=1 projection is exactly ``z``."""
    r = torch.linspace(-1.0, 1.0, config.N_CHORDS)
    sine = torch.sin(torch.pi * r)
    cosine = torch.cos(torch.pi * r)

    # The sampled sine and cosine bases are orthogonal.  Dividing by their
    # squared norms makes the labeler's dot products recover Re(z) and Im(z).
    windows = (
        z.real[:, None] * sine[None, :] / sine.square().sum()
        + z.imag[:, None] * cosine[None, :] / cosine.square().sum()
    )
    return windows.to(torch.float32).unsqueeze(0)


def _rotating_projection(
    frequency_hz: float,
    phase_rad: float,
    direction: int,
) -> torch.Tensor:
    sample = torch.arange(N_SAMPLES, dtype=torch.float64)
    angle = (
        direction * 2.0 * torch.pi * frequency_hz * sample / SAMPLE_RATE
        + phase_rad
    )
    return torch.exp(1j * angle)


def _circular_difference(actual: float, expected: float) -> float:
    return float(np.arctan2(np.sin(actual - expected), np.cos(actual - expected)))


class LabelingV2SpectrumTests(unittest.TestCase):
    def test_detects_positive_and_negative_rotations_at_their_fft_frequency(self):
        cases = (
            (1, 1250.0, 0.37),
            (-1, 1875.0, -0.61),
        )

        for direction, frequency_hz, phase_rad in cases:
            with self.subTest(direction=direction):
                windows = _windows_from_complex_projection(
                    _rotating_projection(frequency_hz, phase_rad, direction)
                )
                # Stability is independent of the spectral test; a constant
                # raw-density window guarantees that gate remains unchanged.
                windows_raw = torch.ones_like(windows)

                is_snake, f_peak, amplitude, _, snr, stable = detect_snakes_v2(
                    windows, windows_raw, SAMPLE_RATE
                )

                self.assertTrue(bool(stable[0]))
                self.assertTrue(bool(is_snake[0]))
                self.assertAlmostEqual(float(f_peak[0]), frequency_hz, places=4)
                self.assertAlmostEqual(float(amplitude[0]), 1.0, places=4)
                self.assertGreater(float(snr[0]), config.SNAKE_BAND_SNR)

    def test_negative_rotation_uses_negative_band_snr(self):
        sample = torch.arange(N_SAMPLES, dtype=torch.float64)
        negative_frequency = 1875.0
        z = _rotating_projection(negative_frequency, 0.42, direction=-1)

        # Put a flat, low-SNR floor in every positive-frequency band bin.  Its
        # strongest peak is weaker than the negative rotation, but its SNR is
        # approximately one.  The detector must use the dominant negative
        # branch's SNR, not this positive branch's SNR.
        fft_freqs = torch.fft.fftfreq(N_SAMPLES, d=1.0 / SAMPLE_RATE)
        positive_band = fft_freqs[
            (fft_freqs >= config.SNAKE_FREQ_MIN_HZ)
            & (fft_freqs <= config.SNAKE_FREQ_MAX_HZ)
        ].to(torch.float64)
        for frequency_hz in positive_band:
            z = z + 0.1 * torch.exp(
                1j * 2.0 * torch.pi * frequency_hz * sample / SAMPLE_RATE
            )

        windows = _windows_from_complex_projection(z)
        windows_raw = torch.ones_like(windows)
        is_snake, f_peak, amplitude, _, snr, _ = detect_snakes_v2(
            windows, windows_raw, SAMPLE_RATE
        )

        self.assertTrue(bool(is_snake[0]))
        self.assertAlmostEqual(float(f_peak[0]), negative_frequency, places=4)
        self.assertAlmostEqual(float(amplitude[0]), 1.0, places=4)
        self.assertGreater(float(snr[0]), config.SNAKE_BAND_SNR)

    def test_phase_comes_from_full_fft_bin_for_both_directions(self):
        cases = (
            (1, 1250.0, 0.73),
            (-1, 1875.0, -1.17),
        )

        windows = []
        for direction, frequency_hz, phase_rad in cases:
            windows.append(
                _windows_from_complex_projection(
                    _rotating_projection(frequency_hz, phase_rad, direction)
                )[0]
            )
        windows = torch.stack(windows).numpy()
        windows_raw = np.ones_like(windows)

        labels, params = label_all_windows_v2(
            windows,
            windows_raw,
            device_str="cpu",
            batch_size=len(cases),
            verbose=False,
        )

        np.testing.assert_array_equal(labels, np.ones(len(cases), dtype=np.int32))
        for index, (_, frequency_hz, phase_rad) in enumerate(cases):
            with self.subTest(index=index):
                self.assertAlmostEqual(float(params[index, 1]), frequency_hz, places=4)
                self.assertAlmostEqual(
                    _circular_difference(float(params[index, 2]), phase_rad),
                    0.0,
                    places=4,
                )


if __name__ == "__main__":
    unittest.main()
