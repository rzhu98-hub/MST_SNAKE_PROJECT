import unittest

import numpy as np
import torch

from cnn_v3 import (
    SnakeWindowDatasetV3,
    SnakeCNNV3,
    build_cnn_windows,
    build_inference_windows,
    count_trainable_parameters,
    preprocess_fir_shot,
)


class TestPreprocessing(unittest.TestCase):
    def test_shared_scale_preserves_chord_ratio(self):
        time = np.linspace(-0.005, 0.020, 501)
        profile = np.array([1.0, 2.0, 4.0], dtype=np.float64)
        envelope = np.where(time[:, None] < 0, 0.0, 0.5)
        data = 0.02 + envelope * profile[None, :]

        relative, plasma_on, metadata = preprocess_fir_shot(time, data)

        sample = relative[time > 0.010].mean(axis=0)
        self.assertAlmostEqual(float(sample[1] / sample[0]), 2.0, places=5)
        self.assertAlmostEqual(float(sample[2] / sample[0]), 4.0, places=5)
        self.assertTrue(plasma_on[time > 0.010].all())
        np.testing.assert_allclose(metadata.baseline, 0.02, atol=1e-7)

    def test_window_builder_discards_boundary_labels(self):
        sample_rate = 20_000.0
        time = np.arange(0, 0.020, 1.0 / sample_rate)
        density = np.zeros((len(time), 11), dtype=np.float32)
        event = (time >= 0.008) & (time < 0.012)
        density[event, 4:7] = 1.0

        features, labels, metadata = build_cnn_windows(
            density,
            time,
            event,
            window_ms=6.0,
            stride_ms=0.25,
            label_support_ms=1.0,
            boundary_exclusion_ms=0.5,
        )

        self.assertEqual(features.ndim, 4)
        self.assertEqual(features.shape[1:], (2, 120, 11))
        self.assertEqual(labels.shape, (len(features),))
        positive_times = metadata.centre_times[labels == 1]
        negative_times = metadata.centre_times[labels == 0]
        self.assertTrue(((positive_times >= 0.008) & (positive_times < 0.012)).all())
        self.assertTrue(
            ((negative_times < 0.0075) | (negative_times >= 0.0125)).all()
        )

    def test_inference_windows_keep_every_stride_position(self):
        sample_rate = 20_000.0
        time = np.arange(0, 0.020, 1.0 / sample_rate)
        density = np.zeros((len(time), 11), dtype=np.float32)
        features, metadata = build_inference_windows(
            density, time, window_ms=6.0, stride_ms=0.25
        )

        expected = 1 + (len(time) - 120) // 5
        self.assertEqual(len(features), expected)
        self.assertEqual(features.shape[1:], (2, 120, 11))
        self.assertTrue(np.allclose(np.diff(metadata.centre_times), 0.00025))
        self.assertTrue(np.isnan(metadata.support_fraction).all())

    def test_window_builder_rejects_nonmonotonic_or_irregular_time(self):
        density = np.zeros((200, 11), dtype=np.float32)
        regular = np.arange(200, dtype=np.float64) / 20_000.0
        nonmonotonic = regular.copy()
        nonmonotonic[80] = nonmonotonic[79]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            build_inference_windows(density, nonmonotonic)

        irregular = regular.copy()
        irregular[100:] += 0.001
        with self.assertRaisesRegex(ValueError, "uniformly sampled"):
            build_inference_windows(density, irregular)

    def test_augmentation_recomputes_derived_fluctuation_channel(self):
        rng = np.random.default_rng(8)
        density = rng.normal(size=(2, 40, 11)).astype(np.float32)
        fluctuation = density - density.mean(axis=1, keepdims=True)
        features = np.stack([density, fluctuation], axis=1)
        dataset = SnakeWindowDatasetV3(
            features,
            np.array([0.0, 1.0], dtype=np.float32),
            augment=True,
            noise_std=0.05,
            chord_dropout_probability=0.0,
        )
        augmented, _ = dataset[0]
        expected = augmented[0] - augmented[0].mean(dim=0, keepdim=True)
        torch.testing.assert_close(augmented[1], expected)


class TestModel(unittest.TestCase):
    def test_output_shape_and_parameter_budget(self):
        torch.manual_seed(3)
        model = SnakeCNNV3()
        batch = torch.randn(4, 2, 120, 11)
        logits = model(batch)
        self.assertEqual(tuple(logits.shape), (4,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertLess(count_trainable_parameters(model), 250_000)

    def test_public_embedding_api_is_deterministic(self):
        torch.manual_seed(4)
        model = SnakeCNNV3(dropout=0.5)
        batch = torch.randn(3, 2, 120, 11)
        first = model.extract_embedding(batch)
        second = model.extract_embedding(batch)
        self.assertEqual(tuple(first.shape), (3, 64))
        torch.testing.assert_close(first, second)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
