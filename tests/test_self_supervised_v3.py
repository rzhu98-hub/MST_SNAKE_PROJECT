import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

import self_supervised_v3 as ssl_module

from self_supervised_v3 import (
    MaskedFIRAutoencoder,
    MaskingConfig,
    PHENOTYPE_CAVEAT,
    ReconstructionSplit,
    SSL_ARTIFACT_BINDING_SCHEMA,
    SSL_SOURCE_FILES,
    SSL_TEST_CORRUPTION_REPEATS,
    SSLTrainingConfig,
    bind_ssl_embedding_archive,
    build_label_free_windows,
    extract_frozen_embeddings,
    grouped_reconstruction_split,
    load_frozen_autoencoder,
    mask_fir_batch,
    principal_coordinates,
    train_masked_autoencoder,
    verify_ssl_source_provenance,
)


def _array_hash(time_s: np.ndarray, data: np.ndarray) -> str:
    # Keep the fixture independent of private production helpers while matching
    # the cache's numerical-content fingerprint.
    digest = hashlib.sha256()
    for array in (np.asarray(time_s), np.asarray(data)):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _fixture_source_provenance(source_root: Path) -> dict[str, object]:
    source_root.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(SSL_SOURCE_FILES):
        (source_root / name).write_text(
            f"# deterministic SSL source fixture {index}\n", encoding="utf-8"
        )
    hashes = {name: _file_hash(source_root / name) for name in SSL_SOURCE_FILES}
    return {
        "source_file": str(source_root / "self_supervised_v3.py"),
        "source_sha256": hashes["self_supervised_v3.py"],
        "source_files_sha256": hashes,
    }


class StructuredMaskTests(unittest.TestCase):
    def test_mask_is_deterministic_and_hides_blocks_and_chords(self):
        features = torch.ones(3, 2, 40, 7)
        config = MaskingConfig(
            temporal_blocks=2,
            temporal_block_fraction=0.10,
            chords_per_window=2,
            noise_std=0.0,
        )
        first = mask_fir_batch(
            features, config, generator=torch.Generator().manual_seed(19)
        )
        second = mask_fir_batch(
            features, config, generator=torch.Generator().manual_seed(19)
        )
        corrupted, mask = first

        self.assertTrue(torch.equal(mask, second[1]))
        self.assertTrue(torch.equal(corrupted, second[0]))
        self.assertEqual(mask.shape, (3, 1, 40, 7))
        self.assertTrue(torch.all(corrupted[mask.expand_as(corrupted)] == 0.0))
        for sample in range(3):
            completely_hidden = mask[sample, 0].all(dim=0)
            self.assertGreaterEqual(int(completely_hidden.sum()), 2)
            time_coverage = mask[sample, 0].all(dim=1)
            self.assertGreaterEqual(int(time_coverage.sum()), 4)

    def test_noise_is_added_once_and_fluctuation_is_rederived_before_masking(self):
        generator = torch.Generator().manual_seed(91)
        density = torch.linspace(-0.4, 1.3, 2 * 30 * 5).reshape(2, 30, 5)
        # Deliberately make the supplied derived channel unphysical.  The
        # corruption path must not perturb or otherwise trust this channel.
        stale_fluctuation = torch.sin(17.0 * density) + 3.0
        features = torch.stack((density, stale_fluctuation), dim=1)
        corrupted, mask = mask_fir_batch(
            features,
            MaskingConfig(
                temporal_blocks=1,
                temporal_block_fraction=0.10,
                chords_per_window=0,
                noise_std=0.08,
            ),
            generator=generator,
        )

        expanded = mask.expand_as(corrupted)
        self.assertTrue(torch.all(corrupted[expanded] == 0.0))
        self.assertTrue(
            torch.any(
                torch.abs(corrupted[:, 0][~mask[:, 0]] - density[~mask[:, 0]])
                > 1e-6
            )
        )
        # For a fluctuation derived as density - temporal_mean(density), the
        # channel difference is constant along every unmasked chord.  Independent
        # noise in the derived channel, or retaining the stale channel, violates
        # this identity.
        for sample in range(len(features)):
            for chord in range(features.shape[-1]):
                visible = ~mask[sample, 0, :, chord]
                offsets = (
                    corrupted[sample, 1, visible, chord]
                    - corrupted[sample, 0, visible, chord]
                )
                self.assertGreater(len(offsets), 1)
                torch.testing.assert_close(
                    offsets,
                    offsets[0].expand_as(offsets),
                    atol=2e-7,
                    rtol=2e-7,
                )

    def test_zero_noise_still_recomputes_the_derived_channel(self):
        density = torch.arange(24, dtype=torch.float32).reshape(1, 8, 3) / 10.0
        features = torch.stack((density, torch.full_like(density, -99.0)), dim=1)
        corrupted, mask = mask_fir_batch(
            features,
            MaskingConfig(
                temporal_blocks=1,
                temporal_block_fraction=0.25,
                chords_per_window=0,
                noise_std=0.0,
            ),
            generator=torch.Generator().manual_seed(7),
        )
        expected_fluctuation = density - density.mean(dim=1, keepdim=True)
        visible = ~mask[:, 0]
        torch.testing.assert_close(corrupted[:, 0][visible], density[visible])
        torch.testing.assert_close(
            corrupted[:, 1][visible], expected_fluctuation[visible]
        )


class ArchitectureTests(unittest.TestCase):
    def test_reconstruction_and_embedding_shapes(self):
        torch.manual_seed(3)
        model = MaskedFIRAutoencoder(base_channels=4, bottleneck_channels=8)
        target = torch.randn(5, 2, 31, 7)
        corrupted, mask = mask_fir_batch(
            target,
            MaskingConfig(temporal_blocks=1, chords_per_window=1, noise_std=0.0),
            generator=torch.Generator().manual_seed(5),
        )
        reconstruction = model(corrupted, mask)
        embedding = model.extract_embedding(target)

        self.assertEqual(reconstruction.shape, target.shape)
        self.assertEqual(embedding.shape, (5, 16))
        self.assertTrue(torch.isfinite(reconstruction).all())
        self.assertTrue(torch.isfinite(embedding).all())

    def test_principal_coordinates_are_repeatable(self):
        values = np.random.default_rng(4).normal(size=(20, 9)).astype(np.float32)
        first = principal_coordinates(values, n_components=3)
        second = principal_coordinates(values, n_components=3)
        np.testing.assert_allclose(first["coordinates"], second["coordinates"])
        self.assertEqual(first["coordinates"].shape, (20, 3))
        self.assertLessEqual(float(first["explained_variance_ratio"].sum()), 1.0)


class ShotSplitTests(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_label_free(self):
        shots = np.repeat([f"shot_{index}" for index in range(10)], 3)
        first = grouped_reconstruction_split(
            shots, seed=12, calibration_fraction=0.2, test_fraction=0.2
        )
        second = grouped_reconstruction_split(
            shots[::-1], seed=12, calibration_fraction=0.2, test_fraction=0.2
        )
        self.assertEqual(first, second)
        self.assertFalse(set(first.train) & set(first.calibration))
        self.assertFalse(set(first.train) & set(first.test))
        self.assertFalse(set(first.calibration) & set(first.test))
        self.assertEqual(len(first.train), 6)
        self.assertEqual(len(first.calibration), 2)
        self.assertEqual(len(first.test), 2)

    def test_three_way_fraction_validation_is_strict(self):
        shots = ["a", "b", "c", "d"]
        with self.assertRaisesRegex(ValueError, "test_fraction"):
            grouped_reconstruction_split(shots, test_fraction=0.0)
        with self.assertRaisesRegex(ValueError, "must be less than 1"):
            grouped_reconstruction_split(
                shots, calibration_fraction=0.5, test_fraction=0.5
            )
        with self.assertRaisesRegex(ValueError, "test_fraction"):
            SSLTrainingConfig(test_fraction=1.0).validate()
        with self.assertRaisesRegex(ValueError, "must be less than 1"):
            SSLTrainingConfig(
                calibration_fraction=0.6, test_fraction=0.4
            ).validate()


class LabelFreeWindowTests(unittest.TestCase):
    def test_event_contents_do_not_change_window_corpus(self):
        sample_rate = 20_000.0
        time = np.arange(-0.005, 0.020, 1.0 / sample_rate, dtype=np.float64)
        profile = np.exp(-0.5 * ((np.arange(11) - 5) / 2.0) ** 2)
        data = np.zeros((len(time), 11), dtype=np.float64)
        data[time >= 0.0] = 0.6 * profile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "synthetic.hdf5"
            with h5py.File(path, "w") as handle:
                handle["time"] = time.astype(np.float32)
                handle["data"] = data.T.astype(np.float32)
            loaded_time = time.astype(np.float32).astype(np.float64)
            loaded_data = data.T.astype(np.float32).T.astype(np.float64)
            record = {
                "shot_id": "synthetic",
                "file_name": path.name,
                "content_sha256": _array_hash(loaded_time, loaded_data),
                "events": [],
            }
            without_events, _ = build_label_free_windows(
                {"shots": [record]}, root, verify_hashes=True, verbose=False
            )
            event_record = copy.deepcopy(record)
            event_record["events"] = [
                {"start_time_s": 0.004, "end_time_s": 0.018, "frequency_hz": 900.0}
            ]
            with_events, _ = build_label_free_windows(
                {"shots": [event_record]}, root, verify_hashes=True, verbose=False
            )

        np.testing.assert_array_equal(without_events.features, with_events.features)
        np.testing.assert_array_equal(without_events.shot_ids, with_events.shot_ids)
        np.testing.assert_array_equal(
            without_events.centre_times_s, with_events.centre_times_s
        )


class TrainingAndCheckpointTests(unittest.TestCase):
    def test_all_shots_mode_is_explicitly_reported_as_in_sample(self):
        rng = np.random.default_rng(80)
        features = rng.normal(0.0, 0.1, size=(9, 2, 16, 4)).astype(np.float32)
        shots = np.repeat(["a", "b", "c"], 3)
        config = SSLTrainingConfig(
            seed=8,
            max_epochs=1,
            batch_size=3,
            patience=1,
            split_mode="all",
            device="cpu",
        )
        result = train_masked_autoencoder(
            features,
            shots,
            model=MaskedFIRAutoencoder(base_channels=4, bottleneck_channels=8),
            masking_config=MaskingConfig(
                temporal_blocks=1,
                temporal_block_fraction=0.2,
                chords_per_window=1,
                noise_std=0.0,
            ),
            training_config=config,
            verbose=False,
        )

        self.assertEqual(result.split.mode, "all")
        self.assertEqual(result.split.calibration, ())
        self.assertEqual(result.split.test, ())
        self.assertIn(
            "in-sample", result.reconstruction_metrics["evaluation_scope"]
        )
        self.assertEqual(
            result.reconstruction_metrics["evaluation_protocol"],
            "explicitly in-sample all-shots evaluation",
        )
        self.assertIn(
            "in-sample",
            result.reconstruction_metrics["selection_calibration"][
                "evaluation_scope"
            ],
        )

    def test_test_corpus_is_constructed_only_after_selection_and_uses_fresh_seeds(self):
        rng = np.random.default_rng(18)
        features = np.concatenate(
            [
                rng.normal(marker, 0.01, size=(4, 2, 16, 4))
                for marker in (1.0, 2.0, 3.0)
            ]
        ).astype(np.float32)
        shots = np.repeat(["train", "calibration", "test"], 4)
        split = ReconstructionSplit(
            ("train",), ("calibration",), mode="grouped", test=("test",)
        )
        config = SSLTrainingConfig(
            seed=31,
            max_epochs=2,
            batch_size=2,
            learning_rate=1e-3,
            patience=2,
            calibration_fraction=0.2,
            test_fraction=0.2,
            device="cpu",
        )
        masking = MaskingConfig(
            temporal_blocks=1,
            temporal_block_fraction=0.2,
            chords_per_window=1,
            noise_std=0.0,
        )
        events: list[tuple[str, int, int | None]] = []
        original_make_loader = ssl_module._make_loader

        def tracked_make_loader(values, indices, **kwargs):
            marker = int(round(float(values[indices].mean())))
            events.append(("create", marker, None))
            return original_make_loader(values, indices, **kwargs)

        def tracked_evaluation(model, loader, *, mask_seed, **kwargs):
            marker = int(round(float(loader.dataset.tensors[0].mean())))
            events.append(("evaluate", marker, int(mask_seed)))
            # Vary the result with the corruption seed so aggregation is also
            # exercised without spending this regression test on full passes.
            return {
                "normalised_masked_mse": 0.1 + (mask_seed % 17) * 1e-4,
                "normalised_masked_rmse": 0.3,
                "density_masked_rmse": 0.2,
                "fluctuation_masked_rmse": 0.4,
                "density_zero_fill_rmse": 0.5,
                "fluctuation_zero_fill_rmse": 0.6,
                "density_improvement_over_zero": 0.1,
                "fluctuation_improvement_over_zero": 0.2,
                "mask_fraction": 0.25,
                "masked_values": 128,
            }

        with (
            patch.object(
                ssl_module, "_make_loader", side_effect=tracked_make_loader
            ),
            patch.object(
                ssl_module,
                "_evaluate_reconstruction",
                side_effect=tracked_evaluation,
            ),
        ):
            result = train_masked_autoencoder(
                features,
                shots,
                split=split,
                model=MaskedFIRAutoencoder(
                    base_channels=4, bottleneck_channels=8
                ),
                masking_config=masking,
                training_config=config,
                verbose=False,
            )

        test_creation = events.index(("create", 3, None))
        self.assertTrue(
            all(marker != 3 for action, marker, _ in events[:test_creation])
        )
        self.assertTrue(
            all(
                action != "evaluate" or marker == 2
                for action, marker, _ in events[2:test_creation]
            )
        )
        test_evaluations = [
            seed
            for action, marker, seed in events[test_creation + 1 :]
            if action == "evaluate" and marker == 3
        ]
        self.assertEqual(len(test_evaluations), SSL_TEST_CORRUPTION_REPEATS)
        self.assertEqual(len(set(test_evaluations)), SSL_TEST_CORRUPTION_REPEATS)

        metrics = result.reconstruction_metrics
        self.assertEqual(metrics["corruption_seeds"], test_evaluations)
        self.assertEqual(
            len(metrics["per_corruption_seed"]), SSL_TEST_CORRUPTION_REPEATS
        )
        self.assertNotIn(
            metrics["selection_calibration"]["fixed_corruption_seed"],
            test_evaluations,
        )
        self.assertEqual(
            metrics["evaluation_protocol"],
            "held-out grouped test after checkpoint selection",
        )
        self.assertGreater(metrics["normalised_masked_mse_std"], 0.0)

    def test_small_training_checkpoint_loads_as_frozen_encoder(self):
        rng = np.random.default_rng(8)
        features = rng.normal(0.0, 0.2, size=(24, 2, 24, 5)).astype(np.float32)
        shots = np.repeat(["a", "b", "c", "d"], 6)
        config = SSLTrainingConfig(
            seed=21,
            max_epochs=2,
            batch_size=4,
            learning_rate=1e-3,
            patience=2,
            calibration_fraction=0.25,
            device="cpu",
        )
        masking = MaskingConfig(
            temporal_blocks=1,
            temporal_block_fraction=0.15,
            chords_per_window=1,
            noise_std=0.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "ssl.pt"
            source_root = root / "sources"
            provenance = _fixture_source_provenance(source_root)
            result = train_masked_autoencoder(
                features,
                shots,
                model=MaskedFIRAutoencoder(
                    base_channels=4, bottleneck_channels=8
                ),
                masking_config=masking,
                training_config=config,
                checkpoint_path=checkpoint,
                provenance=provenance,
                verbose=False,
            )
            archive = root / "embeddings.npz"
            np.savez_compressed(
                archive,
                embeddings=np.ones((7, 16), dtype=np.float32),
                shot_ids=np.asarray(["a", "a", "b", "b", "c", "c", "d"]),
                centre_times_s=np.arange(7, dtype=np.float64) / 1000.0,
            )
            bound_metadata = bind_ssl_embedding_archive(
                checkpoint,
                archive,
                corpus={
                    "shots": 4,
                    "windows": 7,
                    "feature_shape": [2, 24, 5],
                    "plasma_only": True,
                },
                embeddings={
                    "shape": [7, 16],
                    "pca_explained_variance_ratio": [],
                },
                source_root=source_root,
            )
            archive_hash = _file_hash(archive)
            frozen, metadata = load_frozen_autoencoder(
                checkpoint, source_root=source_root
            )
            embeddings = extract_frozen_embeddings(
                frozen, features[:7], batch_size=3
            )
            verified = verify_ssl_source_provenance(
                metadata["provenance"], source_root=source_root
            )

            (source_root / "cnn_v3.py").write_text(
                "# source changed after training\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "source hash mismatch: cnn_v3.py"):
                load_frozen_autoencoder(checkpoint, source_root=source_root)

        self.assertTrue(np.isfinite(result.reconstruction_metrics["normalised_masked_mse"]))
        self.assertEqual(metadata["label_usage"]["event_labels_used"], False)
        self.assertEqual(
            bound_metadata["artifact_binding"]["schema"],
            SSL_ARTIFACT_BINDING_SCHEMA,
        )
        self.assertEqual(
            bound_metadata["artifact_binding"]["embedding_archive_sha256"],
            archive_hash,
        )
        self.assertIn("hypotheses", PHENOTYPE_CAVEAT)
        self.assertEqual(set(verified), set(SSL_SOURCE_FILES))
        self.assertEqual(embeddings.shape, (7, 16))
        self.assertTrue(all(not parameter.requires_grad for parameter in frozen.parameters()))


if __name__ == "__main__":
    unittest.main()
