import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler

from training_v3 import (
    LoaderBundle,
    METRIC_DEFINITIONS,
    ShotSplit,
    TrainingConfig,
    _interval_metrics,
    calibrated_probabilities_from_logits,
    event_metrics_by_shot,
    event_interval_metrics_from_centres,
    fit_platt_score_calibration,
    grouped_shot_split,
    intervals_from_centre_predictions,
    make_grouped_dataloaders,
    run_epoch_global,
    seed_everything,
    select_threshold_on_calibration,
    shot_cluster_bootstrap_event_metrics,
    shot_cluster_bootstrap_window_metrics,
    train_cnn_v3,
)


class _InputIsLogit(nn.Module):
    def forward(self, features):
        return features[:, 0]


class _TinyLogitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        with torch.no_grad():
            self.linear.weight.fill_(1.0)
            self.linear.bias.zero_()

    def forward(self, features):
        return self.linear(features).squeeze(-1)


class _CountingDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.access_count = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        self.access_count += 1
        return self.features[index], self.labels[index]


class TrainingV3Tests(unittest.TestCase):
    def test_seed_and_grouped_split_are_deterministic_and_disjoint(self):
        window_shots = np.repeat([f"shot_{index}" for index in range(10)], 3)
        first = grouped_shot_split(window_shots, seed=17)
        second = grouped_shot_split(window_shots[::-1], seed=17)
        self.assertEqual(first, second)
        self.assertEqual(
            set(first.train) | set(first.calibration) | set(first.test),
            set(window_shots),
        )
        self.assertFalse(set(first.train) & set(first.calibration))
        self.assertFalse(set(first.train) & set(first.test))
        self.assertFalse(set(first.calibration) & set(first.test))

        seed_everything(91)
        values_one = (random.random(), np.random.random(), torch.rand(()).item())
        seed_everything(91)
        values_two = (random.random(), np.random.random(), torch.rand(()).item())
        self.assertEqual(values_one, values_two)

    def test_loaders_keep_accepted_corpus_prevalence_and_one_fixed_pos_weight(self):
        split = ShotSplit(
            train=("train_shot",),
            calibration=("calibration_shot",),
            test=("test_shot",),
        )
        shots = np.array(
            ["train_shot"] * 6
            + ["calibration_shot"] * 4
            + ["test_shot"] * 4
        )
        labels = np.array(
            [1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0],
            dtype=np.float32,
        )
        features = np.zeros((len(labels), 2, 8, 11), dtype=np.float32)
        centre_times = np.arange(len(labels), dtype=np.float64) * 0.001

        loaders = make_grouped_dataloaders(
            features,
            labels,
            shots,
            split,
            centre_times=centre_times,
            batch_size=3,
            seed=5,
            augment_train=False,
        )

        # Four negatives and two positives in training: no resampling, weight=2.
        self.assertEqual(len(loaders.train.dataset), 6)
        self.assertEqual(int(loaders.train.dataset.labels.sum()), 2)
        self.assertAlmostEqual(loaders.pos_weight, 2.0)
        self.assertNotIsInstance(loaders.train.sampler, WeightedRandomSampler)
        self.assertEqual(loaders.counts["train"], {"windows": 6, "positive": 2, "negative": 4})
        np.testing.assert_array_equal(
            loaders.test_shot_names, np.array(["test_shot"] * 4)
        )

    def test_epoch_metrics_are_global_not_batch_averages(self):
        # Batch 1 has F1=.5 and the one-sample final batch has F1=0.  Their
        # unweighted mean would be .25, while the correct global F1 is .5.
        logits = torch.tensor([10.0, 10.0, -10.0, -10.0, -10.0]).reshape(-1, 1)
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=4, shuffle=False)

        output = run_epoch_global(
            _InputIsLogit(), loader, device="cpu", pos_weight=1.0
        )

        self.assertAlmostEqual(output.metrics["precision"], 0.5)
        self.assertAlmostEqual(output.metrics["recall"], 0.5)
        self.assertAlmostEqual(output.metrics["f1"], 0.5)
        self.assertAlmostEqual(output.metrics["auprc"], 0.45, places=6)
        self.assertAlmostEqual(output.metrics["auroc"], 3.5 / 6.0, places=6)

    def test_threshold_selection_uses_calibration_logits(self):
        logits = np.array([-3.0, -2.0, 0.4, 0.5])
        labels = np.array([0, 0, 1, 1])
        selection = select_threshold_on_calibration(logits, labels)

        self.assertAlmostEqual(selection.metrics["f1"], 1.0)
        self.assertEqual(selection.n_calibration_windows, 4)
        self.assertEqual(selection.objective, "f1")
        self.assertAlmostEqual(selection.threshold, 1.0 / (1.0 + np.exp(-0.4)))

    def test_platt_mapping_corrects_shifted_cost_sensitive_scores(self):
        logits = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
        labels = np.array([0, 0, 0, 1, 1, 1])
        fitted = fit_platt_score_calibration(logits, labels)
        raw = calibrated_probabilities_from_logits(logits)
        calibrated = calibrated_probabilities_from_logits(
            logits, slope=fitted.slope, intercept=fitted.intercept
        )

        self.assertGreater(fitted.slope, 0.0)
        self.assertTrue(np.all(np.diff(calibrated) > 0.0))
        self.assertLess(
            np.mean((calibrated - labels) ** 2),
            np.mean((raw - labels) ** 2),
        )

    def test_test_loader_is_touched_once_after_early_stopping_and_threshold(self):
        train_dataset = TensorDataset(
            torch.tensor([[-2.0], [-1.0], [1.0], [2.0]]),
            torch.tensor([0.0, 0.0, 1.0, 1.0]),
        )
        calibration_dataset = TensorDataset(
            torch.tensor([[-1.5], [-0.5], [0.5], [1.5]]),
            torch.tensor([0.0, 0.0, 1.0, 1.0]),
        )
        test_dataset = _CountingDataset(
            [[-0.75], [0.75]],
            [0.0, 1.0],
        )
        split = ShotSplit(("train",), ("calibration",), ("test",))
        loaders = LoaderBundle(
            train=DataLoader(train_dataset, batch_size=2, shuffle=False),
            calibration=DataLoader(calibration_dataset, batch_size=2, shuffle=False),
            test=DataLoader(test_dataset, batch_size=1, shuffle=False),
            pos_weight=1.0,
            split=split,
            counts={
                "train": {"windows": 4, "positive": 2, "negative": 2},
                "calibration": {"windows": 4, "positive": 2, "negative": 2},
                "test": {"windows": 2, "positive": 1, "negative": 1},
            },
            calibration_shot_names=np.array(["calibration"] * 4),
            test_shot_names=np.array(["test"] * 2),
            calibration_plasma_on=np.array([False, True, True, False]),
            test_plasma_on=np.array([True, True]),
        )
        config = TrainingConfig(
            seed=23,
            max_epochs=5,
            patience=1,
            learning_rate=1e-3,
            weight_decay=0.0,
            gradient_clip_norm=None,
            calibration_monitor="auprc",
            device="cpu",
        )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "cnn_v3.pt"
            result = train_cnn_v3(
                loaders,
                preprocessing_config={"baseline_end_s": 0.0, "scale_percentile": 95.0},
                window_config={"window_ms": 6.0, "stride_ms": 0.25},
                training_config=config,
                model=_TinyLogitModel(),
                checkpoint_path=checkpoint_path,
                source_provenance={"source_sha256": {"training_v3.py": "abc"}},
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # Calibration AP is already perfect, so epoch 2 triggers patience=1.
        self.assertEqual(len(result.history), 2)
        self.assertEqual(test_dataset.access_count, len(test_dataset))
        metadata = result.checkpoint_metadata
        self.assertEqual(metadata["split_shot_names"], split.as_dict())
        self.assertEqual(metadata["seed"], 23)
        self.assertEqual(metadata["decision_threshold"], result.threshold)
        self.assertEqual(metadata["threshold_selection"]["split"], "calibration")
        self.assertEqual(metadata["threshold_selection"]["window_scope"], "plasma_on")
        self.assertFalse(metadata["test_used_for_model_or_threshold_selection"])
        self.assertEqual(metadata["preprocessing_config"]["scale_percentile"], 95.0)
        self.assertEqual(metadata["window_config"]["stride_ms"], 0.25)
        self.assertEqual(metadata["metric_definitions"], METRIC_DEFINITIONS)
        self.assertEqual(metadata["runtime_provenance"]["resolved_device"], "cpu")
        self.assertEqual(
            metadata["source_provenance"]["source_sha256"]["training_v3.py"],
            "abc",
        )
        self.assertEqual(checkpoint["metadata"], metadata)
        self.assertEqual(result.calibration_metrics["primary_window_scope"], "plasma_on")
        self.assertEqual(result.calibration_metrics["scope_metrics"]["plasma_on"]["n"], 2.0)
        self.assertEqual(result.calibration_metrics["scope_metrics"]["all_valid"]["n"], 4.0)
        self.assertEqual(result.test_metrics["primary_window_scope"], "plasma_on")
        self.assertEqual(result.test_metrics["scope_metrics"]["plasma_on"]["n"], 2.0)
        self.assertEqual(metadata["score_calibration"]["fit_window_scope"], "plasma_on")

    def test_event_interval_matching_and_duration_iou(self):
        centre_times = np.arange(10, dtype=np.float64) * 0.1
        labels = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0], dtype=bool)
        predictions = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 1], dtype=bool)

        metrics = event_interval_metrics_from_centres(
            centre_times,
            predictions,
            labels,
            iou_threshold=0.5,
        )

        self.assertEqual(metrics["n_true_events"], 2)
        self.assertEqual(metrics["n_predicted_events"], 2)
        self.assertEqual(metrics["n_matched_events"], 2)
        self.assertAlmostEqual(metrics["event_precision"], 1.0)
        self.assertAlmostEqual(metrics["event_recall"], 1.0)
        self.assertAlmostEqual(metrics["event_f1"], 1.0)
        self.assertAlmostEqual(metrics["mean_matched_iou"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["duration_iou"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["onset_mae_s"], 0.0)

    def test_event_matching_maximizes_cardinality_before_iou(self):
        # Greedy descending-IoU matching takes the perfect middle edge and
        # returns one match. The cardinality-optimal assignment has two matches.
        metrics = _interval_metrics(
            predicted=[(0.0, 1.0), (0.0, 2.0)],
            truth=[(0.0, 2.0), (0.0, 4.0)],
            iou_threshold=0.5,
        )

        self.assertEqual(metrics["n_matched_events"], 2)
        self.assertEqual(metrics["event_f1"], 1.0)
        self.assertEqual(sorted(metrics["matched_ious"]), [0.5, 0.5])

    def test_prediction_duration_filter_never_deletes_short_truth(self):
        centre_times = np.arange(6, dtype=np.float64) * 0.001
        labels = np.array([0, 0, 1, 0, 0, 0], dtype=bool)
        predictions = np.zeros_like(labels)

        metrics = event_interval_metrics_from_centres(
            centre_times,
            predictions,
            labels,
            centre_step_s=0.001,
            min_duration_s=0.002,
            iou_threshold=0.5,
        )

        self.assertEqual(metrics["n_true_events"], 1)
        self.assertEqual(metrics["n_predicted_events"], 0)
        self.assertEqual(metrics["event_recall"], 0.0)
        self.assertEqual(metrics["truth_minimum_duration_s"], 0.0)

    def test_prediction_duration_filter_keeps_exact_boundary_with_offset(self):
        centre_times = 0.020 + np.arange(4, dtype=np.float64) * 0.00025
        intervals = intervals_from_centre_predictions(
            centre_times,
            np.ones(4, dtype=bool),
            centre_step_s=0.00025,
            min_duration_s=0.001,
        )

        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(intervals[0][1] - intervals[0][0], 0.001)

    def test_window_uncertainty_resamples_complete_shots_deterministically(self):
        probabilities = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3])
        labels = np.array([1, 1, 0, 0, 1, 0])
        shots = np.array(["a", "a", "b", "b", "c", "c"])
        first = shot_cluster_bootstrap_window_metrics(
            probabilities,
            labels,
            shots,
            threshold=0.5,
            n_bootstrap=30,
            seed=17,
        )
        second = shot_cluster_bootstrap_window_metrics(
            probabilities,
            labels,
            shots,
            threshold=0.5,
            n_bootstrap=30,
            seed=17,
        )

        self.assertEqual(first, second)
        self.assertEqual(first["resampling_unit"], "shot")
        self.assertEqual(first["shots"], 3)
        self.assertEqual(first["metrics"]["f1"]["requested_replicates"], 30)

    def test_macro_event_f1_excludes_empty_empty_shots(self):
        centre_times = np.tile(np.arange(3, dtype=np.float64) * 0.1, 2)
        shot_names = np.array(["empty"] * 3 + ["missed"] * 3)
        labels = np.array([0, 0, 0, 0, 1, 0], dtype=bool)
        predictions = np.zeros(6, dtype=bool)

        metrics = event_metrics_by_shot(
            centre_times, predictions, labels, shot_names, centre_step_s=0.1
        )["aggregate"]

        self.assertEqual(metrics["macro_event_shots"], 1)
        self.assertEqual(metrics["macro_event_f1"], 0.0)

    def test_event_bootstrap_excludes_empty_empty_replicates(self):
        empty = _interval_metrics([], [], iou_threshold=0.5)
        missed = _interval_metrics([], [(0.0, 1.0)], iou_threshold=0.5)

        uncertainty = shot_cluster_bootstrap_event_metrics(
            {"empty": empty, "missed": missed},
            n_bootstrap=200,
            seed=9,
        )

        f1_interval = uncertainty["metrics"]["event_f1"]
        self.assertLess(f1_interval["valid_replicates"], 200)
        self.assertGreater(f1_interval["valid_replicates"], 0)
        self.assertEqual(f1_interval["ci_low"], 0.0)
        self.assertEqual(f1_interval["ci_high"], 0.0)
        self.assertEqual(
            uncertainty["metrics"]["duration_iou"]["valid_replicates"],
            f1_interval["valid_replicates"],
        )


if __name__ == "__main__":
    unittest.main()
