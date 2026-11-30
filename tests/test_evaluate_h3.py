"""Scientific invariants and synthetic integration checks; no benchmark download."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

import evaluate_h3 as h3


class TinyClassifier(nn.Module):
    def __init__(self, prediction=0):
        super().__init__()
        self.head = nn.Linear(3, 100)
        self.inputs = []
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.bias[prediction] = 1

    def forward(self, images):
        self.inputs.append(images)
        return self.head(images.mean(dim=(2, 3)))


class CleanFixture:
    targets = [0] * 10000

    def __len__(self):
        return 10000

    def __getitem__(self, index):
        return torch.zeros(3, 32, 32), 0


def condition_rows(seed=1):
    rows = [dict(training_seed=seed, corruption="clean", severity=0, n_images=10000,
                 sam_accuracy=80., fsam_accuracy=81.)]
    for corruption in h3.CORRUPTIONS:
        for severity in h3.SEVERITIES:
            rows.append(dict(training_seed=seed, corruption=corruption, severity=severity,
                             n_images=10000, sam_accuracy=10.+severity, fsam_accuracy=12.+severity))
    return rows


class H3Tests(unittest.TestCase):
    def test_severity_blocks_are_selected_before_sample_truncation(self):
        # Small spatial dimensions suffice to verify the official 10000-image block indexing.
        images = np.zeros((50000, 1, 1, 3), dtype=np.uint8)
        images[10000] = 255
        first = h3.CorruptionDataset(images, [7]*10000, 1, 3)
        second = h3.CorruptionDataset(images, [7]*10000, 2, 3)
        self.assertEqual(len(second), 3)
        self.assertEqual(first[0][0].max().item(), 0)
        self.assertEqual(second[0][0].min().item(), 1)
        self.assertEqual(second[0][1], 7)
        self.assertEqual(second[0][0].shape, (3, 1, 1))

    def test_label_alignment_and_benchmark_shape_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for corruption in h3.CORRUPTIONS:
                (root / f"{corruption}.npy").touch()
            (root / "labels.npy").touch()
            labels = np.tile(np.arange(10000) % 100, 5)
            pixels = np.broadcast_to(np.uint8(0), (50000, 32, 32, 3))
            def load(path, **kwargs):
                return labels if Path(path).name == "labels.npy" else pixels
            with patch.object(h3.np, "load", side_effect=load):
                arrays, hashes = h3.load_benchmark(root, labels[:10000])
                self.assertEqual(len(arrays), 15)
                self.assertEqual(len(hashes), 16)
                labels[10000] = 99
                with self.assertRaisesRegex(ValueError, "test order"):
                    h3.load_benchmark(root, labels[:10000])
                labels[10000] = 0
                pixels = np.zeros((5, 32, 32, 3), dtype=np.uint8)
                with self.assertRaisesRegex(ValueError, "shape"):
                    h3.load_benchmark(root, labels[:10000])

    def test_pair_receives_identical_normalized_inputs_and_counts_last_batch(self):
        images = torch.full((3, 3, 4, 4), .5)
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 0, 1])), batch_size=2)
        models = TinyClassifier(0), TinyClassifier(0)
        counts, total = h3.evaluate_pair(models, loader, torch.device("cpu"))
        self.assertEqual((counts, total), ([2, 2], 3))
        for a, b in zip(models[0].inputs, models[1].inputs):
            self.assertIs(a, b)
            self.assertFalse(a.requires_grad)
        torch.testing.assert_close(models[0].inputs[0], transforms.Normalize(h3.MEAN, h3.STD)(images[:2]))

    def test_endpoint_equally_weights_75_conditions_and_excludes_clean(self):
        result = h3.summarize_pairs(condition_rows())[0]
        self.assertEqual(result["sam_corrupted"], 13)
        self.assertEqual(result["fsam_corrupted"], 15)
        self.assertEqual(result["fsam_minus_sam"], 2)
        self.assertEqual(result["sam_drop"], 67)
        self.assertEqual(result["fsam_drop"], 66)
        self.assertEqual(result["drop_advantage"], 1)

    def test_missing_or_duplicate_conditions_are_rejected(self):
        rows = condition_rows()
        with self.assertRaisesRegex(ValueError, "75 corruption"):
            h3.summarize_pairs(rows[:-1])
        rows[-1] = rows[-2]
        with self.assertRaisesRegex(ValueError, "75 corruption"):
            h3.summarize_pairs(rows)

    def test_paired_interval_uses_training_pairs_and_correct_t_critical_value(self):
        interval = h3.paired_interval([1., 2., 3., 4., 5.])
        # Known t(4) critical value gives 3 ± 1.963243... for these five differences.
        self.assertAlmostEqual(interval["ci95_low_pp"], 1.03675684, places=6)
        self.assertAlmostEqual(interval["ci95_high_pp"], 4.96324316, places=6)
        self.assertEqual(interval["statistical_direction"], "supports_H3")
        self.assertEqual(h3.paired_interval([-1., -2., -3., -4., -5.])["statistical_direction"], "opposes_H3")
        self.assertEqual(h3.paired_interval([-2., -1., 0., 1., 2.])["statistical_direction"], "inconclusive")
        self.assertIsNone(h3.paired_interval([1.])["ci95_low_pp"])
        self.assertIsNone(h3.paired_interval([1.]*5)["ci95_low_pp"])

    def test_subsets_and_incomplete_training_replications_cannot_confirm_h3(self):
        pairs = []
        for seed in range(1, 6):
            row = h3.summarize_pairs(condition_rows(seed))[0]
            row["fsam_minus_sam"] = float(seed)
            pairs.append(row)
        self.assertEqual(h3.study_summary(pairs, 10000)["decision"], "supports_H3")
        self.assertEqual(h3.study_summary(pairs, 32)["decision"], "preliminary_or_smoke_test")
        self.assertEqual(h3.study_summary(pairs[:4], 10000)["decision"], "preliminary_or_smoke_test")

    def test_manifest_resolves_relative_paths_and_rejects_checkpoint_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sam.th").write_bytes(b"distinct sam checkpoint")
            (root / "fsam.th").write_bytes(b"distinct fsam checkpoint")
            manifest = root / "pairs.csv"
            manifest.write_text("training_seed,sam,fsam\n1,sam.th,fsam.th\n")
            self.assertEqual(h3.read_pairs(manifest)[0]["sam"]["path"], str(root / "sam.th"))
            (root / "copy.th").write_bytes((root / "sam.th").read_bytes())
            manifest.write_text("training_seed,sam,fsam\n1,sam.th,copy.th\n")
            with self.assertRaisesRegex(ValueError, "reuse"):
                h3.read_pairs(manifest)
            manifest.write_text("training_seed,sam,fsam\n1,sam.th,fsam.th\n1,sam.th,fsam.th\n")
            with self.assertRaisesRegex(ValueError, "distinct"):
                h3.read_pairs(manifest)

    def test_checkpoint_loading_is_strict_and_supports_dataparallel(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.th"
            original = TinyClassifier(0)
            torch.save({"state_dict": {"module."+k: v for k, v in original.state_dict().items()}}, path)
            with patch.object(h3, "get_model", side_effect=lambda args: TinyClassifier()):
                loaded = h3.load_model(path, torch.device("cpu"))
            self.assertFalse(loaded.training)
            torch.testing.assert_close(loaded.head.bias, original.head.bias)
            torch.save({"state_dict": nn.Linear(1, 2).state_dict()}, path)
            with patch.object(h3, "get_model", return_value=TinyClassifier()):
                with self.assertRaises(RuntimeError):
                    h3.load_model(path, torch.device("cpu"))

    def test_synthetic_end_to_end_smoke_writes_all_conditions_and_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method, prediction in (("sam", 0), ("fsam", 1)):
                torch.save({"state_dict": TinyClassifier(prediction).state_dict()}, root / f"{method}.th")
            (root / "pairs.csv").write_text("training_seed,sam,fsam\n1,sam.th,fsam.th\n")
            (root / "cifar-100-python").mkdir()
            (root / "cifar-100-python/test").write_bytes(b"synthetic clean fixture")
            pixels = np.broadcast_to(np.uint8(0), (50000, 32, 32, 3))
            arrays = {corruption: pixels for corruption in h3.CORRUPTIONS}
            output = root / "output"
            with (patch.object(h3.datasets, "CIFAR100", return_value=CleanFixture()),
                  patch.object(h3, "load_benchmark", return_value=(arrays, {"fixture": "synthetic"})),
                  patch.object(h3, "get_model", side_effect=lambda args: TinyClassifier()),
                  contextlib.redirect_stdout(io.StringIO())):
                h3.main(["--pairs", str(root / "pairs.csv"), "--corruption-root", str(root),
                         "--clean-root", str(root), "--output-dir", str(output), "--device", "cpu",
                         "--max-samples", "3", "--batch-size", "2", "--threads", "1", "--no-plots"])
            with (output / "condition_results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 76)
            self.assertTrue(all(int(row["n_images"]) == 3 for row in rows))
            self.assertTrue(all(float(row["sam_accuracy"]) == 100 for row in rows))
            self.assertTrue(all(float(row["fsam_accuracy"]) == 0 for row in rows))
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["primary_endpoint"]["mean_difference_pp"], -100)
            self.assertEqual(summary["decision"], "preliminary_or_smoke_test")
            self.assertIsNone(summary["primary_endpoint"]["ci95_low_pp"])
            self.assertEqual(json.loads((output / "metadata.json").read_text())["status"], "complete")
            self.assertIn("preliminary_or_smoke_test", (output / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
