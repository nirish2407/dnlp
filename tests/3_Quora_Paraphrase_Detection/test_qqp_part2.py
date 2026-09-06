"""Unit tests for the QQP Part 2 objectives, ensembling, and submission rules."""

import importlib
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

# The analysis packages are named after their README section number, which is
# not a valid Python identifier, so they are imported by name rather than with
# an import statement.
_ensemble = importlib.import_module(
    "analysis.3_Quora_Paraphrase_Detection.qqp_ensemble"
)
cross_fitted_selection = _ensemble.cross_fitted_selection
greedy_ensemble = _ensemble.greedy_ensemble
optimal_threshold = _ensemble.optimal_threshold
paired_bootstrap = _ensemble.paired_bootstrap
from multitask_training import (
    binary_rdrop_loss,
    load_paws_train,
    pearson_distance,
    symmetric_bernoulli_kl,
)
from prepare_submit import validate_prediction


class RegularizerTests(unittest.TestCase):
    def test_symmetric_kl_is_zero_for_identical_logits(self):
        logits = torch.tensor([-2.0, 0.0, 3.0])
        result = symmetric_bernoulli_kl(logits, logits)
        self.assertTrue(torch.allclose(result, torch.zeros_like(result), atol=1e-7))

    def test_symmetric_kl_is_positive_for_different_logits(self):
        result = symmetric_bernoulli_kl(
            torch.tensor([-3.0, 2.0]), torch.tensor([3.0, -2.0])
        )
        self.assertTrue(torch.all(result > 0))

    def test_rdrop_reduces_to_bce_for_identical_passes(self):
        logits = torch.tensor([-0.5, 1.5], requires_grad=True)
        labels = torch.tensor([0.0, 1.0])
        actual = binary_rdrop_loss(logits, logits, labels, alpha=0.5)
        expected = F.binary_cross_entropy_with_logits(logits, labels)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7))
        actual.backward()
        self.assertIsNotNone(logits.grad)

    def test_pearson_distance_tracks_affine_correlation(self):
        targets = torch.tensor([0.0, 1.0, 2.0, 3.0])
        same_order = targets * 2.0 + 5.0
        reverse_order = -targets
        self.assertAlmostEqual(pearson_distance(same_order, targets).item(), 0.0, places=6)
        self.assertAlmostEqual(pearson_distance(reverse_order, targets).item(), 2.0, places=6)


class EnsembleSelectionTests(unittest.TestCase):
    def test_exact_threshold_respects_probability_ties(self):
        probabilities = torch.tensor([0.9, 0.8, 0.8, 0.1]).numpy()
        labels = torch.tensor([1, 1, 0, 0]).numpy()
        threshold, accuracy = optimal_threshold(probabilities, labels)
        predictions = (probabilities >= threshold).astype(int)
        self.assertAlmostEqual(accuracy, (predictions == labels).mean())
        self.assertEqual(predictions[1], predictions[2])

    def test_greedy_ensemble_can_combine_complementary_members(self):
        labels = torch.tensor([0, 0, 1, 1]).numpy()
        probabilities = torch.tensor(
            [
                [0.1, 0.7, 0.8, 0.9],
                [0.2, 0.3, 0.4, 0.8],
            ]
        ).numpy()
        selected, threshold, accuracy = greedy_ensemble(probabilities, labels, [0, 1])
        predictions = (probabilities[selected].mean(axis=0) >= threshold).astype(int)
        self.assertAlmostEqual(accuracy, (predictions == labels).mean())
        self.assertGreaterEqual(accuracy, 0.75)

    def test_cross_fitting_predicts_every_example_once(self):
        labels = torch.tensor([0, 1] * 10).numpy()
        probabilities = torch.stack(
            [
                torch.linspace(0.05, 0.95, 20),
                torch.tensor(labels, dtype=torch.float) * 0.8 + 0.1,
            ]
        ).numpy()
        predictions, reports = cross_fitted_selection(
            probabilities, labels, ["weak", "strong"], folds=5, seed=7, max_members=0
        )
        self.assertEqual(len(predictions), len(labels))
        self.assertEqual(sum(report["held_out_examples"] for report in reports), len(labels))
        self.assertTrue(set(predictions).issubset({0, 1}))

    def test_bootstrap_never_reports_impossible_zero_p_value(self):
        labels = torch.tensor([0, 1] * 20).numpy()
        perfect = labels.copy()
        wrong = 1 - labels
        report = paired_bootstrap(perfect, wrong, labels, samples=100, seed=7)
        self.assertGreater(report["two_sided_p"], 0.0)


class DataAndSubmissionSafetyTests(unittest.TestCase):
    def test_paws_loader_rejects_validation_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paws_wiki_validation.tsv"
            path.write_text("sentence1\tsentence2\tlabel\nx\ty\t0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_paws_train(str(path))

    def test_submission_validator_accepts_course_writer_format(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "test.csv"
            output = Path(directory) / "prediction.csv"
            source.write_text("id,sentence\nA,first\nB,second\n", encoding="utf-8")
            output.write_text(
                "id,Predicted_Is_Paraphrase\na\t1\nb\t0\n", encoding="utf-8"
            )
            validate_prediction(str(output), "Predicted_Is_Paraphrase", str(source))

    def test_submission_validator_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "test.csv"
            output = Path(directory) / "prediction.csv"
            source.write_text("id,sentence\na,first\nb,second\n", encoding="utf-8")
            output.write_text(
                "id,Predicted_Is_Paraphrase\na\t1\na\t0\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate IDs"):
                validate_prediction(str(output), "Predicted_Is_Paraphrase", str(source))


if __name__ == "__main__":
    unittest.main()
