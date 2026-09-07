"""Check the QQP result tables in README.md against the tracked diagnostics."""

import unittest

from tests.report_tables import (
    QQP_TASK,
    TOLERANCE,
    ReportedNumbersTest,
    find_row,
    load_json,
    read_markdown,
)


class QQPResultsTest(ReportedNumbersTest):
    """The QQP table quotes accuracy, PAWS accuracy and swap flip rate."""

    # README row label -> the diagnostic file it is computed from.
    ROWS = {
        "Baseline (Part 1 additive bi-encoder)": "part1.json",
        "Improvement 1 — cross-encoder": "e1b.json",
        "Improvement 2 — cross-encoder + swap augmentation": "e3.json",
        "Improvement 3 — swap + R-Drop (α=0.5)": "rd05.json",
        "Improvement 4 — swap + 10% PAWS replay": "paws10.json",
        "Improvement 5 — swap + 20% PAWS replay": "paws20.json",
    }

    def setUp(self):
        self.readme = read_markdown("README.md")

    def test_single_model_rows(self):
        for label, filename in self.ROWS.items():
            with self.subTest(row=label):
                diag = load_json(QQP_TASK, filename)
                row = find_row(self.readme, label)
                self.assert_cell(row, 1, diag["D1"]["acc_tau0.5"], label)
                self.assert_cell(row, 2, diag["D3"]["paws_acc"], label)
                self.assert_cell(row, 3, diag["D4"]["flip_rate"], label)

    def test_ensemble_rows(self):
        diag = load_json(QQP_TASK, "final_ensemble_plain.json")
        cross_fitted = "Improvement 6 — five-model ensemble, cross-fitted estimate"
        refit = "Improvement 6 — five-model ensemble, development refit"
        self.assert_cell(
            find_row(self.readme, cross_fitted), 1,
            diag["cross_fitted"]["accuracy"], cross_fitted,
        )
        self.assert_cell(
            find_row(self.readme, refit), 1,
            diag["refit_on_all_dev"]["accuracy_at_selected_threshold"], refit,
        )

    def test_cross_fitted_accuracy_is_the_mean_over_folds(self):
        diag = load_json(QQP_TASK, "final_ensemble_plain.json")["cross_fitted"]
        total = sum(fold["held_out_examples"] for fold in diag["folds"])
        weighted = sum(
            fold["held_out_accuracy"] * fold["held_out_examples"]
            for fold in diag["folds"]
        )
        self.assertAlmostEqual(diag["accuracy"], weighted / total, places=6)

    def test_ensemble_gain_matches_the_reported_interval(self):
        diag = load_json(QQP_TASK, "final_ensemble_plain.json")
        bootstrap = diag["paired_bootstrap_refit_vs_first_checkpoint"]
        low, high = bootstrap["ci95"]
        self.assertLess(low, bootstrap["mean_accuracy_difference"])
        self.assertLess(bootstrap["mean_accuracy_difference"], high)
        self.assertIn("[0.004, 0.008]", self.readme)
        self.assertAlmostEqual(low, 0.004, delta=TOLERANCE)
        self.assertAlmostEqual(high, 0.008, delta=TOLERANCE)

    def test_no_reported_run_used_official_test_labels(self):
        diag = load_json(QQP_TASK, "final_ensemble_plain.json")
        self.assertFalse(diag["protocol"]["official_test_labels_used"])


if __name__ == "__main__":
    unittest.main()
