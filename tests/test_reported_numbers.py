"""Check that every result table in README.md matches the tracked diagnostics.

Reports are graded artifacts, so a number that disagrees with the JSON file it
came from is a defect. These tests parse the Markdown tables and compare each
quoted value against the value recomputed from `analysis/diag/`, at the
precision the table is written to.
"""

import json
import math
import os
import re
import statistics
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAG = os.path.join(ROOT, "analysis", "diag")

# Half of the last printed digit: the largest error pure rounding can produce.
# The small slack absorbs binary floating-point representation of exact halves.
TOLERANCE = 0.0005 + 1e-9


def load_json(*parts):
    with open(os.path.join(DIAG, *parts), "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_markdown(name):
    with open(os.path.join(ROOT, name), "r", encoding="utf-8") as handle:
        return handle.read()


def parse_tables(text):
    """Return every Markdown table as a list of rows of cleaned cell strings."""
    tables, current = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if all(set(cell) <= set("-: ") and cell for cell in cells):
                continue  # alignment row
            current.append([re.sub(r"[*`¹]", "", cell).strip() for cell in cells])
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def find_row(text, label):
    """Return the cells of the unique table row whose first cell equals `label`."""
    matches = [row for table in parse_tables(text) for row in table if row[0] == label]
    if len(matches) != 1:
        raise AssertionError(
            f"expected exactly one table row labelled {label!r}, found {len(matches)}"
        )
    return matches[0]


class ReportedNumbersTest(unittest.TestCase):
    def assert_cell(self, row, index, expected, label):
        quoted = row[index]
        self.assertRegex(
            quoted, r"^-?\d+\.\d+$",
            f"{label}: cell {index} is {quoted!r}, not a decimal number",
        )
        self.assertAlmostEqual(
            float(quoted), expected, delta=TOLERANCE,
            msg=(
                f"{label}: README quotes {quoted} but the diagnostics give "
                f"{expected:.6f}"
            ),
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
                diag = load_json("qqp", filename)
                row = find_row(self.readme, label)
                self.assert_cell(row, 1, diag["D1"]["acc_tau0.5"], label)
                self.assert_cell(row, 2, diag["D3"]["paws_acc"], label)
                self.assert_cell(row, 3, diag["D4"]["flip_rate"], label)

    def test_ensemble_rows(self):
        diag = load_json("qqp", "final_ensemble_plain.json")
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
        diag = load_json("qqp", "final_ensemble_plain.json")["cross_fitted"]
        total = sum(fold["held_out_examples"] for fold in diag["folds"])
        weighted = sum(
            fold["held_out_accuracy"] * fold["held_out_examples"]
            for fold in diag["folds"]
        )
        self.assertAlmostEqual(diag["accuracy"], weighted / total, places=6)

    def test_ensemble_gain_matches_the_reported_interval(self):
        diag = load_json("qqp", "final_ensemble_plain.json")
        bootstrap = diag["paired_bootstrap_refit_vs_first_checkpoint"]
        low, high = bootstrap["ci95"]
        self.assertLess(low, bootstrap["mean_accuracy_difference"])
        self.assertLess(bootstrap["mean_accuracy_difference"], high)
        self.assertIn("[0.004, 0.008]", self.readme)
        self.assertAlmostEqual(low, 0.004, delta=TOLERANCE)
        self.assertAlmostEqual(high, 0.008, delta=TOLERANCE)

    def test_no_reported_run_used_official_test_labels(self):
        diag = load_json("qqp", "final_ensemble_plain.json")
        self.assertFalse(diag["protocol"]["official_test_labels_used"])


class BonusD2ResultsTest(ReportedNumbersTest):
    """The BONUS D.2 table quotes three-seed means of the multitask runs."""

    SEEDS = (11711, 42, 1234)
    ROWS = {
        "Baseline — shared encoder, proportional sampling": "mt-prop",
        "Improvement 1 — square-root task sampling": "mt-sqrt",
        "Improvement 2 — task-gated MMoE (submitted)": "mt-mmoe",
        "Sparse Mixtral-style MoE encoder (negative result)": "mt-smoe",
    }
    DEVIATIONS = {"mt-sqrt": 0.0002, "mt-prop": 0.0009, "mt-mmoe": 0.0039, "mt-smoe": 0.0026}

    def setUp(self):
        self.readme = read_markdown("README.md")
        self.runs = load_json("bonus_d2", "architecture_screen.json")["runs"]

    def mean_of(self, config, field):
        return statistics.mean(run["metrics"][field] for run in self.runs[config])

    def test_multitask_rows(self):
        for label, config in self.ROWS.items():
            with self.subTest(row=label):
                row = find_row(self.readme, label)
                self.assert_cell(row, 1, self.mean_of(config, "sst_accuracy"), label)
                self.assert_cell(row, 2, self.mean_of(config, "qqp_accuracy"), label)
                self.assert_cell(row, 3, self.mean_of(config, "sts_pearson"), label)
                self.assert_cell(row, 4, self.mean_of(config, "mean"), label)

    def test_single_task_control_row(self):
        label = "Three single-task models (mean of three)"
        row = find_row(self.readme, label)
        sst = self.mean_of("st-sst", "sst_accuracy")
        qqp = self.mean_of("st-qqp", "qqp_accuracy")
        sts = self.mean_of("st-sts", "sts_pearson")
        self.assert_cell(row, 1, sst, label)
        self.assert_cell(row, 2, qqp, label)
        self.assert_cell(row, 3, sts, label)
        self.assert_cell(row, 4, (sst + qqp + sts) / 3, label)

    def test_every_averaged_row_covers_all_three_seeds(self):
        for config in list(self.ROWS.values()) + ["st-sst", "st-qqp", "st-sts"]:
            with self.subTest(config=config):
                seeds = sorted(run["seed"] for run in self.runs[config])
                self.assertEqual(seeds, sorted(self.SEEDS))

    def test_quoted_standard_deviations(self):
        for config, quoted in self.DEVIATIONS.items():
            with self.subTest(config=config):
                means = [run["metrics"]["mean"] for run in self.runs[config]]
                self.assertAlmostEqual(
                    statistics.stdev(means), quoted, delta=0.00005 + 1e-9,
                    msg=f"{config}: README quotes a standard deviation of {quoted}",
                )

    def test_submitted_model_is_the_mmoe_checkpoint(self):
        final = load_json("bonus_d2", "final_metrics.json")
        self.assertIn("mt-mmoe", final["checkpoint"])
        self.assertFalse(final["official_test_labels_used"])

    def test_router_entropy_figures(self):
        """The balancing-weight bar chart must match the routing diagnostics.

        The reported figure is the mean router load entropy over every task and
        every MoE layer in the report, so it is recomputed here rather than
        taken from any single layer.
        """
        reports = {
            0.01: load_json("bonus_d2", "routing_smoe.json"),
            0.0: load_json("bonus_d2", "routing_smoe_noaux.json"),
        }
        optional = os.path.join(DIAG, "bonus_d2", "routing_smoe_aux001.json")
        if os.path.exists(optional):
            reports[0.001] = load_json("bonus_d2", "routing_smoe_aux001.json")

        entropies = {}
        for weight, diag in reports.items():
            self.assertAlmostEqual(
                diag["configuration"]["aux_weight"], weight, places=6,
                msg=f"routing report filed under weight {weight}",
            )
            values = [
                layer["load_entropy"]
                for task in diag["routing"].values()
                for layer in task.values()
            ]
            self.assertEqual(len(values), 12, "3 tasks x 4 MoE layers expected")
            entropies[weight] = statistics.mean(values)

        quoted = re.search(r"bar \[([0-9., ]+)\]", self.readme)
        self.assertIsNotNone(quoted, "router entropy bar chart missing from README")
        values = [float(v) for v in quoted.group(1).split(",")]
        order = sorted(entropies)  # ascending balancing weight, as plotted
        self.assertEqual(
            len(values), len(order),
            "the chart must plot exactly the balancing weights that were measured",
        )
        for got, weight in zip(values, order):
            with self.subTest(weight=weight):
                self.assertAlmostEqual(got, entropies[weight], delta=TOLERANCE)

    def test_routing_divergence_table(self):
        """The task-pair divergence table quotes the unbalanced router."""
        diag = load_json("bonus_d2", "routing_smoe_noaux.json")["routing_divergence"]
        expected = {
            ("SST vs QQP", "sst__qqp"),
            ("SST vs STS", "sst__sts"),
            ("QQP vs STS", "qqp__sts"),
        }
        readme = read_markdown("README.md")
        for label, key in expected:
            with self.subTest(pair=label):
                row = find_row(readme, label)
                self.assert_cell(row, 1, diag["bert.bert_layers.10.moe"][key], label)
                self.assert_cell(row, 2, diag["bert.bert_layers.11.moe"][key], label)

    # Balancing weight -> the routing report that measures it.
    ROUTING_REPORTS = {
        0.0: "routing_smoe_noaux.json",
        0.001: "routing_smoe_aux001.json",
        0.01: "routing_smoe.json",
    }
    # Balancing weight -> its row label in the mechanism table.
    ROUTING_ROWS = {
        0.0: "None (0)",
        0.001: "Light (0.001)",
        0.01: "Switch default (0.01)",
    }

    def test_expert_masking_table(self):
        """The 'maskings that help' column must match the ablation reports."""
        readme = read_markdown("README.md")
        expected = {0.0: 1, 0.001: 1, 0.01: 5}
        for weight, filename in self.ROUTING_REPORTS.items():
            with self.subTest(weight=weight):
                ablation = load_json("bonus_d2", filename)["expert_ablation"]
                self.assertEqual(len(ablation), 8, "eight experts expected")
                helped = sum(1 for entry in ablation if entry["mean_drop"] < 0)
                self.assertEqual(
                    helped, expected[weight],
                    f"README quotes {expected[weight]} of 8 helpful maskings at "
                    f"balancing weight {weight}",
                )
                row = find_row(readme, self.ROUTING_ROWS[weight])
                self.assertEqual(row[3], f"{helped} of 8")

    def test_balancing_weight_summary_table(self):
        """Entropy and divergence columns must come from the tracked reports."""
        readme = read_markdown("README.md")
        for weight, filename in self.ROUTING_REPORTS.items():
            with self.subTest(weight=weight):
                diag = load_json("bonus_d2", filename)
                row = find_row(readme, self.ROUTING_ROWS[weight])
                entropy = statistics.mean(
                    layer["load_entropy"]
                    for task in diag["routing"].values()
                    for layer in task.values()
                )
                self.assert_cell(row, 1, entropy, f"weight {weight} entropy")
                self.assert_cell(
                    row, 2,
                    diag["routing_divergence"]["bert.bert_layers.11.moe"]["sst__qqp"],
                    f"weight {weight} divergence",
                )

    def test_load_entropy_is_monotone_in_the_balancing_weight(self):
        """The reported mechanism is a monotone response, so assert it directly."""
        entropies = []
        for weight in sorted(self.ROUTING_REPORTS):
            diag = load_json("bonus_d2", self.ROUTING_REPORTS[weight])
            entropies.append(
                statistics.mean(
                    layer["load_entropy"]
                    for task in diag["routing"].values()
                    for layer in task.values()
                )
            )
        self.assertEqual(
            entropies, sorted(entropies),
            "README claims load entropy rises monotonically with the balancing weight",
        )
        self.assertLess(entropies[-1], math.log(8) + 1e-9, "ln(8) is the uniform ceiling")


if __name__ == "__main__":
    unittest.main()
