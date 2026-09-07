"""Check the BONUS D.2 result tables in README.md against the tracked diagnostics."""

import math
import os
import re
import statistics
import unittest

from tests.report_tables import (
    BONUS_TASK,
    TOLERANCE,
    ReportedNumbersTest,
    diag_dir,
    find_row,
    load_json,
    read_markdown,
)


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
        self.runs = load_json(BONUS_TASK, "architecture_screen.json")["runs"]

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

    # Per-seed values are quoted to four decimals, so they must match the run
    # they came from exactly, not merely to the three-decimal tolerance the
    # aggregate tables use. Two wrong cells survived here until this check.
    SEED_TOLERANCE = 0.00005 + 1e-9
    CHART_ORDER = ("mt-prop", "mt-sqrt", "mt-mmoe",
                   "mt-smoe", "mt-smoe-aux001", "mt-smoe-noaux")

    def seed_mean(self, config, seed):
        return next(r["metrics"]["mean"] for r in self.runs[config] if r["seed"] == seed)

    def test_per_seed_chart_matches_every_run(self):
        for seed in self.SEEDS:
            quoted = re.search(r'line "seed %d" \[([\d., ]+)\]' % seed, self.readme)
            self.assertIsNotNone(quoted, f"no chart line for seed {seed}")
            values = [float(v) for v in quoted.group(1).split(",")]
            self.assertEqual(len(values), len(self.CHART_ORDER))
            for config, value in zip(self.CHART_ORDER, values):
                with self.subTest(seed=seed, config=config):
                    self.assertAlmostEqual(
                        value, self.seed_mean(config, seed), delta=self.SEED_TOLERANCE,
                        msg=f"chart quotes {value} for {config} at seed {seed}",
                    )

    def test_per_seed_tables_match_every_run(self):
        """Both README tables that break a configuration out by seed."""
        rows = {
            "Proportional": "mt-prop",
            "Square-root": "mt-sqrt",
            "0.01 (Switch default)": "mt-smoe",
            "0.001": "mt-smoe-aux001",
            "0": "mt-smoe-noaux",
        }
        for label, config in rows.items():
            with self.subTest(row=label):
                row = find_row(self.readme, label)
                # Skip the row label, which is itself numeric for the balancing
                # weights, and drop the trailing "mean ± sd" cell.
                numbers = [c for c in row[1:] if re.fullmatch(r"-?\d+\.\d+", c)]
                quoted = numbers[-3:]
                self.assertEqual(len(quoted), 3, f"{label}: expected three seed columns")
                for seed, value in zip(self.SEEDS, [float(v) for v in quoted]):
                    self.assertAlmostEqual(
                        value, self.seed_mean(config, seed), delta=self.SEED_TOLERANCE,
                        msg=f"{label}: quotes {value} for seed {seed}",
                    )

    def test_quoted_training_run_count(self):
        """The run count in the README must match the screen report."""
        replicated = {k: v for k, v in self.runs.items() if len(v) == 3}
        single = {k: v for k, v in self.runs.items()
                  if len(v) == 1 and v[0].get("seed") is not None}
        total = 3 * len(replicated) + len(single)
        self.assertIn(f"**{total} training runs**", self.readme,
                      f"README should quote {total} training runs "
                      f"({len(replicated)} replicated x 3 seeds + {len(single)} single-seed)")
        self.assertIn(f"Nine configurations", self.readme)
        self.assertEqual(len(replicated), 9)
        self.assertEqual(len(single), 8)

    def test_submitted_model_is_the_mmoe_checkpoint(self):
        final = load_json(BONUS_TASK, "final_metrics.json")
        self.assertIn("mt-mmoe", final["checkpoint"])
        self.assertFalse(final["official_test_labels_used"])

    def test_router_entropy_figures(self):
        """The balancing-weight bar chart must match the routing diagnostics.

        The reported figure is the mean router load entropy over every task and
        every MoE layer in the report, so it is recomputed here rather than
        taken from any single layer.
        """
        reports = {
            0.01: load_json(BONUS_TASK, "routing_smoe.json"),
            0.0: load_json(BONUS_TASK, "routing_smoe_noaux.json"),
        }
        optional = os.path.join(diag_dir(BONUS_TASK), "routing_smoe_aux001.json")
        if os.path.exists(optional):
            reports[0.001] = load_json(BONUS_TASK, "routing_smoe_aux001.json")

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
        diag = load_json(BONUS_TASK, "routing_smoe_noaux.json")["routing_divergence"]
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
                ablation = load_json(BONUS_TASK, filename)["expert_ablation"]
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
                diag = load_json(BONUS_TASK, filename)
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
            diag = load_json(BONUS_TASK, self.ROUTING_REPORTS[weight])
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
