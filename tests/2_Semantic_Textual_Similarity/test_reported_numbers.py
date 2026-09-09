"""Check the STS result tables in README.md against the tracked diagnostics.

Only tests what's actually recomputable from a tracked file. The Part 1
baseline row (0.4636, pooler_output) isn't -- predict_similarity dropped its
CLS branch a while back, so nothing under analysis/ recomputes that number
anymore. That row gets a metadata-consistency check instead of a real one,
see test_part1_baseline_metadata_is_consistent.

The seed-replicate table is sourced from compare_seeds.py's tracked stdout
(diag/compare_seeds_*.txt), not JSON. Those files are full of tqdm progress
bar noise; only the "seed=... pearson=... spearman=..." lines are stable, so
that's the only part parsed here.
"""

import csv
import os
import re
import unittest

from tests.report_tables import (
    ANALYSIS,
    STS_TASK,
    TOLERANCE,
    ReportedNumbersTest,
    diag_dir,
    load_json,
    parse_tables,
    read_markdown,
)


def _section(readme, start_heading, end_heading):
    return readme[readme.index(start_heading):readme.index(end_heading)]


def _row(table, label):
    matches = [r for r in table if r[0] == label]
    assert len(matches) == 1, f"expected 1 row {label!r} in this table, found {len(matches)}"
    return matches[0]


def _results_tables():
    """The three tables in README 2.5, in the order they appear."""
    section = _section(read_markdown("README.md"), "## 2.5) Results", "## 2.6) Analysis")
    return parse_tables(section)


class STSResultsTableTest(ReportedNumbersTest):
    """The main results table."""

    def setUp(self):
        self.table = _results_tables()[0]

    def test_word_overlap_row(self):
        # checkpoint-independent, the floor only depends on the sentences
        diag = load_json(STS_TASK, "lexical_baseline_random_init.json")["metadata"]
        row = _row(self.table, "Counting shared content words (no model)")
        self.assert_cell(row, 1, diag["lexical_floor_pearson"], row[0])
        self.assert_cell(row, 2, diag["lexical_floor_spearman"], row[0])

    def test_unregularized_meanpool_row(self):
        diag = load_json(STS_TASK, "pooling_geometry_meanpool.json")["layer12_mean_raw"]
        row = _row(self.table, "Improvement 1 — mean pooling, unregularized")
        self.assert_cell(row, 1, diag["pearson"], row[0])
        self.assertEqual(row[2], "not recorded")

    def test_centering_backed_rows(self):
        # label -> (diag file, raw or centered -- whichever apply_centering.py
        # actually picked and wrote to the canonical prediction files)
        rows = {
            "Improvement 2 — tunedA, dropout reaching the encoder": ("centering_tunedA.json", "raw"),
            "Improvement 3 — tunedB, heavier freezing": ("centering_tunedB.json", "raw"),
            "Improvement 4 — tunedC, tuned regularization": ("centering_tunedC.json", "raw"),
            "Improvement 5 — tunedC + mean-centering": ("centering_tunedC.json", "centered"),
            "Improvement 6 — NLI pretraining, tunedC recipe": ("centering_fromNLI-tunedC.json", "raw"),
            "Control — new recipe, no NLI pretraining": ("centering_control-newrecipe.json", "centered"),
            "Improvement 7 — NLI pretraining + adjusted recipe": ("centering_fromNLI-unfrozen-warmup.json", "raw"),
        }
        for label, (filename, which) in rows.items():
            with self.subTest(row=label):
                diag = load_json(STS_TASK, filename)
                row = _row(self.table, label)
                self.assert_cell(row, 1, diag[f"{which}_pearson"], label)
                self.assert_cell(row, 2, diag[f"{which}_spearman"], label)

    def test_part1_baseline_metadata_is_consistent(self):
        files = [
            "layer_analysis_part1.json",
            "lexical_baseline_part1.json",
            "linear_alignment_part1.json",
            "linear_alignment_part1_identity.json",
            "pooling_geometry_part1.json",
            "residual_probe_part1.json",
        ]
        for filename in files:
            with self.subTest(file=filename):
                diag = load_json(STS_TASK, filename)
                self.assertIn("dev pearson 0.4636", diag["metadata"]["readout"])
        row = _row(self.table, "Baseline Part 01 (pooler_output)")
        self.assertEqual(row[1], "0.4636")
        self.assertEqual(row[2], "not recorded")


SEED_LOG_RE = re.compile(
    r"models/(\S+\.pt)\s*\n\s*seed=\d+\s+readout_layer=\S+\s+pearson=([\d.]+)\s+spearman=([\d.]+)"
)


def _parse_seed_log(log_file, checkpoint_names):
    path = os.path.join(diag_dir(STS_TASK), log_file)
    with open(path, encoding="utf-8") as fp:
        text = fp.read()
    found = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in SEED_LOG_RE.finditer(text)}
    missing = [name for name in checkpoint_names if name not in found]
    assert not missing, f"{log_file}: no seed=/pearson=/spearman= line for {missing}"
    return [found[name] for name in checkpoint_names]


class STSSeedTableTest(ReportedNumbersTest):
    """The 3-seed mean/spread table."""

    def setUp(self):
        self.table = _results_tables()[1]

    def test_tunedC_seed_mean_and_spread(self):
        seeds = _parse_seed_log("compare_seeds_tunedC.txt", [
            "finetune-6-1e-05-sts-tunedC.pt",
            "finetune-6-1e-05-sts-tunedC_seed2026.pt",
            "finetune-6-1e-05-sts-tunedC_seed42.pt",
        ])
        pearsons = [p for p, _ in seeds]
        spearmans = [s for _, s in seeds]
        row = _row(self.table, "tunedC")
        self.assert_cell(row, 1, sum(pearsons) / 3, "tunedC mean pearson")
        self.assert_cell(row, 2, sum(spearmans) / 3, "tunedC mean spearman")
        self.assert_cell(row, 3, max(pearsons) - min(pearsons), "tunedC pearson spread")

    def test_fromNLI_seed_mean_and_spread(self):
        seeds = _parse_seed_log("compare_seeds_fromNLI.txt", [
            "finetune-4-5e-06-sts-fromNLI-unfrozen-warmup.pt",
            "finetune-4-5e-06-sts-fromNLI-unfrozen-warmup_seed2026.pt",
            "finetune-4-5e-06-sts-fromNLI-unfrozen-warmup_seed42.pt",
        ])
        pearsons = [p for p, _ in seeds]
        spearmans = [s for _, s in seeds]
        row = _row(self.table, "fromNLI-unfrozen-warmup")
        self.assert_cell(row, 1, sum(pearsons) / 3, "fromNLI mean pearson")
        self.assert_cell(row, 2, sum(spearmans) / 3, "fromNLI mean spearman")
        self.assert_cell(row, 3, max(pearsons) - min(pearsons), "fromNLI pearson spread")


CI_RE = re.compile(r"\[([−+]\d+\.\d+), ([−+]\d+\.\d+)\]")


def _parse_ci(cell):
    match = CI_RE.search(cell)
    assert match, f"no [lo, hi] CI bracket in {cell!r}"
    return (float(match.group(1).replace("−", "-")), float(match.group(2).replace("−", "-")))


class STSNonLexicalSignalTableTest(ReportedNumbersTest):
    """Residual-probe estimate + bootstrap CI vs. pretrained, tunedC and fromNLI."""

    def setUp(self):
        self.table = _results_tables()[2]

    def test_pretrained_row(self):
        diag = load_json(STS_TASK, "residual_bootstrap.json")
        row = _row(self.table, "pretrained")
        est = diag["residual"]["conditions"]["pretrained"]["estimate"]
        self.assert_cell(row, 1, est, "pretrained non-lexical signal")
        self.assertEqual(row[2], "n/a")

    def test_tunedC_row(self):
        diag = load_json(STS_TASK, "residual_bootstrap.json")
        cond = diag["residual"]["conditions"]["tunedC"]
        diff = diag["residual"]["paired_differences"]["tunedC_minus_pretrained"]
        row = _row(self.table, "tunedC")
        self.assert_cell(row, 1, cond["estimate"], "tunedC non-lexical signal")
        self.assertTrue(row[2].startswith("no, CI "), row[2])
        low, high = _parse_ci(row[2])
        self.assertAlmostEqual(low, diff["ci_low"], delta=TOLERANCE)
        self.assertAlmostEqual(high, diff["ci_high"], delta=TOLERANCE)

    def test_fromNLI_row(self):
        diag = load_json(STS_TASK, "residual_bootstrap_fromNLI_vs_tunedC.json")
        cond = diag["residual"]["conditions"]["fromNLI"]
        diff = diag["residual"]["paired_differences"]["fromNLI_minus_tunedC"]
        row = _row(self.table, "fromNLI")
        self.assert_cell(row, 1, cond["estimate"], "fromNLI non-lexical signal")
        self.assertTrue(row[2].startswith("yes, CI "), row[2])
        low, high = _parse_ci(row[2])
        self.assertAlmostEqual(low, diff["ci_low"], delta=TOLERANCE)
        self.assertAlmostEqual(high, diff["ci_high"], delta=TOLERANCE)


class STSReleasedWeightsTest(unittest.TestCase):
    def test_hf_release_pearson_matches_final_checkpoint(self):
        diag = load_json(STS_TASK, "final_submitted_model.json")
        self.assertIn(f"dev Pearson {diag['raw_pearson']:.4f}", read_markdown("README.md"))

    def test_dev_predictions_cover_every_gold_id(self):
        # Prediction files have a comma header but tab-separated data rows --
        # that's evaluation.py's own convention (test_multitask() writes every
        # task's output the same way), not a bug, so csv.DictReader with the
        # default comma delimiter is the wrong tool here.
        with open("data/sts-similarity-dev.csv", encoding="utf-8") as fp:
            gold_ids = {row["id"] for row in csv.DictReader(fp)}
        # Only the test-set prediction belongs under predictions/, per the
        # tutor's instruction, so the dev prediction lives next to the rest
        # of the STS diagnostics instead.
        dev_path = os.path.join(ANALYSIS, STS_TASK, "sts-similarity-dev-output.csv")
        with open(dev_path, encoding="utf-8") as fp:
            next(fp)  # header
            pred_ids = {line.split("\t")[0] for line in fp if line.strip()}
        self.assertEqual(gold_ids, pred_ids)


if __name__ == "__main__":
    unittest.main()
