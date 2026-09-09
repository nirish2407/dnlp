"""Shared helpers for checking README result tables against tracked diagnostics.

Reports are graded artifacts, so a number that disagrees with the JSON file it
came from is a defect. The per-task test modules under
`tests/<n>_<Task_Name>/test_reported_numbers.py` parse the Markdown tables in
`README.md` and compare each quoted value against the value recomputed from
that task's `analysis/<n>_<Task_Name>/diag/` directory, at the precision the
table is written to.
"""

import importlib.util
import json
import os
import re
import sys
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS = os.path.join(ROOT, "analysis")

QQP_TASK = "3_Quora_Paraphrase_Detection"
STS_TASK = "2_Semantic_Textual_Similarity"
BONUS_TASK = "7_Bonus_Multitask_Classification"

# Half of the last printed digit: the largest error pure rounding can produce.
# The small slack absorbs binary floating-point representation of exact halves.
TOLERANCE = 0.0005 + 1e-9


_LOADED = {}


def load_task_module(task, name):
    """Load `analysis/<task>/<name>.py` and return it as a module.

    The task directories are named after their README section, so they start
    with a digit and are deliberately *not* Python packages: such a name can
    never be reached by an import statement. They hold runnable scripts, which
    the SLURM launchers invoke by path, so the tests load them by path too.
    """
    if (task, name) not in _LOADED:
        path = os.path.join(ANALYSIS, task, name + ".py")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        spec = importlib.util.spec_from_file_location(f"{task}.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _LOADED[(task, name)] = module
    return _LOADED[(task, name)]


def diag_dir(task):
    """Absolute path of one task's tracked diagnostics directory."""
    return os.path.join(ANALYSIS, task, "diag")


def load_json(task, filename):
    with open(os.path.join(diag_dir(task), filename), "r", encoding="utf-8") as handle:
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
    """Base class providing the rounded-value comparison."""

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
