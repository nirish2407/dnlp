"""Structural invariants of the per-task directory layout.

`analysis/`, `docs/`, `scripts/` and `tests/` are split into `<n>_<Task_Name>`
directories. That extra level is easy to break in ways the ordinary tests do
not notice, because `unittest` runs with the repository root on `sys.path`
while the SLURM launchers run the analysis programs by path, where it is not.
These tests pin the assumptions that difference hides.
"""

import glob
import os
import re
import unittest

from tests.report_tables import ANALYSIS, ROOT, BONUS_TASK, QQP_TASK, STS_TASK


ROOT_MARKER = "multitask_classifier.py"
TASKS = (QQP_TASK, BONUS_TASK, STS_TASK)


def analysis_programs():
    return sorted(glob.glob(os.path.join(ANALYSIS, "*", "*.py")))


class RepositoryRootResolutionTest(unittest.TestCase):
    """Every analysis program must put the real repository root on sys.path.

    Before this was pinned, moving the programs one directory deeper left them
    computing `analysis/` as the root. `from datasets import ...` then resolved
    to the installed Hugging Face `datasets` package instead of the project's
    `datasets.py` -- an ImportError at best, the wrong module at worst.
    """

    def test_programs_exist(self):
        self.assertTrue(analysis_programs(), "no analysis programs found")

    def test_computed_root_is_the_repository_root(self):
        for path in analysis_programs():
            with self.subTest(program=os.path.relpath(path, ROOT)):
                source = open(path, encoding="utf-8").read()
                if "sys.path.insert" not in source:
                    continue
                # The depth the program assumes, taken from its own source.
                # Two styles exist: a named _REPO_ROOT built over several
                # lines (QQP, Bonus), or the whole dirname(dirname(...))
                # chain inlined straight into sys.path.insert on one line
                # (STS). Count os.path.dirname( either way.
                named = re.search(r"_REPO_ROOT = (.*?)\n\)", source, re.S)
                if named:
                    levels = len(re.findall(r"os\.path\.dirname\(", named.group(1) + ")"))
                else:
                    insert_line = next(
                        line for line in source.splitlines() if "sys.path.insert(0," in line
                    )
                    levels = insert_line.count("os.path.dirname(")
                computed = os.path.abspath(path)
                for _ in range(levels):
                    computed = os.path.dirname(computed)
                self.assertTrue(
                    os.path.exists(os.path.join(computed, ROOT_MARKER)),
                    f"resolves to {computed!r}, which has no {ROOT_MARKER}",
                )
                self.assertEqual(os.path.realpath(computed), os.path.realpath(ROOT))

    def test_project_datasets_module_shadows_the_installed_one(self):
        """The name collision that made the bug silent rather than loud."""
        self.assertTrue(os.path.exists(os.path.join(ROOT, "datasets.py")))


class TaskDirectoryLayoutTest(unittest.TestCase):
    def test_each_task_directory_exists_in_every_tree(self):
        for tree in ("analysis", "docs", "scripts", "tests"):
            for task in TASKS:
                with self.subTest(tree=tree, task=task):
                    self.assertTrue(
                        os.path.isdir(os.path.join(ROOT, tree, task)),
                        f"{tree}/{task} is missing",
                    )

    def test_analysis_task_directories_are_not_python_packages(self):
        """They start with a digit, so they can never be imported as packages."""
        for task in TASKS:
            with self.subTest(task=task):
                self.assertFalse(
                    os.path.exists(os.path.join(ANALYSIS, task, "__init__.py")),
                    f"analysis/{task}/__init__.py makes an unimportable package",
                )

    def test_each_task_has_tracked_diagnostics(self):
        for task in TASKS:
            with self.subTest(task=task):
                reports = glob.glob(os.path.join(ANALYSIS, task, "diag", "*.json"))
                self.assertTrue(reports, f"analysis/{task}/diag holds no reports")


if __name__ == "__main__":
    unittest.main()
