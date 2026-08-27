#!/usr/bin/env python3

"""
Single entrypoint for the complete STS analysis suite.

Runs, in order: lexical_baseline_check.py (first, since it produces the
canonical lexical floor every other script reads), pooling_geometry_analysis.py,
residualized_probe_analysis.py, layer_analysis.py, and linear_alignment_probe.py
-- each over the same --checkpoints tag set.

Fails loudly and early: every checkpoint file requested is checked for
existence BEFORE any analysis is run, so a missing checkpoint aborts the
whole run immediately instead of failing partway through (or, worse, silently
skipping the corresponding condition).

Example:
    python run_all_analysis.py --checkpoints part1 meanpool tunedC --use_gpu

    python run_all_analysis.py  # all five checkpoints, the full suite
"""

import argparse
import subprocess
import sys
import time

from pooling_geometry_analysis import CHECKPOINT_REGISTRY, CHECKPOINT_TAGS


def check_checkpoints_exist(tags):
    """Fails loudly before running anything if a requested checkpoint file is
    missing. random_init/pretrained need no file and always pass."""
    missing = []
    for tag in tags:
        path = CHECKPOINT_REGISTRY[tag]["path"]
        if path is None:
            continue
        import os

        if not os.path.exists(path):
            missing.append((tag, path))
    if missing:
        lines = "\n".join(f"  - {tag}: {path}" for tag, path in missing)
        print(f"ERROR: {len(missing)} requested checkpoint(s) not found:\n{lines}", file=sys.stderr)
        print("Aborting before running any analysis. Fetch the checkpoint(s) or "
              "drop the missing tag(s) from --checkpoints.", file=sys.stderr)
        sys.exit(1)


def run_step(description, cmd):
    print(f"\n{'=' * 70}\n{description}\n{'=' * 70}")
    print(f"$ {' '.join(cmd)}")
    start = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - start
    print(f"[{description}] finished in {elapsed / 60:.1f} min, exit code {result.returncode}")
    if result.returncode != 0:
        print(f"ERROR: '{description}' failed (exit code {result.returncode}). Aborting.", file=sys.stderr)
        sys.exit(result.returncode)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=str, nargs="+", choices=CHECKPOINT_TAGS, default=list(CHECKPOINT_TAGS),
    )
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--plot_dir", type=str, default="results/plots/")
    parser.add_argument(
        "--residualize_against", type=str, default="content_word",
        choices=("content_word", "full_lexical"),
        help="Passed through to residualized_probe_analysis.py.",
    )
    parser.add_argument(
        "--alignment_epochs", type=int, default=300,
        help="Passed through to linear_alignment_probe.py's --epochs.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    check_checkpoints_exist(args.checkpoints)

    python = sys.executable
    common = ["--checkpoints", *args.checkpoints, "--output_dir", args.output_dir, "--plot_dir", args.plot_dir]
    if args.use_gpu:
        common.append("--use_gpu")
    if args.local_files_only:
        common.append("--local_files_only")

    overall_start = time.time()

    # 1. Canonical lexical baseline FIRST: every other script reads
    #    results/lexical_baseline.json for the reference "lexical floor" line.
    run_step(
        "1/5 lexical_baseline_check.py (canonical lexical floor)",
        [python, "lexical_baseline_check.py", *common, "--batch_size", str(args.batch_size)],
    )

    # 2. Pooling geometry grid
    run_step(
        "2/5 pooling_geometry_analysis.py",
        [python, "pooling_geometry_analysis.py", *common, "--batch_size", str(args.batch_size)],
    )

    # 3. Residualized probe
    run_step(
        "3/5 residualized_probe_analysis.py",
        [python, "residualized_probe_analysis.py", *common, "--batch_size", str(args.batch_size),
         "--residualize_against", args.residualize_against],
    )

    # 4. Layer-wise [CLS] analysis
    run_step(
        "4/5 layer_analysis.py",
        [python, "layer_analysis.py", *common, "--batch_size", str(args.batch_size)],
    )

    # 5. Linear alignment probe (headline: full-rank, identity init, native pooling)
    run_step(
        "5/5 linear_alignment_probe.py",
        [python, "linear_alignment_probe.py", *common, "--batch_size", str(args.batch_size),
         "--epochs", str(args.alignment_epochs)],
    )

    total = time.time() - overall_start
    print(f"\n{'=' * 70}\nComplete analysis suite finished in {total / 60:.1f} min "
          f"for checkpoints: {', '.join(args.checkpoints)}\n{'=' * 70}")


if __name__ == "__main__":
    main()
