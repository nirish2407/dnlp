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
import os
import subprocess
import sys
import time

from pooling_geometry_analysis import CANONICAL_TAGS, CHECKPOINT_REGISTRY, CHECKPOINT_TAGS

# Output filename template each script writes per checkpoint tag, used by
# --skip_existing to figure out what a resumed run still needs to do.
STEP_OUTPUT_TEMPLATES = {
    "lexical_baseline_check.py": "lexical_baseline_{tag}.json",
    "pooling_geometry_analysis.py": "pooling_geometry_{tag}.json",
    "residualized_probe_analysis.py": "residual_probe_{tag}.json",
    "layer_analysis.py": "layer_analysis_{tag}.json",
    "linear_alignment_probe.py": "linear_alignment_{tag}.json",
}


def remaining_tags(script, tags, output_dir):
    """Which of the requested tags still need this script run, based on
    whether its output file already exists. Used only with --skip_existing;
    the default is to always (re)run every requested tag."""
    template = STEP_OUTPUT_TEMPLATES[script]
    return [
        tag for tag in tags
        if not os.path.exists(os.path.join(output_dir, template.format(tag=tag)))
    ]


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


def run_step_for_tags(description, script, extra_args, tags, args):
    """Runs one analysis script, restricted (if --skip_existing) to only the
    tags that haven't already produced their output file. Every comparison
    plot in these scripts scans all CHECKPOINT_TAGS present on disk directly
    (not just the tags passed on this invocation's --checkpoints), so running
    a subset here still leaves the final comparison plots complete."""
    if args.skip_existing:
        todo = remaining_tags(script, tags, args.output_dir)
        skipped = [t for t in tags if t not in todo]
        if skipped:
            print(f"[{description}] skipping already-done tags: {', '.join(skipped)}")
        if not todo:
            print(f"[{description}] nothing to do, all requested tags already have output. Skipping entirely.")
            return
    else:
        todo = tags

    common = ["--checkpoints", *todo, "--output_dir", args.output_dir, "--plot_dir", args.plot_dir,
              "--batch_size", str(args.batch_size)]
    if args.use_gpu:
        common.append("--use_gpu")
    if args.local_files_only:
        common.append("--local_files_only")

    run_step(description, [sys.executable, script, *common, *extra_args])


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=str, nargs="+", choices=CHECKPOINT_TAGS, default=list(CANONICAL_TAGS),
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
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="Resume a killed/interrupted run: for each script, skip any requested "
             "checkpoint tag whose output JSON already exists in --output_dir instead "
             "of recomputing it. Off by default -- every requested tag is always "
             "(re)computed unless this is passed.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    check_checkpoints_exist(args.checkpoints)

    overall_start = time.time()

    # 1. Canonical lexical baseline FIRST: every other script reads
    #    results/lexical_baseline.json for the reference "lexical floor" line.
    run_step_for_tags(
        "1/5 lexical_baseline_check.py (canonical lexical floor)",
        "lexical_baseline_check.py", [], args.checkpoints, args,
    )

    # 2. Pooling geometry grid
    run_step_for_tags(
        "2/5 pooling_geometry_analysis.py",
        "pooling_geometry_analysis.py", [], args.checkpoints, args,
    )

    # 3. Residualized probe
    run_step_for_tags(
        "3/5 residualized_probe_analysis.py",
        "residualized_probe_analysis.py", ["--residualize_against", args.residualize_against],
        args.checkpoints, args,
    )

    # 4. Layer-wise [CLS] analysis
    run_step_for_tags(
        "4/5 layer_analysis.py",
        "layer_analysis.py", [], args.checkpoints, args,
    )

    # 5. Linear alignment probe (headline: full-rank, identity init, native pooling)
    run_step_for_tags(
        "5/5 linear_alignment_probe.py",
        "linear_alignment_probe.py", ["--epochs", str(args.alignment_epochs)],
        args.checkpoints, args,
    )

    total = time.time() - overall_start
    print(f"\n{'=' * 70}\nComplete analysis suite finished in {total / 60:.1f} min "
          f"for checkpoints: {', '.join(args.checkpoints)}\n{'=' * 70}")


if __name__ == "__main__":
    main()
