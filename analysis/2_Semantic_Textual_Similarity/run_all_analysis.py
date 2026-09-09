#!/usr/bin/env python3

"""
Runs the whole analysis suite in one go, over the same --checkpoints for each.

lexical_baseline_check.py has to go first since it writes the lexical floor
everything else reads. Checkpoints are all existence-checked up front so a
missing one fails immediately instead of halfway through. The final step,
relexicalization_plot.py, only needs random_init/pretrained/part1/meanpool/
tunedC's residual-probe JSON (already written by step 3) and is skipped with
a message if any of those five tags weren't requested.

    python analysis/2_Semantic_Textual_Similarity/run_all_analysis.py --checkpoints part1 meanpool tunedC --use_gpu
"""

import argparse
import os
import subprocess
import sys
import time

from pooling_geometry_analysis import CANONICAL_TAGS, CHECKPOINT_REGISTRY, CHECKPOINT_TAGS

# The five sub-scripts below are invoked by bare filename ("lexical_baseline_
# check.py", etc). subprocess.run() resolves a bare filename relative to the
# CALLER's cwd, not to this file's own location -- so if this script is ever
# invoked from somewhere other than analysis/2_Semantic_Textual_Similarity/ (e.g. from the repo root,
# which is the scripts/2_Semantic_Textual_Similarity/ convention), a bare filename would silently
# fail to find its sibling. Resolving against this file's own directory makes
# the subprocess calls independent of the caller's cwd.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# what each script writes per tag, so --skip_existing knows what's already done
STEP_OUTPUT_TEMPLATES = {
    "lexical_baseline_check.py": "lexical_baseline_{tag}.json",
    "pooling_geometry_analysis.py": "pooling_geometry_{tag}.json",
    "residualized_probe_analysis.py": "residual_probe_{tag}.json",
    "layer_analysis.py": "layer_analysis_{tag}.json",
    "linear_alignment_probe.py": "linear_alignment_{tag}.json",
}


def remaining_tags(script, tags, output_dir):
    """Only used by --skip_existing. Default is to rerun everything."""
    template = STEP_OUTPUT_TEMPLATES[script]
    return [
        tag for tag in tags
        if not os.path.exists(os.path.join(output_dir, template.format(tag=tag)))
    ]


def check_checkpoints_exist(tags):
    """Bail before running anything if a checkpoint is missing.
    random_init/pretrained have no file so they always pass."""
    missing = []
    for tag in tags:
        path = CHECKPOINT_REGISTRY[tag]["path"]
        if path is None:
            continue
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
    """Runs one script over the tags that still need it. Running a subset is
    safe -- the comparison plots scan whatever jsons are on disk, not just the
    tags passed here."""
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

    script_path = os.path.join(_SCRIPT_DIR, script)
    run_step(description, [sys.executable, script_path, *common, *extra_args])


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=str, nargs="+", choices=CHECKPOINT_TAGS, default=list(CANONICAL_TAGS),
    )
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="analysis/2_Semantic_Textual_Similarity/diag/")
    parser.add_argument("--plot_dir", type=str, default="analysis/2_Semantic_Textual_Similarity/plots/")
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

    # has to be first, writes the lexical floor the others read
    run_step_for_tags(
        "1/6 lexical_baseline_check.py (canonical lexical floor)",
        "lexical_baseline_check.py", [], args.checkpoints, args,
    )

    run_step_for_tags(
        "2/6 pooling_geometry_analysis.py",
        "pooling_geometry_analysis.py", [], args.checkpoints, args,
    )

    run_step_for_tags(
        "3/6 residualized_probe_analysis.py",
        "residualized_probe_analysis.py", ["--residualize_against", args.residualize_against],
        args.checkpoints, args,
    )

    run_step_for_tags(
        "4/6 layer_analysis.py",
        "layer_analysis.py", [], args.checkpoints, args,
    )

    run_step_for_tags(
        "5/6 linear_alignment_probe.py",
        "linear_alignment_probe.py", ["--epochs", str(args.alignment_epochs)],
        args.checkpoints, args,
    )

    # Not a per-tag step like the five above: it reads the fixed comparison
    # set (random_init plus the four SERIES tags in relexicalization_plot.py)
    # rather than whatever subset of --checkpoints was requested, so it only
    # runs when all five of those are present.
    relexicalization_tags = {"random_init", "pretrained", "part1", "meanpool", "tunedC"}
    if relexicalization_tags.issubset(args.checkpoints):
        run_step(
            "6/6 relexicalization_plot.py",
            [
                sys.executable, os.path.join(_SCRIPT_DIR, "relexicalization_plot.py"),
                "--results_dir", args.output_dir,
                "--out", os.path.join(args.plot_dir, "relexicalization.png"),
            ],
        )
    else:
        missing = relexicalization_tags - set(args.checkpoints)
        print(f"\n[6/6 relexicalization_plot.py] skipped -- missing {', '.join(sorted(missing))} "
              f"from --checkpoints")

    total = time.time() - overall_start
    print(f"\n{'=' * 70}\nComplete analysis suite finished in {total / 60:.1f} min "
          f"for checkpoints: {', '.join(args.checkpoints)}\n{'=' * 70}")


if __name__ == "__main__":
    main()
