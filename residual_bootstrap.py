#!/usr/bin/env python3

"""
Paired bootstrap confidence intervals for the residual-probe comparisons.

WHY PAIRED. Every checkpoint is scored on the same STS-B dev set, with probes
fit on the same train split. Their correlations are therefore strongly
dependent, and treating them as independent samples -- comparing two
correlations by their separate standard errors -- systematically OVERSTATES the
uncertainty on the DIFFERENCE. The right instrument resamples dev examples once
per replicate and recomputes every condition on that same index set, so the
shared-example variance cancels inside the difference.

This matters for the project's headline claim. The gap between pretrained
(0.3614) and tunedC (0.3845) at layer 12 is +0.023, which is roughly one naive
standard error -- so the naive read is "indistinguishable from zero". The
paired interval is the honest test of that, and it is what licenses the wording
"no detectable increase at this sample size" rather than the much stronger, and
unsupported, "no increase".

WHAT THIS BOOTSTRAP DOES AND DOES NOT COVER. It resamples DEV EXAMPLES with the
probe fits held fixed. So it answers: "would this difference survive a different
draw of evaluation data?" It does NOT capture variance from refitting the probe,
from the training seed, or from checkpoint selection. Seed variance in
particular is typically LARGER than example variance for BERT fine-tuning, so a
difference that clears this interval is necessary but not sufficient evidence --
multiple training seeds are the complementary experiment.

Input: results/residual_probe_preds_<tag>.npz, written by
residualized_probe_analysis.py --dump_predictions. That flag is off by default,
so generate the dumps once before running this:

    python residualized_probe_analysis.py \
        --checkpoints random_init pretrained part1 meanpool tunedC \
        --use_gpu --dump_predictions
"""

import argparse
import itertools
import json
import os

import numpy as np
from scipy.stats import spearmanr

DEFAULT_TAGS = ("random_init", "pretrained", "part1", "meanpool", "tunedC")

# (metric key in the npz, the per-example truth it is scored against, label)
METRICS = {
    "residual": ("residual_probe_dev_preds", "residual_dev", "residual probe vs residualized gold"),
    "plain": ("plain_probe_dev_preds", "y_dev", "plain probe vs gold"),
    "cos_lexical": ("cos_dev", "lex_dev", "cosine vs content-word Jaccard"),
    "cos_gold": ("cos_dev", "y_dev", "cosine vs gold"),
}


def load_dumps(results_dir, tags):
    data = {}
    for tag in tags:
        path = os.path.join(results_dir, f"residual_probe_preds_{tag}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path}.\nGenerate the dumps first:\n"
                f"  python residualized_probe_analysis.py --checkpoints {' '.join(tags)} "
                f"--use_gpu --dump_predictions"
            )
        data[tag] = np.load(path)
    return data


def _spearman(a, b):
    """Spearman on a resample; degenerate draws (zero variance) yield nan."""
    if np.all(a == a[0]) or np.all(b == b[0]):
        return np.nan
    return spearmanr(a, b).statistic


def bootstrap_cells(data, tags, metric, cell, n_boot, seed):
    """
    Returns (point_estimates, replicate_matrix) where replicate_matrix has shape
    (n_boot, len(tags)) -- one column per condition, all columns sharing the
    same resampled dev indices per row. That shared index set is the whole point.
    """
    pred_key, truth_key, _ = METRICS[metric]

    preds, truths = {}, {}
    for tag in tags:
        d = data[tag]
        preds[tag] = np.asarray(d[f"{pred_key}__{cell}"], dtype=float)
        # The truth vectors are checkpoint-independent by construction (gold,
        # the residualized gold, and the lexical scores are all functions of the
        # text alone), but each npz carries its own copy -- verify rather than
        # assume, since a mismatch would silently invalidate the pairing.
        truths[tag] = np.asarray(d[truth_key], dtype=float)

    ref = truths[tags[0]]
    for tag in tags[1:]:
        if not np.allclose(truths[tag], ref, atol=1e-10):
            raise ValueError(
                f"Truth vector '{truth_key}' differs between {tags[0]} and {tag}. "
                f"The dumps came from different data or a different "
                f"--residualize_against; a paired bootstrap over them is invalid."
            )

    n = len(ref)
    point = np.array([_spearman(preds[t], ref) for t in tags])

    rng = np.random.default_rng(seed)
    reps = np.empty((n_boot, len(tags)), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)          # one index set, shared by all conditions
        truth_b = ref[idx]
        for j, tag in enumerate(tags):
            reps[b, j] = _spearman(preds[tag][idx], truth_b)
    return point, reps


def ci(samples, alpha):
    lo = np.nanpercentile(samples, 100 * alpha / 2)
    hi = np.nanpercentile(samples, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def report(data, tags, metric, cell, n_boot, seed, alpha, baseline):
    _, _, description = METRICS[metric]
    point, reps = bootstrap_cells(data, tags, metric, cell, n_boot, seed)

    n_dev = len(np.asarray(data[tags[0]]["y_dev"]))
    print(f"\n{'=' * 78}")
    print(f"{description}   [{cell}]")
    print(f"{n_boot} paired replicates over {n_dev} dev examples, {100 * (1 - alpha):.0f}% CI")
    print("=" * 78)

    print(f"\n{'condition':<14}{'estimate':>10}{'  95% CI':>20}")
    for j, tag in enumerate(tags):
        lo, hi = ci(reps[:, j], alpha)
        print(f"{tag:<14}{point[j]:>10.4f}   [{lo:>7.4f}, {hi:>7.4f}]")

    if baseline not in tags:
        return
    b = tags.index(baseline)
    print(f"\nPaired differences vs {baseline!r} (the column that matters):")
    print(f"{'contrast':<26}{'delta':>9}{'  95% CI':>20}   verdict")
    for j, tag in enumerate(tags):
        if j == b:
            continue
        diffs = reps[:, j] - reps[:, b]
        lo, hi = ci(diffs, alpha)
        delta = point[j] - point[b]
        crosses_zero = lo <= 0.0 <= hi
        verdict = "not distinguishable" if crosses_zero else "DISTINGUISHABLE"
        print(f"{tag + ' - ' + baseline:<26}{delta:>+9.4f}   [{lo:>+7.4f}, {hi:>+7.4f}]   {verdict}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--tags", type=str, nargs="+", default=list(DEFAULT_TAGS))
    parser.add_argument(
        "--metrics", type=str, nargs="+", default=["residual", "cos_lexical"],
        choices=list(METRICS),
    )
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--pooling", type=str, default="mean_no_special")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--baseline", type=str, default="pretrained",
        help="condition every paired difference is taken against",
    )
    parser.add_argument("--out", type=str, default="results/residual_bootstrap.json")
    args = parser.parse_args()

    data = load_dumps(args.results_dir, args.tags)
    cell = f"layer{args.layer}_{args.pooling}"

    summary = {}
    for metric in args.metrics:
        report(data, args.tags, metric, cell, args.n_boot, args.seed, args.alpha, args.baseline)
        point, reps = bootstrap_cells(data, args.tags, metric, cell, args.n_boot, args.seed)
        entry = {"cell": cell, "conditions": {}, "paired_differences": {}}
        for j, tag in enumerate(args.tags):
            lo, hi = ci(reps[:, j], args.alpha)
            entry["conditions"][tag] = {"estimate": float(point[j]), "ci_low": lo, "ci_high": hi}
        if args.baseline in args.tags:
            b = args.tags.index(args.baseline)
            for j, tag in enumerate(args.tags):
                if j == b:
                    continue
                lo, hi = ci(reps[:, j] - reps[:, b], args.alpha)
                entry["paired_differences"][f"{tag}_minus_{args.baseline}"] = {
                    "delta": float(point[j] - point[b]),
                    "ci_low": lo, "ci_high": hi,
                    "excludes_zero": not (lo <= 0.0 <= hi),
                }
        summary[metric] = entry

    summary["_meta"] = {
        "n_boot": args.n_boot, "seed": args.seed, "alpha": args.alpha,
        "baseline": args.baseline, "cell": cell,
        "scope": "resamples dev examples with probe fits held fixed; does NOT "
                 "capture probe-refit, training-seed, or checkpoint-selection variance",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\nSaved bootstrap summary to {args.out}")


if __name__ == "__main__":
    main()
