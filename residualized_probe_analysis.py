#!/usr/bin/env python3

"""
Residualized linear probe: is there non-lexical semantic signal in BERT's
representations, and if so, where (which layer, which pooling, which
checkpoint)?

This determines whether the "distillation" direction (teaching cosine
similarity to expose information it currently misses) is worth pursuing at
all: if representations contain nothing beyond word overlap for this task,
there is nothing non-lexical left to distill.

For each (layer, pooling, checkpoint) combination we report:
  1. cos_vs_gold / cos_vs_lexical: how well raw cosine similarity at that
     representation correlates with the gold score, and with the canonical
     lexical floor (content-word Jaccard, from lexical_baseline_check.py) --
     answers "is this layer just recomputing word overlap?".
  2. plain probe: a Ridge-regularized linear probe on [u, v, |u-v|], fit on
     STS TRAIN, evaluated on STS TRAIN (fit split) and STS DEV, predicting
     the raw gold score. This is the total linearly-decodable signal. Both
     splits are reported, plus the gap, so overfitting is visible.
  3. residual probe: a lexical model is fit on TRAIN only and used to
     residualize gold on both splits; the linear probe is then fit on TRAIN
     to predict the TRAIN residual and evaluated on TRAIN and DEV residuals.
     This isolates the part of human similarity judgment the lexical model
     cannot explain. Two residualization targets are available
     (--residualize_against):
       - content_word (default): OLS on the single content-word Jaccard
         feature. A single weak feature, so this produces an UPPER BOUND on
         non-lexical signal, not a measurement -- a lot of lexical signal a
         richer model would catch is left inside the "residual".
       - full_lexical: RidgeCV on a 9-feature lexical model (Jaccard,
         token-F1, IDF-weighted overlap, content-word Jaccard, length ratio,
         character 4-gram Jaccard, a number-mismatch flag, intersection
         size, length difference). Still technically an upper bound (no
         finite feature set proves the ceiling), but a substantially tighter
         one: this feature set alone reaches ~0.70 Pearson against gold on
         this dataset, matching the best BERT readout measured anywhere in
         this project.

Five checkpoints are compared via --checkpoints: two data-free controls
(random_init, pretrained) and three trained models (part1, meanpool, tunedC).
The random-init run is a control: if its probe scores are close to the
trained checkpoints' probes, that means the probe is partly exploiting its
own capacity in a high-dimensional space rather than reading real
information out of the representation, and the other results must be
discounted accordingly.

Both Pearson and Spearman are reported everywhere; Spearman is the primary
metric in plots and single-number summaries, per standard STS practice.
"""

import argparse
import itertools
import json
import math
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

from lexical_baseline_check import content_word_jaccard
from pooling_geometry_analysis import (
    CANONICAL_TAGS,
    CHECKPOINT_TAGS,
    POOLING_METHODS,
    encode_all_layers_pooled,
    load_bert_for_tag,
    load_sentences,
)
from tokenizer import BertTokenizer

NUM_LAYERS = 12
ALPHAS = np.logspace(-2, 4, 13)
RESIDUALIZATION_TARGETS = ("content_word", "full_lexical")

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _tok(sent):
    return _TOKEN_RE.findall(sent.lower())


def _char_ngrams(sent, n=4):
    s = sent.lower()
    return {s[i : i + n] for i in range(max(1, len(s) - n + 1))}


class FullLexicalFeaturizer:
    """
    9-feature lexical model: Jaccard, token-F1, IDF-weighted overlap,
    content-word Jaccard, length ratio, character 4-gram Jaccard, a
    number-mismatch flag, intersection size, and absolute length difference.
    IDF is estimated on TRAIN sentences only (never dev), matching every
    other unsupervised statistic in this project's analysis scripts.
    """

    def __init__(self, train_rows):
        docs = [_tok(r[s]) for r in train_rows for s in (0, 1)]
        df = Counter()
        for d in docs:
            df.update(set(d))
        n_docs = len(docs)
        self.default_idf = math.log(n_docs) if n_docs else 0.0
        self.idf = {w: math.log(n_docs / (1 + c)) for w, c in df.items()}

    def _idf_of(self, w):
        return self.idf.get(w, self.default_idf)

    def features(self, sent1, sent2):
        a, b = _tok(sent1), _tok(sent2)
        set_a, set_b = set(a), set(b)
        inter, union = set_a & set_b, set_a | set_b

        jaccard = len(inter) / max(1, len(union))
        token_f1 = 2 * len(inter) / max(1, len(set_a) + len(set_b))
        idf_weighted = sum(self._idf_of(w) for w in inter) / max(
            1e-9, sum(self._idf_of(w) for w in union)
        )
        cw_jaccard = content_word_jaccard(sent1, sent2)
        length_ratio = min(len(a), len(b)) / max(1, max(len(a), len(b)))
        cg1, cg2 = _char_ngrams(sent1), _char_ngrams(sent2)
        char_ngram_jaccard = len(cg1 & cg2) / max(1, len(cg1 | cg2))
        nums1 = {w for w in a if w.replace(".", "").isdigit()}
        nums2 = {w for w in b if w.replace(".", "").isdigit()}
        number_mismatch = 1.0 if (nums1 or nums2) and nums1 != nums2 else 0.0

        return [
            jaccard, token_f1, idf_weighted, cw_jaccard, length_ratio,
            char_ngram_jaccard, number_mismatch, len(inter), abs(len(a) - len(b)),
        ]

    def transform(self, rows):
        return np.array([self.features(r[0], r[1]) for r in rows])


def fit_residualization_target(target, train_rows, dev_rows, y_train, y_dev):
    """
    Returns (residual_train, residual_dev, lex_dev_scores, lex_pearson, lex_spearman)
    for the requested residualization target. lex_dev_scores/pearson/spearman are
    always the single content-word Jaccard vs gold (used for the cos_vs_lexical
    diagnostic regardless of which target residualizes the probe), since that is
    the canonical, checkpoint-independent lexical floor this project reports
    everywhere else.
    """
    lex_dev_scores = np.array([content_word_jaccard(r[0], r[1]) for r in dev_rows])
    lex_pearson, _ = pearsonr(lex_dev_scores, y_dev)
    lex_spearman, _ = spearmanr(lex_dev_scores, y_dev)

    if target == "content_word":
        lex_train_scores = np.array([content_word_jaccard(r[0], r[1]) for r in train_rows])
        regressor = LinearRegression().fit(lex_train_scores.reshape(-1, 1), y_train)
        residual_train = y_train - regressor.predict(lex_train_scores.reshape(-1, 1))
        residual_dev = y_dev - regressor.predict(lex_dev_scores.reshape(-1, 1))
    elif target == "full_lexical":
        featurizer = FullLexicalFeaturizer(train_rows)
        X_train = featurizer.transform(train_rows)
        X_dev = featurizer.transform(dev_rows)
        scaler = StandardScaler().fit(X_train)
        regressor = RidgeCV(alphas=ALPHAS).fit(scaler.transform(X_train), y_train)
        residual_train = y_train - regressor.predict(scaler.transform(X_train))
        residual_dev = y_dev - regressor.predict(scaler.transform(X_dev))
    else:
        raise ValueError(f"Unknown residualize_against target: {target!r}")

    return residual_train, residual_dev, float(lex_pearson), float(lex_spearman)


def build_probe_features(u, v):
    """[u, v, |u-v|] -- as specified for the residualized probe."""
    diff = torch.abs(u - v)
    return torch.cat([u, v, diff], dim=-1).numpy()


def run_analysis_for_tag(tag, args, device):
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert, meta = load_bert_for_tag(tag, device, args.local_files_only)

    train_rows = load_sentences(args.sts_train, with_labels=True)
    dev_rows = load_sentences(args.sts_dev, with_labels=True)
    y_train = np.array([r[2] for r in train_rows])
    y_dev = np.array([r[2] for r in dev_rows])

    residual_train, residual_dev, lex_pearson, lex_spearman = fit_residualization_target(
        args.residualize_against, train_rows, dev_rows, y_train, y_dev
    )
    lex_dev = np.array([content_word_jaccard(r[0], r[1]) for r in dev_rows])
    print(
        f"[{tag}] Canonical lexical floor (content-word Jaccard) vs gold (dev): "
        f"pearson={lex_pearson:.4f} spearman={lex_spearman:.4f}"
    )
    print(f"[{tag}] Residualizing against: {args.residualize_against}")

    print(f"[{tag}] Encoding {len(train_rows)} STS train pairs...")
    train_sent1_pooled = encode_all_layers_pooled(
        bert, [r[0] for r in train_rows], tokenizer, device, args.batch_size
    )
    train_sent2_pooled = encode_all_layers_pooled(
        bert, [r[1] for r in train_rows], tokenizer, device, args.batch_size
    )
    print(f"[{tag}] Encoding {len(dev_rows)} STS dev pairs...")
    dev_sent1_pooled = encode_all_layers_pooled(
        bert, [r[0] for r in dev_rows], tokenizer, device, args.batch_size
    )
    dev_sent2_pooled = encode_all_layers_pooled(
        bert, [r[1] for r in dev_rows], tokenizer, device, args.batch_size
    )

    grid = {}
    # Per-example dev predictions, kept only when --dump_predictions is set.
    # The JSON grid stores scalar correlations, which is not enough to bootstrap:
    # a paired bootstrap has to resample dev EXAMPLES and recompute each
    # condition's correlation on the same resampled indices. Dumping these once
    # makes every later bootstrap free of BERT compute.
    dumps = {"y_dev": y_dev, "residual_dev": residual_dev, "lex_dev": lex_dev}
    for layer, method in itertools.product(range(NUM_LAYERS), POOLING_METHODS):
        u_train, v_train = train_sent1_pooled[(layer, method)], train_sent2_pooled[(layer, method)]
        u_dev, v_dev = dev_sent1_pooled[(layer, method)], dev_sent2_pooled[(layer, method)]

        # raw cosine similarity: vs gold, and vs the canonical lexical floor
        cos_dev = F.cosine_similarity(u_dev, v_dev, dim=-1).numpy()
        cos_vs_gold_p, _ = pearsonr(cos_dev, y_dev)
        cos_vs_gold_s, _ = spearmanr(cos_dev, y_dev)
        cos_vs_lex_p, _ = pearsonr(cos_dev, lex_dev)
        cos_vs_lex_s, _ = spearmanr(cos_dev, lex_dev)

        # probe features, fit once, reused for both probe targets
        X_train = build_probe_features(u_train, v_train)
        X_dev = build_probe_features(u_dev, v_dev)
        scaler = StandardScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_dev_scaled = scaler.transform(X_dev)

        # plain probe: predict raw gold. Train AND dev reported, so overfitting
        # (a large train-dev gap) is visible rather than implicit.
        plain_probe = RidgeCV(alphas=ALPHAS).fit(X_train_scaled, y_train)
        plain_train_preds = plain_probe.predict(X_train_scaled)
        plain_dev_preds = plain_probe.predict(X_dev_scaled)
        plain_train_p, _ = pearsonr(plain_train_preds, y_train)
        plain_train_s, _ = spearmanr(plain_train_preds, y_train)
        plain_dev_p, _ = pearsonr(plain_dev_preds, y_dev)
        plain_dev_s, _ = spearmanr(plain_dev_preds, y_dev)

        # residual probe: predict the part of gold the lexical model cannot explain
        residual_probe = RidgeCV(alphas=ALPHAS).fit(X_train_scaled, residual_train)
        residual_train_preds = residual_probe.predict(X_train_scaled)
        residual_dev_preds = residual_probe.predict(X_dev_scaled)
        residual_train_p, _ = pearsonr(residual_train_preds, residual_train)
        residual_train_s, _ = spearmanr(residual_train_preds, residual_train)
        residual_dev_p, _ = pearsonr(residual_dev_preds, residual_dev)
        residual_dev_s, _ = spearmanr(residual_dev_preds, residual_dev)

        key = f"layer{layer + 1}_{method}"
        if args.dump_predictions:
            dumps[f"cos_dev__{key}"] = cos_dev
            dumps[f"plain_probe_dev_preds__{key}"] = plain_dev_preds
            dumps[f"residual_probe_dev_preds__{key}"] = residual_dev_preds
        grid[key] = {
            "layer": layer + 1,
            "pooling": method,
            "cos_vs_gold_pearson": float(cos_vs_gold_p),
            "cos_vs_gold_spearman": float(cos_vs_gold_s),
            "cos_vs_lexical_pearson": float(cos_vs_lex_p),
            "cos_vs_lexical_spearman": float(cos_vs_lex_s),
            "plain_probe_train_pearson": float(plain_train_p),
            "plain_probe_train_spearman": float(plain_train_s),
            "plain_probe_dev_pearson": float(plain_dev_p),
            "plain_probe_dev_spearman": float(plain_dev_s),
            "plain_probe_train_dev_gap_spearman": float(plain_train_s - plain_dev_s),
            "residual_probe_train_pearson": float(residual_train_p),
            "residual_probe_train_spearman": float(residual_train_s),
            "residual_probe_dev_pearson": float(residual_dev_p),
            "residual_probe_dev_spearman": float(residual_dev_s),
            "residual_probe_train_dev_gap_spearman": float(residual_train_s - residual_dev_s),
            # kept for backward-compatible access by older plotting code / notebooks
            "plain_probe_pearson": float(plain_dev_p),
            "plain_probe_spearman": float(plain_dev_s),
            "residual_probe_pearson": float(residual_dev_p),
            "residual_probe_spearman": float(residual_dev_s),
        }
        print(
            f"[{tag}] L{layer + 1:>2} {method:>15}: cos(gold)={cos_vs_gold_s:.3f} cos(lex)={cos_vs_lex_s:.3f} "
            f"plain_probe(dev)={plain_dev_s:.3f} residual_probe(dev)={residual_dev_s:.3f}"
        )

    best_key = max(grid, key=lambda k: grid[k]["plain_probe_dev_spearman"])
    results = {
        "metadata": {
            "tag": tag,
            "checkpoint_path": meta["checkpoint_path"],
            "readout": meta["readout"],
            "num_examples": len(dev_rows),
            "residualize_against": args.residualize_against,
            "residualization_is_upper_bound": True,
            "residualization_note": (
                "Residual probe scores are an UPPER BOUND on non-lexical signal, "
                "not a measurement: any lexical structure the residualization "
                "target does not capture still counts as 'residual'. "
                + (
                    "content_word residualizes against a single weak feature, so "
                    "this bound is loose."
                    if args.residualize_against == "content_word"
                    else "full_lexical residualizes against a 9-feature model that "
                    "alone reaches ~0.70 Pearson on this dataset, so this bound is "
                    "substantially tighter than the content_word target."
                )
            ),
            "headline_cell": best_key,
            "headline_plain_probe_dev_pearson": grid[best_key]["plain_probe_dev_pearson"],
            "headline_plain_probe_dev_spearman": grid[best_key]["plain_probe_dev_spearman"],
            "lexical_floor_pearson": lex_pearson,
            "lexical_floor_spearman": lex_spearman,
        },
        "grid": grid,
        # top-level aliases kept for backward compatibility with existing plots/JSON readers
        "lexical_overlap_pearson": lex_pearson,
        "lexical_overlap_spearman": lex_spearman,
    }
    return results, dumps


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_single_run(results, plot_dir, filename, tag, pooling="mean_no_special"):
    layers = list(range(1, NUM_LAYERS + 1))
    plain = [results["grid"][f"layer{l}_{pooling}"]["plain_probe_dev_spearman"] for l in layers]
    residual = [results["grid"][f"layer{l}_{pooling}"]["residual_probe_dev_spearman"] for l in layers]
    cos_gold = [results["grid"][f"layer{l}_{pooling}"]["cos_vs_gold_spearman"] for l in layers]
    lex_floor = results["metadata"]["lexical_floor_spearman"]

    plt.figure(figsize=(8, 5))
    plt.plot(layers, plain, marker="o", label="Plain probe, dev (predicts gold)")
    plt.plot(layers, residual, marker="s", label="Residual probe, dev (non-lexical residual, upper bound)")
    plt.plot(layers, cos_gold, marker="^", label="Raw cosine (predicts gold)")
    plt.axhline(lex_floor, color="red", linestyle="--", label=f"Canonical lexical floor (Spearman={lex_floor:.3f})")
    plt.xlabel("BERT layer")
    plt.ylabel("Spearman correlation")
    plt.title(f"Readout vs. residual signal, {pooling} pooling ({tag})")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {filepath}")


def plot_comparison(output_dir, plot_dir, pooling="mean_no_special"):
    """Overlays every available checkpoint's dev residual-probe Spearman curve,
    plus the canonical lexical floor, at one fixed pooling method."""
    layers = list(range(1, NUM_LAYERS + 1))
    available = {}
    for tag in CHECKPOINT_TAGS:
        path = os.path.join(output_dir, f"residual_probe_{tag}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fp:
                available[tag] = json.load(fp)
    if len(available) < 2:
        return

    plt.figure(figsize=(8, 5))
    lex_floor = None
    for tag, data in available.items():
        lex_floor = data["metadata"]["lexical_floor_spearman"]
        residual = [data["grid"][f"layer{l}_{pooling}"]["residual_probe_dev_spearman"] for l in layers]
        plt.plot(layers, residual, marker="o", label=tag)

    if lex_floor is not None:
        plt.axhline(lex_floor, color="red", linestyle="--", label=f"Canonical lexical floor (Spearman={lex_floor:.3f})")
    plt.xlabel("BERT layer")
    plt.ylabel("Residual probe Spearman correlation (dev)")
    plt.title(f"Non-lexical signal by checkpoint, {pooling} pooling")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, f"residual_probe_comparison_{pooling}.png")
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison plot to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=str, nargs="+", choices=CHECKPOINT_TAGS, default=list(CANONICAL_TAGS),
        help="Which of the five canonical model conditions to analyze.",
    )
    parser.add_argument(
        "--residualize_against", type=str, default="content_word",
        choices=RESIDUALIZATION_TARGETS,
        help="content_word: OLS on a single Jaccard feature (loose upper bound, matches "
             "the original script). full_lexical: RidgeCV on a 9-feature lexical model "
             "(tighter upper bound; that model alone reaches ~0.70 Pearson on this dataset).",
    )
    parser.add_argument("--sts_train", type=str, default="data/sts-similarity-train.csv")
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--plot_dir", type=str, default="results/plots/")
    parser.add_argument(
        "--dump_predictions", action="store_true",
        help="Additionally write per-example dev predictions to "
             "<output_dir>/residual_probe_preds_<tag>.npz, so residual_bootstrap.py "
             "can compute paired confidence intervals without re-encoding. Off by "
             "default: the JSON output is byte-for-byte unchanged either way.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    for tag in args.checkpoints:
        results, dumps = run_analysis_for_tag(tag, args, device)
        save_results(results, args.output_dir, f"residual_probe_{tag}.json")
        if args.dump_predictions:
            os.makedirs(args.output_dir, exist_ok=True)
            dump_path = os.path.join(args.output_dir, f"residual_probe_preds_{tag}.npz")
            np.savez_compressed(dump_path, **dumps)
            print(f"Saved per-example dev predictions to {dump_path}")
        plot_single_run(results, args.plot_dir, f"residual_probe_{tag}_plot.png", tag)

    plot_comparison(args.output_dir, args.plot_dir)


if __name__ == "__main__":
    main()
