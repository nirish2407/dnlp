#!/usr/bin/env python3

"""
Canonical lexical-overlap baseline, plus a per-checkpoint layer-wise control.

This is the SINGLE source of truth for "how well does surface word overlap
alone predict gold STS similarity." It used to be computed two different,
inconsistent ways in this project: a plain whitespace Jaccard here (~0.555
Pearson) and a separately-implemented content-word Jaccard inside
residualized_probe_analysis.py (~0.662 Pearson) -- two different numbers
under similar-sounding names in different JSON files, which is exactly the
kind of thing that gets misquoted. This script now computes all three
variants side by side, in one place, and every other script imports either
the content_word_jaccard() function directly or reads the canonical
results/lexical_baseline.json for the reference number:

  - plain:        Jaccard over raw whitespace tokens (includes punctuation
                   tokens produced by datasets.preprocess_string, and
                   stopwords)
  - punct_stripped: same as plain but punctuation tokens removed, stopwords kept
  - content_word: punctuation AND stopwords removed (the strongest, and the
                   one designated canonical "lexical floor" used as the
                   reference line in every other script's plots)

The lexical variants above are checkpoint-independent (pure text statistics)
and are always computed once, regardless of --checkpoints, into
results/lexical_baseline.json.

Separately, --checkpoints controls a second, checkpoint-DEPENDENT analysis:
for each requested model condition, per-layer correlation between that
layer's cosine similarity and (a) gold and (b) the canonical content-word
lexical floor -- this shows whether a layer's gold-correlation is mostly
riding on a lexical-overlap signal, or capturing something the lexical
baseline misses. Saved to results/lexical_baseline_{tag}.json.
"""

import argparse
import json
import os
import string

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from pooling_geometry_analysis import (
    CANONICAL_TAGS,
    CHECKPOINT_TAGS,
    encode_all_layers_pooled,
    load_bert_for_tag,
    load_sentences,
)
from tokenizer import BertTokenizer

NUM_LAYERS = 12

# Standard NLTK-style English stopword list (hardcoded to avoid a new dependency).
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "of", "for", "with", "as", "by", "and", "or",
    "but", "if", "it", "its", "this", "that", "these", "those", "he", "she",
    "his", "her", "they", "their", "them", "i", "you", "we", "who", "what",
    "which", "there", "here", "do", "does", "did", "has", "have", "had",
    "will", "would", "can", "could", "should", "shall", "may", "might",
    "not", "no", "so", "than", "then", "too", "very", "s", "t", "d", "ll",
    "m", "re", "ve", "y",
}
PUNCT = set(string.punctuation)


def _jaccard(words1, words2):
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    return len(words1 & words2) / len(words1 | words2)


def plain_jaccard(sent1, sent2):
    """Jaccard over raw whitespace tokens: punctuation and stopwords both count."""
    return _jaccard(set(sent1.split()), set(sent2.split()))


def punct_stripped_jaccard(sent1, sent2):
    """Jaccard with punctuation tokens removed; stopwords still count."""
    words1 = {w for w in sent1.split() if w not in PUNCT}
    words2 = {w for w in sent2.split() if w not in PUNCT}
    return _jaccard(words1, words2)


def content_word_jaccard(sent1, sent2):
    """
    Jaccard with punctuation AND stopwords removed. This is the canonical
    "lexical floor" every other script in this project references.
    """
    words1 = {w for w in sent1.split() if w not in PUNCT and w not in STOPWORDS}
    words2 = {w for w in sent2.split() if w not in PUNCT and w not in STOPWORDS}
    return _jaccard(words1, words2)


LEXICAL_VARIANTS = {
    "plain": plain_jaccard,
    "punct_stripped": punct_stripped_jaccard,
    "content_word": content_word_jaccard,
}


def compute_canonical_lexical_baseline(sts_dev_path):
    """
    Computes all three Jaccard variants against gold on STS dev, for every
    variant, both Pearson and Spearman. No BERT model or training is involved
    -- this is a pure text statistic and does not depend on --checkpoints.
    """
    rows = load_sentences(sts_dev_path, with_labels=True)
    gold = [r[2] for r in rows]

    variants = {}
    for name, fn in LEXICAL_VARIANTS.items():
        scores = [fn(r[0], r[1]) for r in rows]
        p, _ = pearsonr(scores, gold)
        s, _ = spearmanr(scores, gold)
        variants[name] = {"pearson": float(p), "spearman": float(s)}
        print(f"  {name:15s} pearson={p:.4f} spearman={s:.4f}")

    return {
        "metadata": {
            "num_examples": len(rows),
            "canonical_variant": "content_word",
            "canonical_pearson": variants["content_word"]["pearson"],
            "canonical_spearman": variants["content_word"]["spearman"],
        },
        "variants": variants,
    }


def run_layerwise_check_for_tag(tag, canonical, args, device):
    """Per-layer cos_vs_gold / cos_vs_lexical at one pooling method, for one checkpoint tag."""
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert, meta = load_bert_for_tag(tag, device, args.local_files_only)

    rows = load_sentences(args.sts_dev, with_labels=True)
    gold = [r[2] for r in rows]
    lexical_overlap = [content_word_jaccard(r[0], r[1]) for r in rows]

    sent1_pooled = encode_all_layers_pooled(
        bert, [r[0] for r in rows], tokenizer, device, args.batch_size
    )
    sent2_pooled = encode_all_layers_pooled(
        bert, [r[1] for r in rows], tokenizer, device, args.batch_size
    )

    per_layer = []
    print(f"\n[{tag}] pooling={args.pooling}")
    print(f"{'layer':>5} | {'cos~gold P':>10} | {'cos~gold S':>10} | {'cos~lex P':>9} | {'cos~lex S':>9}")
    print("-" * 60)
    for layer in range(NUM_LAYERS):
        cos = F.cosine_similarity(
            sent1_pooled[(layer, args.pooling)], sent2_pooled[(layer, args.pooling)], dim=-1
        ).numpy()
        r_gold_p, _ = pearsonr(cos, gold)
        r_gold_s, _ = spearmanr(cos, gold)
        r_lex_p, _ = pearsonr(cos, lexical_overlap)
        r_lex_s, _ = spearmanr(cos, lexical_overlap)
        print(f"{layer + 1:>5} | {r_gold_p:>10.4f} | {r_gold_s:>10.4f} | {r_lex_p:>9.4f} | {r_lex_s:>9.4f}")
        per_layer.append({
            "layer": layer + 1,
            "cos_vs_gold_pearson": float(r_gold_p),
            "cos_vs_gold_spearman": float(r_gold_s),
            "cos_vs_lexical_pearson": float(r_lex_p),
            "cos_vs_lexical_spearman": float(r_lex_s),
        })

    best = max(per_layer, key=lambda r: r["cos_vs_gold_spearman"])
    return {
        "metadata": {
            "tag": tag,
            "checkpoint_path": meta["checkpoint_path"],
            "readout": meta["readout"],
            "pooling_used": args.pooling,
            "num_examples": len(rows),
            "headline_pearson": best["cos_vs_gold_pearson"],
            "headline_spearman": best["cos_vs_gold_spearman"],
            "lexical_floor_pearson": canonical["metadata"]["canonical_pearson"],
            "lexical_floor_spearman": canonical["metadata"]["canonical_spearman"],
        },
        "per_layer": per_layer,
    }


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_layerwise(results, plot_dir, filename, tag):
    layers = [r["layer"] for r in results["per_layer"]]
    cos_vs_gold = [r["cos_vs_gold_spearman"] for r in results["per_layer"]]
    lex_floor = results["metadata"]["lexical_floor_spearman"]
    pooling = results["metadata"]["pooling_used"]

    plt.figure(figsize=(8, 5))
    plt.plot(layers, cos_vs_gold, marker="o", label=f"Layer cosine vs. gold ({pooling})")
    if lex_floor is not None:
        plt.axhline(lex_floor, color="red", linestyle="--",
                    label=f"Canonical lexical floor (content-word Jaccard, Spearman={lex_floor:.3f})")
    plt.xlabel("BERT layer")
    plt.ylabel("Spearman correlation with gold STS score")
    plt.title(f"Layer-wise cosine vs. lexical overlap floor ({tag}, {pooling})")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=str, nargs="+", choices=CHECKPOINT_TAGS, default=list(CANONICAL_TAGS),
        help="Which of the five canonical model conditions to run the layer-wise check for.",
    )
    parser.add_argument(
        "--pooling", type=str, default="mean_no_special",
        choices=["cls", "mean", "mean_no_special", "max"],
        help="Pooling used for the per-checkpoint layer-wise check. Was hardcoded to 'cls' "
             "(the weakest readout throughout this project); default is now the empirically "
             "strongest pooling. Pass --pooling cls to reproduce the original behavior.",
    )
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--plot_dir", type=str, default="results/plots/")
    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    print("Canonical lexical baseline (checkpoint-independent):")
    canonical = compute_canonical_lexical_baseline(args.sts_dev)
    save_results(canonical, args.output_dir, "lexical_baseline.json")

    for tag in args.checkpoints:
        results = run_layerwise_check_for_tag(tag, canonical, args, device)
        save_results(results, args.output_dir, f"lexical_baseline_{tag}.json")
        plot_layerwise(results, args.plot_dir, f"lexical_baseline_{tag}_plot.png", tag)


if __name__ == "__main__":
    main()
