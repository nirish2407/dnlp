#!/usr/bin/env python3

"""
How much of STS is just word overlap? Computes three Jaccard variants against
gold, no BERT involved.

This is the one place that number gets computed now. It used to be done two
different ways (plain whitespace Jaccard here at ~0.555, content-word Jaccard
inside residualized_probe_analysis.py at ~0.662) under similar names in
different files, which was asking for someone to quote the wrong one.
content_word is the canonical "lexical floor" everything else references.

--checkpoints does a separate per-layer thing: correlate each layer's cosine
with gold AND with the lexical floor, to see if a layer is just recomputing
word overlap.
"""

# Lives in analysis/2_Semantic_Textual_Similarity/, but tokenizer.py stays at the repo root. Puts the
# root on sys.path regardless of the caller's cwd, so
# `python analysis/2_Semantic_Textual_Similarity/lexical_baseline_check.py` from the repo root (the
# convention every scripts/2_Semantic_Textual_Similarity/ job uses) resolves it.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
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

# hardcoded so we don't need nltk as a dependency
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
    return _jaccard(set(sent1.split()), set(sent2.split()))


def punct_stripped_jaccard(sent1, sent2):
    words1 = {w for w in sent1.split() if w not in PUNCT}
    words2 = {w for w in sent2.split() if w not in PUNCT}
    return _jaccard(words1, words2)


def content_word_jaccard(sent1, sent2):
    """Punctuation and stopwords both stripped. This is the lexical floor
    everything else in the project references."""
    words1 = {w for w in sent1.split() if w not in PUNCT and w not in STOPWORDS}
    words2 = {w for w in sent2.split() if w not in PUNCT and w not in STOPWORDS}
    return _jaccard(words1, words2)


LEXICAL_VARIANTS = {
    "plain": plain_jaccard,
    "punct_stripped": punct_stripped_jaccard,
    "content_word": content_word_jaccard,
}


def compute_canonical_lexical_baseline(sts_dev_path):
    """All three variants vs gold on dev. Pure text stats, no model, so this
    doesn't depend on --checkpoints at all."""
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
    print("layer | cos~gold P | cos~gold S | cos~lex P | cos~lex S")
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
        help="which model conditions to run the layer-wise check on.",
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
    parser.add_argument("--output_dir", type=str, default="analysis/2_Semantic_Textual_Similarity/diag/")
    parser.add_argument("--plot_dir", type=str, default="analysis/2_Semantic_Textual_Similarity/plots/")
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
