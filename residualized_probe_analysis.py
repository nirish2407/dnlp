#!/usr/bin/env python3

"""
Residualized linear probe: is there non-lexical semantic signal in BERT's
representations, and if so, where (which layer, which pooling, which
checkpoint)?

This determines whether the "distillation" direction (teaching cosine
similarity to expose information it currently misses) is worth pursuing at
all: if representations contain nothing beyond word overlap for this task,
there is nothing non-lexical left to distill.

For each (layer, pooling, checkpoint) combination we report three things:
  1. cos_vs_gold / cos_vs_lexical: how well raw cosine similarity at that
     representation correlates with the gold score, and with the lexical
     overlap baseline itself (answers "is this layer just recomputing word
     overlap?").
  2. plain probe: a Ridge-regularized linear probe on [u, v, |u-v|],
     fit on STS TRAIN, evaluated on STS DEV, predicting the raw gold score.
     This is the total linearly-decodable signal.
  3. residual probe: gold ~ lexical_overlap is fit on TRAIN (ordinary least
     squares); the same fitted line is used to residualize both TRAIN and
     DEV gold scores. The linear probe is then fit on TRAIN to predict the
     TRAIN residual, and evaluated on the DEV residual. This isolates the
     part of human similarity judgment that word overlap cannot explain.

Three checkpoints are compared: pretrained bert-base-uncased, the finetuned
STS checkpoint, and a RANDOMLY INITIALIZED BertModel (same architecture, no
training at all). The random-init run is a control: if its probe scores are
close to the pretrained/finetuned probes, that means the probe is partly
exploiting its own capacity in a high-dimensional space rather than reading
real information out of the representation, and the other results must be
discounted accordingly.

Both Pearson and Spearman are reported; Spearman is the primary metric
throughout, per standard STS practice.
"""

import argparse
import itertools
import json
import os
import string

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

from base_bert import BertPreTrainedModel
from bert import BertModel
from config import BertConfig
from pooling_geometry_analysis import POOLING_METHODS, encode_all_layers_pooled, load_sentences
from tokenizer import BertTokenizer

NUM_LAYERS = 12
ALPHAS = np.logspace(-2, 4, 13)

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


def content_word_jaccard(sent1, sent2):
    """Jaccard overlap over lowercased tokens, excluding stopwords and punctuation."""
    words1 = {w for w in sent1.split() if w not in PUNCT and w not in STOPWORDS}
    words2 = {w for w in sent2.split() if w not in PUNCT and w not in STOPWORDS}
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    return len(words1 & words2) / len(words1 | words2)


def load_bert_model(args, device):
    """Returns a BertModel: randomly initialized, raw pretrained, or loaded from a checkpoint."""
    if args.random_init:
        config, _ = BertConfig.from_pretrained(
            "bert-base-uncased", local_files_only=args.local_files_only, return_unused_kwargs=True
        )
        # BertPreTrainedModel.from_pretrained normally sets this dynamically; we're
        # bypassing that path on purpose (to skip loading pretrained weights), so set
        # it ourselves -- BertPreTrainedModel.__init__ reads config.name_or_path.
        config.name_or_path = "bert-base-uncased-random-init"
        bert = BertModel(config)  # BertModel.__init__ already calls self.init_weights()
    elif args.pretrained_only:
        bert = BertModel.from_pretrained(
            "bert-base-uncased", local_files_only=args.local_files_only
        )
    else:
        # Only load the "bert.*" weights: task-specific classifier heads are
        # irrelevant here and their layer names differ across MultitaskBERT versions.
        saved = torch.load(args.checkpoint, map_location=device)
        config = saved["model_config"]
        bert = BertModel.from_pretrained(
            "bert-base-uncased", local_files_only=config.local_files_only
        )
        bert_state_dict = {
            k[len("bert."):]: v for k, v in saved["model"].items() if k.startswith("bert.")
        }
        bert.load_state_dict(bert_state_dict)

    bert = bert.to(device)
    bert.eval()
    return bert


def build_probe_features(u, v):
    """[u, v, |u-v|] -- as specified for the residualized probe."""
    diff = torch.abs(u - v)
    return torch.cat([u, v, diff], dim=-1).numpy()


def run_analysis(args, device):
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert = load_bert_model(args, device)

    train_rows = load_sentences(args.sts_train, with_labels=True)
    dev_rows = load_sentences(args.sts_dev, with_labels=True)
    y_train = np.array([r[2] for r in train_rows])
    y_dev = np.array([r[2] for r in dev_rows])

    lex_train = np.array([content_word_jaccard(r[0], r[1]) for r in train_rows])
    lex_dev = np.array([content_word_jaccard(r[0], r[1]) for r in dev_rows])

    lex_pearson, _ = pearsonr(lex_dev, y_dev)
    lex_spearman, _ = spearmanr(lex_dev, y_dev)
    print(f"Content-word lexical overlap vs gold (dev): pearson={lex_pearson:.4f} spearman={lex_spearman:.4f}")

    # Fit gold ~ lexical_overlap on TRAIN only; residualize both splits with that fit.
    lex_regressor = LinearRegression().fit(lex_train.reshape(-1, 1), y_train)
    residual_train = y_train - lex_regressor.predict(lex_train.reshape(-1, 1))
    residual_dev = y_dev - lex_regressor.predict(lex_dev.reshape(-1, 1))

    print(f"Encoding {len(train_rows)} STS train pairs...")
    train_sent1_pooled = encode_all_layers_pooled(
        bert, [r[0] for r in train_rows], tokenizer, device, args.batch_size
    )
    train_sent2_pooled = encode_all_layers_pooled(
        bert, [r[1] for r in train_rows], tokenizer, device, args.batch_size
    )
    print(f"Encoding {len(dev_rows)} STS dev pairs...")
    dev_sent1_pooled = encode_all_layers_pooled(
        bert, [r[0] for r in dev_rows], tokenizer, device, args.batch_size
    )
    dev_sent2_pooled = encode_all_layers_pooled(
        bert, [r[1] for r in dev_rows], tokenizer, device, args.batch_size
    )

    results = {
        "lexical_overlap_pearson": float(lex_pearson),
        "lexical_overlap_spearman": float(lex_spearman),
        "grid": {},
    }

    for layer, method in itertools.product(range(NUM_LAYERS), POOLING_METHODS):
        u_train, v_train = train_sent1_pooled[(layer, method)], train_sent2_pooled[(layer, method)]
        u_dev, v_dev = dev_sent1_pooled[(layer, method)], dev_sent2_pooled[(layer, method)]

        # raw cosine similarity: vs gold, and vs the lexical overlap baseline itself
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

        # plain probe: predict raw gold
        plain_probe = RidgeCV(alphas=ALPHAS).fit(X_train_scaled, y_train)
        plain_preds = plain_probe.predict(X_dev_scaled)
        plain_p, _ = pearsonr(plain_preds, y_dev)
        plain_s, _ = spearmanr(plain_preds, y_dev)

        # residual probe: predict the part gold that lexical overlap cannot explain
        residual_probe = RidgeCV(alphas=ALPHAS).fit(X_train_scaled, residual_train)
        residual_preds = residual_probe.predict(X_dev_scaled)
        residual_p, _ = pearsonr(residual_preds, residual_dev)
        residual_s, _ = spearmanr(residual_preds, residual_dev)

        key = f"layer{layer + 1}_{method}"
        results["grid"][key] = {
            "layer": layer + 1,
            "pooling": method,
            "cos_vs_gold_pearson": float(cos_vs_gold_p),
            "cos_vs_gold_spearman": float(cos_vs_gold_s),
            "cos_vs_lexical_pearson": float(cos_vs_lex_p),
            "cos_vs_lexical_spearman": float(cos_vs_lex_s),
            "plain_probe_pearson": float(plain_p),
            "plain_probe_spearman": float(plain_s),
            "residual_probe_pearson": float(residual_p),
            "residual_probe_spearman": float(residual_s),
        }
        print(
            f"L{layer + 1:>2} {method:>15}: cos(gold)={cos_vs_gold_s:.3f} cos(lex)={cos_vs_lex_s:.3f} "
            f"plain_probe={plain_s:.3f} residual_probe={residual_s:.3f}"
        )

    return results


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_single_run(results, output_dir, filename, title_suffix, pooling="cls"):
    layers = list(range(1, NUM_LAYERS + 1))
    plain = [results["grid"][f"layer{l}_{pooling}"]["plain_probe_spearman"] for l in layers]
    residual = [results["grid"][f"layer{l}_{pooling}"]["residual_probe_spearman"] for l in layers]
    cos_gold = [results["grid"][f"layer{l}_{pooling}"]["cos_vs_gold_spearman"] for l in layers]
    lex_floor = results["lexical_overlap_spearman"]

    plt.figure(figsize=(8, 5))
    plt.plot(layers, plain, marker="o", label="Plain probe (predicts gold)")
    plt.plot(layers, residual, marker="s", label="Residual probe (predicts non-lexical residual)")
    plt.plot(layers, cos_gold, marker="^", label="Raw cosine (predicts gold)")
    plt.axhline(lex_floor, color="red", linestyle="--", label=f"Lexical floor (Spearman={lex_floor:.3f})")
    plt.xlabel("BERT layer")
    plt.ylabel("Spearman correlation")
    plt.title(f"Readout vs. residual signal, {pooling} pooling ({title_suffix})")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {filepath}")


def plot_comparison(output_dir, pooling="cls"):
    """If pretrained, finetuned, and random_init results all exist, overlay their
    residual-probe Spearman curves plus the lexical floor on one plot."""
    tags = ["pretrained", "finetuned", "random_init"]
    paths = {tag: os.path.join(output_dir, f"residual_probe_{tag}.json") for tag in tags}
    if not all(os.path.exists(p) for p in paths.values()):
        return

    layers = list(range(1, NUM_LAYERS + 1))
    plt.figure(figsize=(8, 5))
    lex_floor = None
    for tag in tags:
        with open(paths[tag], "r", encoding="utf-8") as fp:
            data = json.load(fp)
        lex_floor = data["lexical_overlap_spearman"]
        residual = [data["grid"][f"layer{l}_{pooling}"]["residual_probe_spearman"] for l in layers]
        plt.plot(layers, residual, marker="o", label=f"{tag} (residual probe)")

    plt.axhline(lex_floor, color="red", linestyle="--", label=f"Lexical floor (Spearman={lex_floor:.3f})")
    plt.xlabel("BERT layer")
    plt.ylabel("Residual probe Spearman correlation")
    plt.title(f"Non-lexical signal by checkpoint, {pooling} pooling")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    filepath = os.path.join(output_dir, f"residual_probe_comparison_{pooling}.png")
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison plot to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, default="models/finetune-10-1e-05-sts.pt",
        help="Path to a finetuned MultitaskBERT checkpoint (ignored if --pretrained_only or --random_init is set).",
    )
    parser.add_argument(
        "--pretrained_only", action="store_true",
        help="Skip loading a checkpoint and use raw pretrained bert-base-uncased instead.",
    )
    parser.add_argument(
        "--random_init", action="store_true",
        help="Use a randomly initialized BertModel (same architecture, no training) as a control.",
    )
    parser.add_argument("--sts_train", type=str, default="data/sts-similarity-train.csv")
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    results = run_analysis(args, device)

    tag = "random_init" if args.random_init else ("pretrained" if args.pretrained_only else "finetuned")
    save_results(results, args.output_dir, f"residual_probe_{tag}.json")
    plot_single_run(
        results, args.output_dir, f"residual_probe_{tag}_cls_plot.png",
        title_suffix=tag,
    )
    plot_comparison(args.output_dir)


if __name__ == "__main__":
    main()
