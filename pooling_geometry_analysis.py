#!/usr/bin/env python3

"""
Layer x pooling x representation ablation for STS.

Goal: determine whether poor STS performance at deep BERT layers is caused by
how we extract/normalize sentence representations (pooling strategy, an
anisotropic offset) rather than the layer lacking semantic information.

For every one of BERT's 12 layers, four pooling strategies, and two
representations (raw / mean-centered), this script computes cosine similarity
between the two sentences of each STS dev pair and correlates it with the
gold score. No training is involved anywhere in this script: mean-centering
uses a single global mean vector per (layer, pooling) estimated, unsupervised,
from the STS TRAIN sentences (not dev, to keep dev fully held out), and
subtracted from every embedding before taking cosine similarity.

Pooling strategies:
  - cls:            the [CLS] token's hidden state
  - mean:            mean over all non-padding tokens (attention-mask aware)
  - mean_no_special: mean over all non-padding tokens excluding [CLS] and [SEP]
  - max:             element-wise max over all non-padding tokens
                      (padding positions are masked to -inf before the max,
                      since BERT does not guarantee padding hidden states are
                      exactly zero)

This module is also the shared home for the checkpoint registry
(CHECKPOINT_REGISTRY / load_bert_for_tag) that layer_analysis.py,
lexical_baseline_check.py, residualized_probe_analysis.py, and
linear_alignment_probe.py all import, so every analysis script names its five
model conditions the same way and writes to non-colliding filenames.

Run with --checkpoints to select which of the five canonical conditions to
analyze (default: all five).
"""

import argparse
import itertools
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from bert import BertModel
from config import BertConfig
from datasets import preprocess_string
from tokenizer import BertTokenizer

NUM_LAYERS = 12
POOLING_METHODS = ["cls", "mean", "mean_no_special", "max"]
REPRESENTATIONS = ["raw", "centered"]

# ---------------------------------------------------------------------------
# Shared checkpoint registry.
#
# Every analysis script identifies model conditions by these short tags
# instead of raw --checkpoint paths, so filenames, JSON keys, and plot labels
# are consistent everywhere. The five canonical tags are random_init,
# pretrained, part1, meanpool, tunedC; tunedC_seed2026/tunedC_seed42/tunedC_L11
# are secondary tags added for the seed-stability and readout-layer checks and
# are not part of the "all five" canonical set some scripts' docstrings refer
# to. "readout" records how predict_similarity actually pooled embeddings when
# that checkpoint was TRAINED (pure metadata: none of the analyses in this
# file or the other four scripts use a checkpoint's own predict_similarity --
# they all re-pool raw hidden_states themselves via pool_layer, so this never
# changes what gets computed, only what gets reported). part1 was trained with
# BERT's pooler_output (CLS -> dense -> tanh); meanpool and tunedC were
# trained with masked_mean_pool over ALL tokens including [CLS]/[SEP], i.e.
# pooling method "mean" in this file's terms, not "mean_no_special".
# "native_pooling" records that pooling choice for scripts
# (linear_alignment_probe.py) that must pick a single pooling to represent a
# checkpoint rather than sweeping all four.
# ---------------------------------------------------------------------------
CHECKPOINT_REGISTRY = {
    "random_init": {
        "path": None,
        "readout": "n/a (random weights, never trained)",
        "native_pooling": "mean",
    },
    "pretrained": {
        "path": None,
        "readout": "n/a (pretrained bert-base-uncased, no STS finetuning)",
        "native_pooling": "mean",
    },
    "part1": {
        "path": "models/finetune-10-1e-05-sts.pt",
        "readout": "pooler_output (CLS -> dense -> tanh); dev pearson 0.4636",
        "native_pooling": "cls",
    },
    "meanpool": {
        "path": "models/finetune-10-1e-05-sts-meanpool.pt",
        "readout": "mean pooling over last_hidden_state (incl. [CLS]/[SEP]); dev pearson 0.681 (epoch 2, unregularized)",
        "native_pooling": "mean",
    },
    "tunedC": {
        "path": "models/finetune-6-1e-05-sts-tunedC.pt",
        "readout": "mean pooling over last_hidden_state (incl. [CLS]/[SEP]); dev pearson 0.7356 (epoch 4, regularized, best model)",
        "native_pooling": "mean",
    },
    # Seed replicates and the layer-11 readout test, added alongside
    # --readout_layer in multitask_classifier.py. Same config as tunedC
    # (bert_dropout 0.20, weight_decay 0.05, freeze_bert_layers 3, epochs 6,
    # patience 3), run via run_sts_seed_and_layer_sweep.sh. Dev pearson is
    # deliberately NOT filled in below until those jobs have actually run --
    # see compare_seeds.py for the seed pair's numbers once they exist.
    "tunedC_seed2026": {
        "path": "models/finetune-6-1e-05-sts-tunedC_seed2026.pt",
        "readout": "mean pooling over last_hidden_state (incl. [CLS]/[SEP]); same config as tunedC, seed 2026",
        "native_pooling": "mean",
    },
    "tunedC_seed42": {
        "path": "models/finetune-6-1e-05-sts-tunedC_seed42.pt",
        "readout": "mean pooling over last_hidden_state (incl. [CLS]/[SEP]); same config as tunedC, seed 42",
        "native_pooling": "mean",
    },
    "tunedC_L11": {
        "path": "models/finetune-6-1e-05-sts-tunedC_L11.pt",
        "readout": "mean pooling over hidden_states[10] (layer 11, incl. [CLS]/[SEP]); same config and seed as tunedC, --readout_layer 11",
        "native_pooling": "mean",
    },
}
CHECKPOINT_TAGS = tuple(CHECKPOINT_REGISTRY.keys())
# The original five, used as every script's --checkpoints DEFAULT so that
# running any analysis script with no --checkpoints flag keeps behaving
# exactly as it did before the seed/layer tags existed -- in particular it
# does not abort with a missing-checkpoint error just because
# tunedC_seed2026/tunedC_seed42/tunedC_L11 haven't been trained yet.
# CHECKPOINT_TAGS itself is still the full set and is what --choices allows,
# so the new tags remain selectable via an explicit --checkpoints.
CANONICAL_TAGS = ("random_init", "pretrained", "part1", "meanpool", "tunedC")


def load_bert_for_tag(tag, device, local_files_only):
    """
    Loads a BertModel for one of the five canonical checkpoint tags, in eval
    mode. Returns (bert, meta), where meta is the CHECKPOINT_REGISTRY entry
    plus the resolved tag, ready to embed directly into an output JSON's
    metadata block.

    Fails loudly (FileNotFoundError) if a checkpoint tag's file is missing,
    rather than silently skipping it -- callers should let this propagate.
    """
    if tag not in CHECKPOINT_REGISTRY:
        raise ValueError(f"Unknown checkpoint tag {tag!r}; choose from {CHECKPOINT_TAGS}")
    entry = CHECKPOINT_REGISTRY[tag]
    path = entry["path"]

    if tag == "random_init":
        config, _ = BertConfig.from_pretrained(
            "bert-base-uncased", local_files_only=local_files_only, return_unused_kwargs=True
        )
        # BertPreTrainedModel.from_pretrained normally sets this dynamically; we're
        # bypassing that path on purpose (to skip loading pretrained weights), so set
        # it ourselves -- BertPreTrainedModel.__init__ reads config.name_or_path.
        config.name_or_path = "bert-base-uncased-random-init"
        bert = BertModel(config)  # BertModel.__init__ already calls self.init_weights()
    elif tag == "pretrained":
        bert = BertModel.from_pretrained("bert-base-uncased", local_files_only=local_files_only)
    else:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Checkpoint for tag '{tag}' not found at '{path}'. Every analysis "
                f"script fails loudly on a missing checkpoint instead of silently "
                f"skipping it -- fetch the checkpoint or drop '{tag}' from --checkpoints."
            )
        # Only load the "bert.*" weights: the task-specific classifier heads are
        # irrelevant here and their layer names differ across MultitaskBERT versions.
        saved = torch.load(path, map_location=device, weights_only=False)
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
    meta = {"tag": tag, "checkpoint_path": path, **{k: v for k, v in entry.items() if k != "path"}}
    return bert, meta


def load_sentences(filepath, with_labels=False):
    """Reads an STS csv. Returns a list of (sent1, sent2[, label]) tuples."""
    import csv

    rows = []
    with open(filepath, "r", encoding="utf-8") as fp:
        for record in csv.DictReader(fp):
            sent1 = preprocess_string(record["sentence1"])
            sent2 = preprocess_string(record["sentence2"])
            if with_labels:
                rows.append((sent1, sent2, float(record["similarity"])))
            else:
                rows.append((sent1, sent2))
    return rows


def pool_layer(hidden_states, attention_mask, method):
    """
    hidden_states: [batch, seq_len, hidden_size] -- a single layer's output
    attention_mask: [batch, seq_len], 1 for real tokens, 0 for padding
    Returns: [batch, hidden_size]
    """
    mask = attention_mask.unsqueeze(-1).float()  # [batch, seq_len, 1]

    if method == "cls":
        return hidden_states[:, 0]

    if method == "mean":
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    if method == "mean_no_special":
        # exclude position 0 ([CLS]); [SEP] is the last real (non-padding) token
        no_special_mask = mask.clone()
        no_special_mask[:, 0, :] = 0.0
        seq_lengths = attention_mask.sum(dim=1).long()  # index of [SEP] per example
        no_special_mask[torch.arange(hidden_states.size(0)), seq_lengths - 1, :] = 0.0
        summed = (hidden_states * no_special_mask).sum(dim=1)
        counts = no_special_mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    if method == "max":
        masked = hidden_states.masked_fill(mask == 0, float("-inf"))
        return masked.max(dim=1).values

    raise ValueError(f"Unknown pooling method: {method}")


def encode_all_layers_pooled(bert, sentences, tokenizer, device, batch_size):
    """
    Runs `sentences` through BERT once and returns, for every (layer, pooling)
    combination, a [N, hidden_size] tensor of pooled embeddings.
    """
    pooled = {
        (layer, method): [] for layer in range(NUM_LAYERS) for method in POOLING_METHODS
    }

    with torch.no_grad():
        for i in tqdm(range(0, len(sentences), batch_size), desc="Encoding"):
            batch = sentences[i : i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
            token_ids = torch.LongTensor(enc["input_ids"]).to(device)
            attention_mask = torch.LongTensor(enc["attention_mask"]).to(device)

            out = bert(token_ids, attention_mask, output_hidden_states=True)

            for layer in range(NUM_LAYERS):
                layer_hidden = out["hidden_states"][layer]
                for method in POOLING_METHODS:
                    pooled[(layer, method)].append(
                        pool_layer(layer_hidden, attention_mask, method).cpu()
                    )

    return {key: torch.cat(chunks, dim=0) for key, chunks in pooled.items()}


def compute_train_means(bert, train_rows, tokenizer, device, batch_size):
    """
    Computes one global mean vector per (layer, pooling method), estimated
    over all sentence1 + sentence2 sentences of the STS TRAIN set (unsupervised,
    no labels used). Dev data is never touched here.
    """
    all_sentences = [r[0] for r in train_rows] + [r[1] for r in train_rows]
    pooled = encode_all_layers_pooled(bert, all_sentences, tokenizer, device, batch_size)
    return {key: emb.mean(dim=0, keepdim=True) for key, emb in pooled.items()}


def load_canonical_lexical_floor(output_dir):
    """
    Reads results/lexical_baseline.json (the single canonical lexical-overlap
    file produced by lexical_baseline_check.py) and returns the content-word
    Jaccard variant's (pearson, spearman) as the reference "lexical floor", or
    (None, None) if that file does not exist yet.
    """
    path = os.path.join(output_dir, "lexical_baseline.json")
    if not os.path.exists(path):
        return None, None
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    floor = data.get("variants", {}).get("content_word")
    if floor is None:
        return None, None
    return floor["pearson"], floor["spearman"]


def run_analysis_for_tag(tag, args, device):
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert, meta = load_bert_for_tag(tag, device, args.local_files_only)

    train_rows = load_sentences(args.sts_train, with_labels=False)
    dev_rows = load_sentences(args.sts_dev, with_labels=True)
    gold_scores = [r[2] for r in dev_rows]

    print(f"[{tag}] Computing global mean vectors from {len(train_rows)} STS train pairs...")
    train_means = compute_train_means(bert, train_rows, tokenizer, device, args.batch_size)

    print(f"[{tag}] Encoding {len(dev_rows)} STS dev pairs...")
    sent1_pooled = encode_all_layers_pooled(
        bert, [r[0] for r in dev_rows], tokenizer, device, args.batch_size
    )
    sent2_pooled = encode_all_layers_pooled(
        bert, [r[1] for r in dev_rows], tokenizer, device, args.batch_size
    )

    grid = {}
    for layer, method in itertools.product(range(NUM_LAYERS), POOLING_METHODS):
        emb1_raw = sent1_pooled[(layer, method)]
        emb2_raw = sent2_pooled[(layer, method)]
        mu = train_means[(layer, method)]

        for representation in REPRESENTATIONS:
            if representation == "raw":
                emb1, emb2 = emb1_raw, emb2_raw
            else:
                emb1, emb2 = emb1_raw - mu, emb2_raw - mu

            cos_sim = F.cosine_similarity(emb1, emb2, dim=-1).numpy()
            pearson_r, _ = pearsonr(cos_sim, gold_scores)
            spearman_r, _ = spearmanr(cos_sim, gold_scores)

            key = f"layer{layer + 1}_{method}_{representation}"
            grid[key] = {
                "layer": layer + 1,
                "pooling": method,
                "representation": representation,
                "pearson": float(pearson_r),
                "spearman": float(spearman_r),
                "cosine_mean": float(np.mean(cos_sim)),
                "cosine_std": float(np.std(cos_sim)),
                "cosine_min": float(np.min(cos_sim)),
                "cosine_max": float(np.max(cos_sim)),
            }

    best_key = max(grid, key=lambda k: grid[k]["spearman"])
    lex_pearson, lex_spearman = load_canonical_lexical_floor(args.output_dir)

    results = {
        "metadata": {
            "tag": tag,
            "checkpoint_path": meta["checkpoint_path"],
            "readout": meta["readout"],
            "num_examples": len(gold_scores),
            "headline_cell": best_key,
            "headline_pearson": grid[best_key]["pearson"],
            "headline_spearman": grid[best_key]["spearman"],
            "lexical_floor_pearson": lex_pearson,
            "lexical_floor_spearman": lex_spearman,
        },
        **grid,
    }
    return results


POOLING_LABELS = {"cls": "cls", "mean": "mean", "mean_no_special": "meanNS", "max": "max"}


def print_summary(results, tag):
    print(f"\n[{tag}] Full grid (layer, pooling, representation) -> Spearman (primary metric):")
    print("-" * 70)
    for layer in range(1, NUM_LAYERS + 1):
        row = []
        for method in POOLING_METHODS:
            for representation in REPRESENTATIONS:
                key = f"layer{layer}_{method}_{representation}"
                row.append(
                    f"{POOLING_LABELS[method]}/{representation[:3]}={results[key]['spearman']:.3f}"
                )
        print(f"L{layer:>2}: " + "  ".join(row))

    meta = results["metadata"]
    print(
        f"\n[{tag}] Best combination: {meta['headline_cell']} -> "
        f"Spearman={meta['headline_spearman']:.4f} (Pearson={meta['headline_pearson']:.4f})"
    )


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_heatmaps(results, plot_dir, filename, tag):
    """Heatmap cell value is SPEARMAN (the primary metric); Pearson stays in the JSON only."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    layers = list(range(1, NUM_LAYERS + 1))

    for ax, representation in zip(axes, REPRESENTATIONS):
        grid = np.zeros((len(POOLING_METHODS), NUM_LAYERS))
        for i, method in enumerate(POOLING_METHODS):
            for j, layer in enumerate(layers):
                key = f"layer{layer}_{method}_{representation}"
                grid[i, j] = results[key]["spearman"]

        im = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.7, grid.max()))
        ax.set_xticks(range(NUM_LAYERS))
        ax.set_xticklabels(layers)
        ax.set_yticks(range(len(POOLING_METHODS)))
        ax.set_yticklabels(POOLING_METHODS)
        ax.set_xlabel("BERT layer")
        ax.set_title(f"{tag} -- {representation} (Spearman)")
        for i in range(len(POOLING_METHODS)):
            for j in range(NUM_LAYERS):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                         color="white" if grid[i, j] < grid.max() * 0.7 else "black", fontsize=7)
        fig.colorbar(im, ax=ax, label="Spearman correlation with gold STS score")

    plt.suptitle(f"Pooling geometry -- {tag}")
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap to {filepath}")


def plot_checkpoint_comparison(output_dir, plot_dir, pooling="mean_no_special", representation="centered"):
    """
    Overlays per-layer Spearman curves for every checkpoint tag that already
    has a saved pooling_geometry_{tag}.json, at one fixed (pooling,
    representation) site. Generalizes the old two-line pretrained/finetuned
    "before vs. after" comparison to however many of the five tags are present.
    """
    layers = list(range(1, NUM_LAYERS + 1))
    available = {}
    for tag in CHECKPOINT_TAGS:
        path = os.path.join(output_dir, f"pooling_geometry_{tag}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fp:
                available[tag] = json.load(fp)
    if len(available) < 2:
        return

    plt.figure(figsize=(8, 5))
    for tag, data in available.items():
        curve = [data[f"layer{l}_{pooling}_{representation}"]["spearman"] for l in layers]
        plt.plot(layers, curve, marker="o", label=tag)

    plt.xlabel("BERT layer")
    plt.ylabel("Spearman correlation with gold STS score")
    plt.title(f"Pooling geometry across checkpoints ({pooling}, {representation})")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, "pooling_geometry_comparison.png")
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison plot to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=str, nargs="+", choices=CHECKPOINT_TAGS, default=list(CANONICAL_TAGS),
        help="Which of the five canonical model conditions to analyze.",
    )
    parser.add_argument("--sts_train", type=str, default="data/sts-similarity-train.csv")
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

    for tag in args.checkpoints:
        results = run_analysis_for_tag(tag, args, device)
        print_summary(results, tag)
        save_results(results, args.output_dir, f"pooling_geometry_{tag}.json")
        plot_heatmaps(results, args.plot_dir, f"pooling_geometry_{tag}_heatmap.png", tag)

    plot_checkpoint_comparison(args.output_dir, args.plot_dir)


if __name__ == "__main__":
    main()
