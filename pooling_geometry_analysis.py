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

Run once with --pretrained_only and once with --checkpoint to compare raw
pretrained bert-base-uncased against a finetuned STS checkpoint.
"""

import argparse
import csv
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
from datasets import preprocess_string
from tokenizer import BertTokenizer

NUM_LAYERS = 12
POOLING_METHODS = ["cls", "mean", "mean_no_special", "max"]
REPRESENTATIONS = ["raw", "centered"]


def load_sentences(filepath, with_labels=False):
    """Reads an STS csv. Returns a list of (sent1, sent2[, label]) tuples."""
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


def load_bert_model(args, device):
    """Returns a BertModel, either raw pretrained or loaded from a finetuned checkpoint."""
    if args.pretrained_only:
        bert = BertModel.from_pretrained(
            "bert-base-uncased", local_files_only=args.local_files_only
        )
    else:
        # Only load the "bert.*" weights: the task-specific classifier heads are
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


def run_analysis(args, device):
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert = load_bert_model(args, device)

    train_rows = load_sentences(args.sts_train, with_labels=False)
    dev_rows = load_sentences(args.sts_dev, with_labels=True)
    gold_scores = [r[2] for r in dev_rows]

    print(f"Computing global mean vectors from {len(train_rows)} STS train pairs...")
    train_means = compute_train_means(bert, train_rows, tokenizer, device, args.batch_size)

    print(f"Encoding {len(dev_rows)} STS dev pairs...")
    sent1_pooled = encode_all_layers_pooled(
        bert, [r[0] for r in dev_rows], tokenizer, device, args.batch_size
    )
    sent2_pooled = encode_all_layers_pooled(
        bert, [r[1] for r in dev_rows], tokenizer, device, args.batch_size
    )

    results = {}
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
            results[key] = {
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

    return results


POOLING_LABELS = {"cls": "cls", "mean": "mean", "mean_no_special": "meanNS", "max": "max"}


def print_summary(results):
    print("\nFull grid (layer, pooling, representation) -> Pearson:")
    print("-" * 60)
    for layer in range(1, NUM_LAYERS + 1):
        row = []
        for method in POOLING_METHODS:
            for representation in REPRESENTATIONS:
                key = f"layer{layer}_{method}_{representation}"
                row.append(
                    f"{POOLING_LABELS[method]}/{representation[:3]}={results[key]['pearson']:.3f}"
                )
        print(f"L{layer:>2}: " + "  ".join(row))

    best_key = max(results, key=lambda k: results[k]["pearson"])
    print(f"\nBest combination: {best_key} -> Pearson={results[best_key]['pearson']:.4f}")


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_heatmaps(results, output_dir, filename, title_prefix):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    layers = list(range(1, NUM_LAYERS + 1))

    for ax, representation in zip(axes, REPRESENTATIONS):
        grid = np.zeros((len(POOLING_METHODS), NUM_LAYERS))
        for i, method in enumerate(POOLING_METHODS):
            for j, layer in enumerate(layers):
                key = f"layer{layer}_{method}_{representation}"
                grid[i, j] = results[key]["pearson"]

        im = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.7, grid.max()))
        ax.set_xticks(range(NUM_LAYERS))
        ax.set_xticklabels(layers)
        ax.set_yticks(range(len(POOLING_METHODS)))
        ax.set_yticklabels(POOLING_METHODS)
        ax.set_xlabel("BERT layer")
        ax.set_title(f"{title_prefix} -- {representation}")
        for i in range(len(POOLING_METHODS)):
            for j in range(NUM_LAYERS):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                         color="white" if grid[i, j] < grid.max() * 0.7 else "black", fontsize=7)
        fig.colorbar(im, ax=ax, label="Pearson r")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, default="models/finetune-10-1e-05-sts.pt",
        help="Path to a finetuned MultitaskBERT checkpoint (ignored if --pretrained_only is set).",
    )
    parser.add_argument(
        "--pretrained_only", action="store_true",
        help="Skip loading a checkpoint and use raw pretrained bert-base-uncased instead.",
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
    print_summary(results)

    tag = "pretrained" if args.pretrained_only else "finetuned"
    save_results(results, args.output_dir, f"pooling_geometry_{tag}.json")
    plot_heatmaps(
        results, args.output_dir, f"pooling_geometry_{tag}_heatmap.png",
        title_prefix="Pretrained BERT" if args.pretrained_only else "Finetuned BERT",
    )


if __name__ == "__main__":
    main()
