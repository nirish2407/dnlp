#!/usr/bin/env python3

"""
Layer-wise analysis of BERT for Semantic Textual Similarity (STS).

For every layer of BERT, this script extracts the [CLS] token representation
for each sentence in a pair, computes their cosine similarity, and correlates
that similarity with the gold STS score. This lets us see which layer is most
predictive of similarity overall, and whether different similarity regimes
(low/medium/high) are best captured by different layers.

This script is deliberately CLS-only by design (that is its documented,
narrow purpose): the exhaustive layer x pooling x representation sweep lives
in pooling_geometry_analysis.py. Use --checkpoints to select which of the
five canonical model conditions to run (default: all five); each produces
its own JSON/plot, plus one combined comparison plot across whichever
checkpoints have been run.

This script is inference-only: no training happens here.
"""

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets import preprocess_string
from pooling_geometry_analysis import CANONICAL_TAGS, CHECKPOINT_TAGS, load_bert_for_tag
from tokenizer import BertTokenizer

NUM_LAYERS = 12
# Half-open bounds [low, high) except the last regime, which is closed on both
# ends so that a gold score of exactly 5.0 is still included.
REGIMES = {
    "low (0-2)": (0.0, 2.0),
    "medium (2-4)": (2.0, 4.0),
    "high (4-5)": (4.0, 5.0),
}


class STSDataset(Dataset):
    """Loads sentence pairs and gold scores from the STS dev csv."""

    def __init__(self, filepath):
        self.data = []
        with open(filepath, "r", encoding="utf-8") as fp:
            for record in csv.DictReader(fp):
                self.data.append(
                    (
                        preprocess_string(record["sentence1"]),
                        preprocess_string(record["sentence2"]),
                        float(record["similarity"]),
                    )
                )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch, tokenizer):
    sent1 = [x[0] for x in batch]
    sent2 = [x[1] for x in batch]
    labels = [x[2] for x in batch]

    encoding1 = tokenizer(sent1, return_tensors="pt", padding=True, truncation=True)
    encoding2 = tokenizer(sent2, return_tensors="pt", padding=True, truncation=True)

    return {
        "token_ids_1": torch.LongTensor(encoding1["input_ids"]),
        "attention_mask_1": torch.LongTensor(encoding1["attention_mask"]),
        "token_ids_2": torch.LongTensor(encoding2["input_ids"]),
        "attention_mask_2": torch.LongTensor(encoding2["attention_mask"]),
        "labels": torch.DoubleTensor(labels),
    }


def compute_layerwise_similarities(bert, dataloader, device):
    """
    Runs both sentences of every pair through BERT with output_hidden_states=True
    and returns, for each of the 12 layers, the cosine similarity between the
    [CLS] tokens of the two sentences, together with the gold scores.
    """
    per_layer_preds = [[] for _ in range(NUM_LAYERS)]
    gold_scores = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding STS dev pairs", disable=False):
            token_ids_1 = batch["token_ids_1"].to(device)
            attention_mask_1 = batch["attention_mask_1"].to(device)
            token_ids_2 = batch["token_ids_2"].to(device)
            attention_mask_2 = batch["attention_mask_2"].to(device)

            out1 = bert(token_ids_1, attention_mask_1, output_hidden_states=True)
            out2 = bert(token_ids_2, attention_mask_2, output_hidden_states=True)

            for layer_idx in range(NUM_LAYERS):
                cls_1 = out1["hidden_states"][layer_idx][:, 0]
                cls_2 = out2["hidden_states"][layer_idx][:, 0]
                cos_sim = F.cosine_similarity(cls_1, cls_2, dim=-1)
                per_layer_preds[layer_idx].extend(cos_sim.cpu().tolist())

            gold_scores.extend(batch["labels"].tolist())

    return per_layer_preds, gold_scores


def compute_correlations_per_layer(per_layer_preds, gold_scores, indices=None):
    """Computes BOTH Pearson and Spearman per layer, optionally restricted to a
    subset of indices. Returns a list of {"pearson": ..., "spearman": ...} dicts."""
    correlations = []
    for layer_preds in per_layer_preds:
        if indices is not None:
            preds = [layer_preds[i] for i in indices]
            gold = [gold_scores[i] for i in indices]
        else:
            preds = layer_preds
            gold = gold_scores
        p, _ = pearsonr(preds, gold)
        s, _ = spearmanr(preds, gold)
        correlations.append({"pearson": float(p), "spearman": float(s)})
    return correlations


def run_analysis_for_tag(tag, args, device):
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    dataset = STSDataset(args.sts_dev)
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=args.batch_size,
        collate_fn=lambda batch: collate_fn(batch, tokenizer),
    )

    bert, meta = load_bert_for_tag(tag, device, args.local_files_only)
    per_layer_preds, gold_scores = compute_layerwise_similarities(bert, dataloader, device)

    overall = compute_correlations_per_layer(per_layer_preds, gold_scores)

    print(f"\n[{tag}] Layer | Pearson | Spearman (primary)")
    print("-" * 38)
    for layer_idx, corr in enumerate(overall, start=1):
        print(f"{layer_idx:>5} | {corr['pearson']:>7.4f} | {corr['spearman']:>8.4f}")

    # Split the dev set into similarity regimes and find the best layer within each.
    # NOTE: correlations computed within a restricted gold-score range are
    # mechanically attenuated relative to the overall correlation (range
    # restriction) -- these numbers are only meaningful compared to another
    # model's numbers under the SAME restriction, never against the overall figure.
    regime_results = {}
    max_score = max(high for _, high in REGIMES.values())
    for regime_name, (low, high) in REGIMES.items():
        if high == max_score:
            indices = [i for i, score in enumerate(gold_scores) if low <= score <= high]
        else:
            indices = [i for i, score in enumerate(gold_scores) if low <= score < high]
        if not indices:
            continue
        regime_correlations = compute_correlations_per_layer(per_layer_preds, gold_scores, indices)
        best_layer = max(range(NUM_LAYERS), key=lambda i: regime_correlations[i]["spearman"])
        regime_results[regime_name] = {
            "num_examples": len(indices),
            "correlations_per_layer": regime_correlations,
            "best_layer": best_layer + 1,
            "best_layer_pearson": regime_correlations[best_layer]["pearson"],
            "best_layer_spearman": regime_correlations[best_layer]["spearman"],
        }
        print(
            f"[{tag}] {regime_name}: n={len(indices)}, best layer={best_layer + 1} "
            f"(Spearman={regime_correlations[best_layer]['spearman']:.4f})"
        )

    best_layer = max(range(NUM_LAYERS), key=lambda i: overall[i]["spearman"])
    results = {
        "metadata": {
            "tag": tag,
            "checkpoint_path": meta["checkpoint_path"],
            "readout": meta["readout"],
            "num_examples": len(gold_scores),
            "best_layer": best_layer + 1,
            "headline_pearson": overall[best_layer]["pearson"],
            "headline_spearman": overall[best_layer]["spearman"],
        },
        "correlations_per_layer": overall,
        "regimes": regime_results,
    }
    return results


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_layerwise_correlations(results, plot_dir, filename, tag):
    layers = list(range(1, NUM_LAYERS + 1))
    spearman = [c["spearman"] for c in results["correlations_per_layer"]]

    plt.figure(figsize=(8, 5))
    plt.plot(layers, spearman, marker="o")
    plt.xlabel("BERT layer")
    plt.ylabel("Spearman correlation with gold STS score")
    plt.title(f"Layer-wise STS performance ([CLS] cosine similarity) -- {tag}")
    plt.xticks(layers)
    plt.grid(True)

    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {filepath}")


def plot_all_checkpoints_comparison(output_dir, plot_dir):
    """Overlays the per-layer Spearman curve for every checkpoint tag that
    currently has a saved layer_analysis_{tag}.json. Generalizes the old
    two-line pretrained/finetuned "before vs. after" comparison to however
    many of the five tags are present."""
    layers = list(range(1, NUM_LAYERS + 1))
    available = {}
    for tag in CHECKPOINT_TAGS:
        path = os.path.join(output_dir, f"layer_analysis_{tag}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fp:
                available[tag] = json.load(fp)
    if len(available) < 2:
        return

    plt.figure(figsize=(8, 5))
    for tag, data in available.items():
        curve = [c["spearman"] for c in data["correlations_per_layer"]]
        plt.plot(layers, curve, marker="o", label=tag)

    plt.xlabel("BERT layer")
    plt.ylabel("Spearman correlation with gold STS score")
    plt.title("Layer-wise STS performance ([CLS] cosine similarity) across checkpoints")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, "layer_analysis_comparison.png")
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
        "--sts_dev", type=str, default="data/sts-similarity-dev.csv",
        help="Path to the STS dev csv (columns: id, sentence1, sentence2, similarity).",
    )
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
        save_results(results, args.output_dir, f"layer_analysis_{tag}.json")
        plot_layerwise_correlations(results, args.plot_dir, f"layer_analysis_{tag}_plot.png", tag)

    plot_all_checkpoints_comparison(args.output_dir, args.plot_dir)


if __name__ == "__main__":
    main()
