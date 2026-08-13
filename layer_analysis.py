#!/usr/bin/env python3

"""
Layer-wise analysis of BERT for Semantic Textual Similarity (STS).

For every layer of BERT, this script extracts the [CLS] token representation
for each sentence in a pair, computes their cosine similarity, and correlates
that similarity with the gold STS score (Pearson correlation). This lets us
see which layer is most predictive of similarity overall, and whether
different similarity regimes (low/medium/high) are best captured by
different layers, instead of always using the final layer as the baseline
(predict_similarity in multitask_classifier.py) does.

This script is inference-only: no training happens here.
"""

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from bert import BertModel
from datasets import preprocess_string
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


def load_bert_model(args, device):
    """Returns a BertModel, either raw pretrained or loaded from a finetuned checkpoint."""
    if args.pretrained_only:
        bert = BertModel.from_pretrained(
            "bert-base-uncased", local_files_only=args.local_files_only
        )
    else:
        # Only load the "bert.*" weights from the checkpoint: the task-specific
        # classifier heads (sentiment/paraphrase/similarity) are irrelevant here
        # and their layer names have changed across versions of MultitaskBERT.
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


def compute_pearson_per_layer(per_layer_preds, gold_scores, indices=None):
    """Computes Pearson correlation per layer, optionally restricted to a subset of indices."""
    correlations = []
    for layer_preds in per_layer_preds:
        if indices is not None:
            preds = [layer_preds[i] for i in indices]
            gold = [gold_scores[i] for i in indices]
        else:
            preds = layer_preds
            gold = gold_scores
        corr, _ = pearsonr(preds, gold)
        correlations.append(corr)
    return correlations


def run_analysis(args, device):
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

    bert = load_bert_model(args, device)
    per_layer_preds, gold_scores = compute_layerwise_similarities(bert, dataloader, device)

    overall_correlations = compute_pearson_per_layer(per_layer_preds, gold_scores)

    print("\nLayer | Pearson correlation")
    print("-" * 26)
    for layer_idx, corr in enumerate(overall_correlations, start=1):
        print(f"{layer_idx:>5} | {corr:.4f}")

    # Split the dev set into similarity regimes and find the best layer within each
    regime_results = {}
    max_score = max(high for _, high in REGIMES.values())
    for regime_name, (low, high) in REGIMES.items():
        # Half-open [low, high) so boundary scores (e.g. 2.0, 4.0) fall into exactly
        # one regime; the top regime is closed on the right to include the max score.
        if high == max_score:
            indices = [i for i, score in enumerate(gold_scores) if low <= score <= high]
        else:
            indices = [i for i, score in enumerate(gold_scores) if low <= score < high]
        if not indices:
            continue
        regime_correlations = compute_pearson_per_layer(per_layer_preds, gold_scores, indices)
        best_layer = max(range(NUM_LAYERS), key=lambda i: regime_correlations[i])
        regime_results[regime_name] = {
            "num_examples": len(indices),
            "correlations_per_layer": regime_correlations,
            "best_layer": best_layer + 1,
            "best_layer_correlation": regime_correlations[best_layer],
        }
        print(
            f"\n{regime_name}: n={len(indices)}, "
            f"best layer={best_layer + 1} (r={regime_correlations[best_layer]:.4f})"
        )

    results = {
        "checkpoint": "pretrained_only" if args.pretrained_only else args.checkpoint,
        "num_examples": len(gold_scores),
        "correlations_per_layer": overall_correlations,
        "regimes": regime_results,
    }
    return results


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_layerwise_correlations(results, output_dir, filename):
    layers = list(range(1, NUM_LAYERS + 1))
    correlations = results["correlations_per_layer"]

    plt.figure(figsize=(8, 5))
    plt.plot(layers, correlations, marker="o")
    plt.xlabel("BERT layer")
    plt.ylabel("Pearson correlation with gold STS score")
    plt.title("Layer-wise STS performance ([CLS] cosine similarity)")
    plt.xticks(layers)
    plt.grid(True)

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {filepath}")


def plot_before_after(pretrained_results, finetuned_results, output_dir, filename):
    layers = list(range(1, NUM_LAYERS + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(
        layers, pretrained_results["correlations_per_layer"],
        marker="o", label="Pretrained (before finetuning)",
    )
    plt.plot(
        layers, finetuned_results["correlations_per_layer"],
        marker="s", label="Finetuned (after finetuning)",
    )
    plt.xlabel("BERT layer")
    plt.ylabel("Pearson correlation with gold STS score")
    plt.title("Layer-wise STS performance: before vs. after finetuning")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison plot to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/finetune-10-1e-05-sts.pt",
        help="Path to a finetuned MultitaskBERT checkpoint (ignored if --pretrained_only is set).",
    )
    parser.add_argument(
        "--pretrained_only",
        action="store_true",
        help="Skip loading a checkpoint and use raw pretrained bert-base-uncased instead.",
    )
    parser.add_argument(
        "--sts_dev", type=str, default="data/sts-similarity-dev.csv",
        help="Path to the STS dev csv (columns: id, sentence1, sentence2, similarity).",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    results = run_analysis(args, device)

    if args.pretrained_only:
        save_results(results, args.output_dir, "layer_analysis_pretrained.json")
        plot_layerwise_correlations(results, args.output_dir, "layer_analysis_plot_pretrained.png")
    else:
        save_results(results, args.output_dir, "layer_analysis.json")
        plot_layerwise_correlations(results, args.output_dir, "layer_analysis_plot.png")

    # If both a pretrained-only run and a finetuned run have already been saved,
    # produce the before/after comparison plot as well.
    pretrained_path = os.path.join(args.output_dir, "layer_analysis_pretrained.json")
    finetuned_path = os.path.join(args.output_dir, "layer_analysis.json")
    if os.path.exists(pretrained_path) and os.path.exists(finetuned_path):
        with open(pretrained_path, "r", encoding="utf-8") as fp:
            pretrained_results = json.load(fp)
        with open(finetuned_path, "r", encoding="utf-8") as fp:
            finetuned_results = json.load(fp)
        plot_before_after(
            pretrained_results, finetuned_results, args.output_dir,
            "layer_analysis_before_after.png",
        )


if __name__ == "__main__":
    main()
