#!/usr/bin/env python3

"""
Lexical-overlap control for the layer-wise STS analysis.

Question: how much of each layer's CLS-cosine correlation with gold STS
scores is explained by trivial surface word overlap, rather than anything
BERT-specific? We compute a zero-BERT lexical overlap baseline (Jaccard
similarity over lowercased whitespace-tokenized words) and correlate it with
the gold scores. We then also compute, for every layer, the correlation
between that layer's CLS-cosine similarity and gold, AND between that layer's
CLS-cosine similarity and the lexical overlap baseline itself -- this shows
whether a layer's gold-correlation is mostly riding on a lexical-overlap
signal, or capturing something the lexical baseline misses.

No training is involved. Uses the same STS dev set, preprocessing, and
checkpoint-loading logic as layer_analysis.py / pooling_geometry_analysis.py.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from bert import BertModel
from datasets import preprocess_string
from tokenizer import BertTokenizer

NUM_LAYERS = 12


def load_dev_rows(filepath):
    import csv

    rows = []
    with open(filepath, "r", encoding="utf-8") as fp:
        for record in csv.DictReader(fp):
            rows.append(
                (
                    preprocess_string(record["sentence1"]),
                    preprocess_string(record["sentence2"]),
                    float(record["similarity"]),
                )
            )
    return rows


def jaccard_overlap(sent1, sent2):
    words1, words2 = set(sent1.split()), set(sent2.split())
    if not words1 and not words2:
        return 1.0
    return len(words1 & words2) / len(words1 | words2)


def load_bert_model(args, device):
    if args.pretrained_only:
        bert = BertModel.from_pretrained(
            "bert-base-uncased", local_files_only=args.local_files_only
        )
    else:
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


def run_analysis(args, device):
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert = load_bert_model(args, device)

    rows = load_dev_rows(args.sts_dev)
    gold = [r[2] for r in rows]
    lexical_overlap = [jaccard_overlap(r[0], r[1]) for r in rows]

    lex_pearson, _ = pearsonr(lexical_overlap, gold)
    lex_spearman, _ = spearmanr(lexical_overlap, gold)
    print(f"Lexical overlap (Jaccard) vs gold: pearson={lex_pearson:.4f} spearman={lex_spearman:.4f}\n")

    per_layer_cos = [[] for _ in range(NUM_LAYERS)]
    with torch.no_grad():
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i : i + args.batch_size]
            enc1 = tokenizer([b[0] for b in batch], return_tensors="pt", padding=True, truncation=True)
            enc2 = tokenizer([b[1] for b in batch], return_tensors="pt", padding=True, truncation=True)
            out1 = bert(
                torch.LongTensor(enc1["input_ids"]).to(device),
                torch.LongTensor(enc1["attention_mask"]).to(device),
                output_hidden_states=True,
            )
            out2 = bert(
                torch.LongTensor(enc2["input_ids"]).to(device),
                torch.LongTensor(enc2["attention_mask"]).to(device),
                output_hidden_states=True,
            )
            for layer in range(NUM_LAYERS):
                cls1 = out1["hidden_states"][layer][:, 0]
                cls2 = out2["hidden_states"][layer][:, 0]
                cos = F.cosine_similarity(cls1, cls2, dim=-1)
                per_layer_cos[layer].extend(cos.cpu().tolist())

    results = {
        "lexical_overlap_pearson": float(lex_pearson),
        "lexical_overlap_spearman": float(lex_spearman),
        "per_layer": [],
    }
    print(f"{'layer':>5} | {'r(cos,gold)':>11} | {'r(cos,lex)':>10}")
    print("-" * 35)
    for layer in range(NUM_LAYERS):
        r_gold, _ = pearsonr(per_layer_cos[layer], gold)
        r_lex, _ = pearsonr(per_layer_cos[layer], lexical_overlap)
        print(f"{layer + 1:>5} | {r_gold:>11.4f} | {r_lex:>10.4f}")
        results["per_layer"].append(
            {"layer": layer + 1, "cos_vs_gold_pearson": float(r_gold), "cos_vs_lexical_pearson": float(r_lex)}
        )

    return results


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_results(results, output_dir, filename, title_suffix):
    layers = [r["layer"] for r in results["per_layer"]]
    cos_vs_gold = [r["cos_vs_gold_pearson"] for r in results["per_layer"]]
    lex_baseline = results["lexical_overlap_pearson"]

    plt.figure(figsize=(8, 5))
    plt.plot(layers, cos_vs_gold, marker="o", label="Layer CLS-cosine vs. gold")
    plt.axhline(lex_baseline, color="red", linestyle="--", label=f"Lexical overlap baseline (r={lex_baseline:.3f})")
    plt.xlabel("BERT layer")
    plt.ylabel("Pearson correlation with gold STS score")
    plt.title(f"Layer-wise CLS-cosine vs. lexical overlap floor ({title_suffix})")
    plt.xticks(layers)
    plt.grid(True)
    plt.legend()

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {filepath}")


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

    tag = "pretrained" if args.pretrained_only else "finetuned"
    save_results(results, args.output_dir, f"lexical_baseline_{tag}.json")
    plot_results(
        results, args.output_dir, f"lexical_baseline_{tag}_plot.png",
        title_suffix="pretrained BERT" if args.pretrained_only else "finetuned BERT",
    )


if __name__ == "__main__":
    main()
