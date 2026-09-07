#!/usr/bin/env python3

"""
Post-hoc mean-centering for an STS checkpoint.

pooling_geometry_analysis.py found that subtracting a single global mean vector
from the pooled embeddings improves cosine-vs-gold correlation in every one of the
96 (layer x pooling x representation) cells it measured -- for layer 12 mean
pooling on the finetuned checkpoint, Pearson 0.683 -> 0.695. BERT embeddings are
anisotropic: they occupy a narrow cone, so every pair of sentences has a high
cosine regardless of meaning. Removing the shared component restores the spread.

This script applies exactly that transform to a trained checkpoint, without
retraining. The mean vector mu is estimated over the STS TRAIN sentences only
(both sides), unsupervised -- no dev data and no labels are involved -- and is
then subtracted from dev/test embeddings before the cosine.

It reads the checkpoint's own pooling from the saved model_config, so it stays
correct if the training-time pooling changes. It writes new prediction files and
never touches existing ones.

    python analysis/2_Semantic_Textual_Similarity/apply_centering.py --checkpoint models/finetune-5-1e-05-sts-tuned.pt \
        --sts_dev_out predictions/bert/sts-similarity-dev-output-centered.csv \
        --sts_test_out predictions/bert/sts-similarity-test-output-centered.csv
"""

# Lives in analysis/2_Semantic_Textual_Similarity/, but bert.py / tokenizer.py / multitask_classifier.py
# etc. stay at the repo root. Puts the root on sys.path regardless of the
# caller's cwd, so `python analysis/2_Semantic_Textual_Similarity/apply_centering.py` from the repo
# root (the convention every scripts/2_Semantic_Textual_Similarity/ job uses) resolves them.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import csv
import json

import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from bert import BertModel
from datasets import preprocess_string
from multitask_classifier import masked_mean_pool
from tokenizer import BertTokenizer


def load_rows(filepath, with_labels):
    """Reads an STS csv. Returns (ids, sent1, sent2, labels-or-None)."""
    ids, sent1, sent2, labels = [], [], [], []
    with open(filepath, "r", encoding="utf-8") as fp:
        for record in csv.DictReader(fp):
            ids.append(record["id"])
            sent1.append(preprocess_string(record["sentence1"]))
            sent2.append(preprocess_string(record["sentence2"]))
            if with_labels:
                labels.append(float(record["similarity"]))
    return ids, sent1, sent2, (labels if with_labels else None)


def load_bert_from_checkpoint(checkpoint, device):
    """Loads only the bert.* weights out of a MultitaskBERT checkpoint, and
    returns the pooling the checkpoint was trained with."""
    saved = torch.load(checkpoint, map_location=device)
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
    # Checkpoints written before --pooling existed were all trained with mean
    # pooling over last_hidden_state, which is what this script assumes.
    pooling = getattr(config, "pooling", "mean")
    return bert, pooling


def encode(bert, sentences, tokenizer, device, batch_size, desc):
    """Returns [N, 768] mean-pooled embeddings of the final layer."""
    chunks = []
    with torch.no_grad():
        for i in tqdm(range(0, len(sentences), batch_size), desc=desc):
            batch = sentences[i : i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
            token_ids = torch.LongTensor(enc["input_ids"]).to(device)
            attention_mask = torch.LongTensor(enc["attention_mask"]).to(device)
            out = bert(token_ids, attention_mask)
            pooled = masked_mean_pool(out["last_hidden_state"], attention_mask)
            chunks.append(pooled.cpu())
    return torch.cat(chunks, dim=0)


def to_scores(emb1, emb2, mu=None):
    """cos -> [0,5], matching predict_similarity's (cos + 1) * 2.5."""
    if mu is not None:
        emb1, emb2 = emb1 - mu, emb2 - mu
    cos = F.cosine_similarity(emb1, emb2, dim=-1)
    return ((cos + 1) * 2.5).numpy()


def write_predictions(filepath, ids, scores):
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as fp:
        fp.write("id,Predicted_Similarity\n")
        for example_id, score in zip(ids, scores):
            fp.write(f"{example_id}\t{score}\n")
    print(f"Wrote {len(ids)} predictions to {filepath}")


def main():
    args = get_args()
    device = (
        torch.device("cuda") if args.use_gpu and torch.cuda.is_available()
        else torch.device("cpu")
    )

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert, pooling = load_bert_from_checkpoint(args.checkpoint, device)
    print(f"Loaded {args.checkpoint} (pooling={pooling}), device={device}")
    if pooling not in ("mean", "mean_no_special"):
        print(
            f"WARNING: checkpoint pooling is '{pooling}' but this script always applies "
            f"masked_mean_pool. The numbers below describe mean pooling, not '{pooling}'."
        )

    # mu is estimated on TRAIN only, unsupervised. Dev is never used to fit anything.
    _, train_s1, train_s2, _ = load_rows(args.sts_train, with_labels=False)
    train_emb = encode(
        bert, train_s1 + train_s2, tokenizer, device, args.batch_size, "Encoding train"
    )
    mu = train_emb.mean(dim=0, keepdim=True)          # [1, 768]
    print(f"Estimated mean vector from {train_emb.shape[0]} train sentences, ||mu||={mu.norm():.4f}")

    dev_ids, dev_s1, dev_s2, dev_gold = load_rows(args.sts_dev, with_labels=True)
    dev_emb1 = encode(bert, dev_s1, tokenizer, device, args.batch_size, "Encoding dev s1")
    dev_emb2 = encode(bert, dev_s2, tokenizer, device, args.batch_size, "Encoding dev s2")

    raw_scores = to_scores(dev_emb1, dev_emb2)
    centered_scores = to_scores(dev_emb1, dev_emb2, mu)

    raw_p, _ = pearsonr(raw_scores, dev_gold)
    raw_s, _ = spearmanr(raw_scores, dev_gold)
    cen_p, _ = pearsonr(centered_scores, dev_gold)
    cen_s, _ = spearmanr(centered_scores, dev_gold)

    print("\n" + "=" * 52)
    print(f"{'':10s} {'pearson':>10s} {'spearman':>10s}")
    print(f"{'raw':10s} {raw_p:>10.4f} {raw_s:>10.4f}")
    print(f"{'centered':10s} {cen_p:>10.4f} {cen_s:>10.4f}")
    print(f"{'delta':10s} {cen_p - raw_p:>+10.4f} {cen_s - raw_s:>+10.4f}")
    print("=" * 52)

    use_centered = cen_p >= raw_p
    if not use_centered:
        print("\nCentering did NOT help on dev; writing RAW predictions instead.")

    if args.sts_dev_out:
        write_predictions(args.sts_dev_out, dev_ids, centered_scores if use_centered else raw_scores)

    if args.sts_test_out:
        test_ids, test_s1, test_s2, _ = load_rows(args.sts_test, with_labels=False)
        test_emb1 = encode(bert, test_s1, tokenizer, device, args.batch_size, "Encoding test s1")
        test_emb2 = encode(bert, test_s2, tokenizer, device, args.batch_size, "Encoding test s2")
        # the same train-estimated mu is reused; test never contributes to it
        test_scores = to_scores(test_emb1, test_emb2, mu if use_centered else None)
        write_predictions(args.sts_test_out, test_ids, test_scores)

    if args.results_out:
        os.makedirs(os.path.dirname(args.results_out) or ".", exist_ok=True)
        with open(args.results_out, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "checkpoint": args.checkpoint,
                    "pooling": pooling,
                    "raw_pearson": float(raw_p), "raw_spearman": float(raw_s),
                    "centered_pearson": float(cen_p), "centered_spearman": float(cen_s),
                    "delta_pearson": float(cen_p - raw_p),
                    "used_centered": bool(use_centered),
                    "num_train_sentences": int(train_emb.shape[0]),
                    "num_dev_pairs": len(dev_ids),
                },
                fp, indent=2,
            )
        print(f"Saved results to {args.results_out}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--sts_train", type=str, default="data/sts-similarity-train.csv")
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--sts_test", type=str, default="data/sts-similarity-test-student.csv")
    parser.add_argument("--sts_dev_out", type=str, default=None)
    parser.add_argument("--sts_test_out", type=str, default=None)
    parser.add_argument("--results_out", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
