#!/usr/bin/env python3

"""
Seed-stability check for the final STS model.

Loads each seed replicate's FULL checkpoint (not just the bert.* weights, the
way apply_centering.py and the analysis scripts do it) and calls the model's
own predict_similarity on STS dev, so this reproduces exactly what evaluation
during training computed: same pooling, same readout_layer if the checkpoint
has one, same cosine-to-[0,5] scaling. That matters here specifically because
the point of this script is to compare checkpoints that may differ in
pooling/readout config, not just in seed.

Deliberately does NOT parse training logs. This project has none: `logs/` has
been empty every time it's been checked (see README.md section 2.2), which is
why the training commands documented there had to be reconstructed from each
checkpoint's own saved args instead. Re-running inference directly from the
checkpoints is the only source that is actually guaranteed to exist.

    python compare_seeds.py \
        --checkpoints models/finetune-6-1e-05-sts-tunedC.pt \
                       models/finetune-6-1e-05-sts-tunedC_seed2026.pt \
                       models/finetune-6-1e-05-sts-tunedC_seed42.pt

With 3 seeds, the reported std is a rough sense of spread, not a rigorous
estimate, and should be reported as such rather than with false precision.
"""

import argparse
import csv

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from datasets import preprocess_string
from multitask_classifier import MultitaskBERT
from tokenizer import BertTokenizer


def load_dev_rows(filepath):
    rows = []
    with open(filepath, "r", encoding="utf-8") as fp:
        for record in csv.DictReader(fp):
            rows.append((
                preprocess_string(record["sentence1"]),
                preprocess_string(record["sentence2"]),
                float(record["similarity"]),
            ))
    return rows


def load_model(checkpoint_path, device):
    """Loads the FULL MultitaskBERT (not just bert.* weights), so
    predict_similarity reproduces this checkpoint's own training-time
    pooling/readout_layer exactly, whatever it was.

    Returns (model, config, seed). seed is read from the checkpoint's saved
    `args` namespace, NOT `model_config` -- train_multitask() never puts
    args.seed into model_config (it's only used once, for seed_everything()
    before training starts), so getattr(model_config, "seed", None) would
    silently return None for every checkpoint regardless of its real seed.
    """
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = saved["model_config"]
    model = MultitaskBERT(config)
    model.load_state_dict(saved["model"])
    model = model.to(device)
    model.eval()
    seed = getattr(saved.get("args"), "seed", None)
    return model, config, seed


def evaluate(model, rows, tokenizer, device, batch_size):
    preds = []
    with torch.no_grad():
        for i in tqdm(range(0, len(rows), batch_size), desc="dev"):
            batch = rows[i : i + batch_size]
            sent1 = [r[0] for r in batch]
            sent2 = [r[1] for r in batch]
            enc1 = tokenizer(sent1, return_tensors="pt", padding=True, truncation=True)
            enc2 = tokenizer(sent2, return_tensors="pt", padding=True, truncation=True)
            ids1 = torch.LongTensor(enc1["input_ids"]).to(device)
            mask1 = torch.LongTensor(enc1["attention_mask"]).to(device)
            ids2 = torch.LongTensor(enc2["input_ids"]).to(device)
            mask2 = torch.LongTensor(enc2["attention_mask"]).to(device)
            logits = model.predict_similarity(ids1, mask1, ids2, mask2)
            preds.extend(logits.cpu().tolist())
    gold = [r[2] for r in rows]
    p, _ = pearsonr(preds, gold)
    s, _ = spearmanr(preds, gold)
    return float(p), float(s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True,
                         help="Checkpoint .pt paths to compare, e.g. the three tunedC seed replicates.")
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", local_files_only=args.local_files_only)
    rows = load_dev_rows(args.sts_dev)

    results = []
    for path in args.checkpoints:
        model, config, seed = load_model(path, device)
        readout_layer = getattr(config, "readout_layer", None)
        pearson, spearman = evaluate(model, rows, tokenizer, device, args.batch_size)
        results.append({
            "checkpoint": path, "seed": seed, "readout_layer": readout_layer,
            "pearson": pearson, "spearman": spearman,
        })
        print(f"{path}\n  seed={seed} readout_layer={readout_layer}  "
              f"pearson={pearson:.4f} spearman={spearman:.4f}")

    pearsons = np.array([r["pearson"] for r in results])
    spearmans = np.array([r["spearman"] for r in results])

    print("\n" + "=" * 60)
    print(f"n={len(results)} checkpoints")
    print(f"Dev Pearson:  {pearsons.mean():.4f} +/- {pearsons.std(ddof=1) if len(results) > 1 else 0.0:.4f}"
          f"  (range {pearsons.min():.4f} - {pearsons.max():.4f})")
    print(f"Dev Spearman: {spearmans.mean():.4f} +/- {spearmans.std(ddof=1) if len(results) > 1 else 0.0:.4f}"
          f"  (range {spearmans.min():.4f} - {spearmans.max():.4f})")
    if len(results) < 5:
        print(f"\nNOTE: std over only {len(results)} checkpoints is a rough sense of spread, "
              f"not a precise estimate -- report it as such.")
    print("=" * 60)


if __name__ == "__main__":
    main()
