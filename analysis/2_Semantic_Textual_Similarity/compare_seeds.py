#!/usr/bin/env python3

"""
Seed-stability check for the final STS model.

Loads each seed replicate's FULL checkpoint (not just the bert.* weights, the
way apply_centering.py and the analysis scripts do it) and calls the model's
own predict_similarity on STS dev. For every checkpoint actually trained under
the current mean-pooling-only predict_similarity (tunedA/B/C and their seed and
readout_layer variants, the fromNLI family), this reproduces exactly what
evaluation during training computed: same pooling, same readout_layer if the
checkpoint has one, same cosine-to-[0,5] scaling.

CAVEAT: predict_similarity has no CLS/pooler_output branch any more -- it is
unconditionally masked_mean_pool (see its comment "Only this head changed").
So a checkpoint trained BEFORE that switch, e.g. "part1"
(models/finetune-10-1e-05-sts.pt, CHECKPOINT_REGISTRY tag "part1",
native_pooling "cls"), would be silently scored under today's mean pooling
instead of the CLS readout it actually trained and was originally reported
with. The check below warns rather than reproducing that mismatch quietly.

Deliberately does NOT parse training logs. This project has none: `logs/` has
been empty every time it's been checked (see README.md section 2.2), which is
why the training commands documented there had to be reconstructed from each
checkpoint's own saved args instead. Re-running inference directly from the
checkpoints is the only source that is actually guaranteed to exist.

    python analysis/2_Semantic_Textual_Similarity/compare_seeds.py \
        --checkpoints models/finetune-6-1e-05-sts-tunedC.pt \
                       models/finetune-6-1e-05-sts-tunedC_seed2026.pt \
                       models/finetune-6-1e-05-sts-tunedC_seed42.pt

With 3 seeds, the reported std is a rough sense of spread, not a rigorous
estimate, and should be reported as such rather than with false precision.
"""

# Lives in analysis/2_Semantic_Textual_Similarity/, but bert.py / tokenizer.py / multitask_classifier.py
# etc. stay at the repo root. Puts the root on sys.path regardless of the
# caller's cwd, so `python analysis/2_Semantic_Textual_Similarity/compare_seeds.py` from the repo root
# (the convention every scripts/2_Semantic_Textual_Similarity/ job uses) resolves them.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import csv

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from datasets import preprocess_string
from multitask_classifier import MultitaskBERT
from pooling_geometry_analysis import CHECKPOINT_REGISTRY
from tokenizer import BertTokenizer

# Reverse lookup so a raw --checkpoints path can be traced back to its registry
# tag's native_pooling, e.g. "models/finetune-10-1e-05-sts.pt" -> "cls". Only
# registered checkpoints are covered; an unregistered path is silently allowed
# through (see the warning this feeds below), not treated as an error.
_PATH_TO_NATIVE_POOLING = {
    entry["path"]: entry["native_pooling"]
    for entry in CHECKPOINT_REGISTRY.values()
    if entry["path"] is not None
}


def warn_if_pre_meanpool(checkpoint_path):
    """predict_similarity is unconditionally mean pooling now, no CLS branch
    exists. A checkpoint whose registry entry says native_pooling != "mean"
    was trained under a version of predict_similarity that no longer exists,
    so evaluating it here does NOT reproduce its original training-time
    readout -- it silently re-scores it under mean pooling instead."""
    native_pooling = _PATH_TO_NATIVE_POOLING.get(checkpoint_path)
    if native_pooling is not None and native_pooling != "mean":
        print(
            f"WARNING: {checkpoint_path} was registered with native_pooling="
            f"{native_pooling!r}, but predict_similarity always does mean "
            f"pooling now. This script will NOT reproduce that checkpoint's "
            f"original training-time readout -- the number below describes "
            f"mean pooling applied to its weights, not '{native_pooling}'.",
        )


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
        warn_if_pre_meanpool(path)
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
