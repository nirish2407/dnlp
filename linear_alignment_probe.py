#!/usr/bin/env python3

"""
Linear alignment test: closes the "readout vs. representation" loop.

The plain probe (linear_probe / residualized_probe_analysis.py) is NOT a fair
test of the readout hypothesis, because its features [u, v, |u-v|] let it
compute things cosine similarity structurally cannot (asymmetric pairwise
interactions). A high probe score does not prove cosine similarity itself
could be "fixed" -- it only proves *some* linear function of the pair can
predict gold.

This script asks the narrower, honest question: can a single linear map W,
applied independently to each frozen sentence embedding and then read out
with plain cosine similarity -- cos(Wu, Wv), the exact functional form
actually deployed -- recover what full finetuning achieved at the same
readout site (layer 12, [CLS])?

W is fit on STS TRAIN (with an internal held-out slice of train for early
stopping -- STS DEV is never touched during fitting) to minimize MSE against
gold scores, mirroring the exact loss multitask_classifier.py uses to train
predict_similarity ((cos_sim + 1) * 2.5 vs. gold). It is then evaluated on
STS DEV, using the identical train/dev split as
residualized_probe_analysis.py, so the resulting number sits directly next
to the raw-cosine and plain-probe numbers already in results/residual_probe_*.json.

Run once with --pretrained_only and once with --random_init (the same
control used for the probe -- without it this number isn't interpretable).
If cos(Wu, Wv) on frozen PRETRAINED features approaches the finetuned
model's raw-cosine number, finetuning's gain is fully explained by a linear
readout fix. If frozen RANDOM-INIT features do nearly as well, a supervised
linear layer is doing the work on its own and BERT's contribution is small.
"""

import argparse
import copy
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from pooling_geometry_analysis import encode_all_layers_pooled, load_sentences
from residualized_probe_analysis import load_bert_model
from tokenizer import BertTokenizer

SEED = 11711


class LinearMap(nn.Module):
    """A single linear map W, optionally low-rank (rank < hidden_size)."""

    def __init__(self, hidden_size, rank=None, identity_init=False):
        super().__init__()
        if rank is None:
            self.net = nn.Linear(hidden_size, hidden_size, bias=True)
            if identity_init:
                # W = I -> cos(Wu, Wv) == cos(u, v) at epoch 0, so the fitted result
                # is anchored to (and, with correct early stopping, never worse than)
                # raw cosine on the split used for model selection.
                with torch.no_grad():
                    self.net.weight.copy_(torch.eye(hidden_size))
                    self.net.bias.zero_()
        else:
            if identity_init:
                raise ValueError("identity_init is not defined for rank < hidden_size (can't represent I exactly).")
            self.net = nn.Sequential(
                nn.Linear(hidden_size, rank, bias=False),
                nn.Linear(rank, hidden_size, bias=True),
            )

    def forward(self, x):
        return self.net(x)


def train_linear_map(u_fit, v_fit, y_fit, u_val, v_val, y_val, rank, epochs, lr, weight_decay, patience, identity_init):
    """Fits W to minimize MSE((cos(Wu, Wv) + 1) * 2.5, gold) -- the same loss
    predict_similarity is trained with -- using an internal train/val split
    for early stopping. STS dev is never touched here."""
    torch.manual_seed(SEED)
    hidden_size = u_fit.shape[1]
    model = LinearMap(hidden_size, rank=rank, identity_init=identity_init)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Evaluate epoch 0 (the initialization itself) as a candidate too, so early
    # stopping can never select a fitted W worse than the starting point on the
    # split used for model selection.
    with torch.no_grad():
        wu0, wv0 = model(u_val), model(v_val)
        pred0 = (F.cosine_similarity(wu0, wv0, dim=-1) + 1) * 2.5
        best_val_loss = F.mse_loss(pred0, y_val).item()
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        wu, wv = model(u_fit), model(v_fit)
        cos = F.cosine_similarity(wu, wv, dim=-1)
        pred = (cos + 1) * 2.5
        loss = F.mse_loss(pred, y_fit)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            wu_val, wv_val = model(u_val), model(v_val)
            cos_val = F.cosine_similarity(wu_val, wv_val, dim=-1)
            pred_val = (cos_val + 1) * 2.5
            val_loss = F.mse_loss(pred_val, y_val).item()

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def run_analysis(args, device):
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert = load_bert_model(args, device)

    train_rows = load_sentences(args.sts_train, with_labels=True)
    dev_rows = load_sentences(args.sts_dev, with_labels=True)

    # Internal train/val split for early stopping ONLY -- STS dev stays held out
    # until final evaluation, identical in spirit to residualized_probe_analysis.py.
    rng = np.random.RandomState(SEED)
    indices = rng.permutation(len(train_rows))
    val_size = int(len(train_rows) * args.val_fraction)
    val_idx, fit_idx = indices[:val_size], indices[val_size:]
    fit_rows = [train_rows[i] for i in fit_idx]
    val_rows = [train_rows[i] for i in val_idx]

    print(f"Encoding {len(fit_rows)} train-fit + {len(val_rows)} train-val + {len(dev_rows)} dev pairs...")
    fit_sent1 = encode_all_layers_pooled(bert, [r[0] for r in fit_rows], tokenizer, device, args.batch_size)
    fit_sent2 = encode_all_layers_pooled(bert, [r[1] for r in fit_rows], tokenizer, device, args.batch_size)
    val_sent1 = encode_all_layers_pooled(bert, [r[0] for r in val_rows], tokenizer, device, args.batch_size)
    val_sent2 = encode_all_layers_pooled(bert, [r[1] for r in val_rows], tokenizer, device, args.batch_size)
    dev_sent1 = encode_all_layers_pooled(bert, [r[0] for r in dev_rows], tokenizer, device, args.batch_size)
    dev_sent2 = encode_all_layers_pooled(bert, [r[1] for r in dev_rows], tokenizer, device, args.batch_size)

    layer_idx = args.layer - 1  # results/JSON elsewhere are 1-indexed by layer number
    key = (layer_idx, args.pooling)

    u_fit, v_fit = fit_sent1[key], fit_sent2[key]
    u_val, v_val = val_sent1[key], val_sent2[key]
    u_dev, v_dev = dev_sent1[key], dev_sent2[key]

    y_fit = torch.DoubleTensor([r[2] for r in fit_rows]).float()
    y_val = torch.DoubleTensor([r[2] for r in val_rows]).float()
    y_dev = np.array([r[2] for r in dev_rows])

    # Reference: raw (unaligned) cosine similarity at this exact site, before any training.
    raw_cos_dev = F.cosine_similarity(u_dev, v_dev, dim=-1).numpy()
    raw_pearson, _ = pearsonr(raw_cos_dev, y_dev)
    raw_spearman, _ = spearmanr(raw_cos_dev, y_dev)

    print(f"Training linear map W (rank={args.rank or 'full'}) on frozen layer {args.layer} ({args.pooling}) features...")
    W = train_linear_map(
        u_fit, v_fit, y_fit, u_val, v_val, y_val,
        rank=args.rank, epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, patience=args.patience,
        identity_init=args.identity_init,
    )

    with torch.no_grad():
        aligned_cos_dev = F.cosine_similarity(W(u_dev), W(v_dev), dim=-1).numpy()
        # also score on the exact split W was fit on, to directly expose overfitting:
        # a large train-fit vs. dev gap means the dev number is capacity-limited,
        # not a ceiling on what a linear readout could achieve.
        aligned_cos_fit = F.cosine_similarity(W(u_fit), W(v_fit), dim=-1).numpy()
    aligned_pearson, _ = pearsonr(aligned_cos_dev, y_dev)
    aligned_spearman, _ = spearmanr(aligned_cos_dev, y_dev)
    aligned_fit_spearman, _ = spearmanr(aligned_cos_fit, y_fit.numpy())

    print(f"\nRaw cosine (untrained readout):    pearson={raw_pearson:.4f} spearman={raw_spearman:.4f}")
    print(f"Aligned cos(Wu,Wv) (linear readout): pearson={aligned_pearson:.4f} spearman={aligned_spearman:.4f}")
    print(f"Aligned cos(Wu,Wv) on train-fit split: spearman={aligned_fit_spearman:.4f} "
          f"(train-fit minus dev = {aligned_fit_spearman - aligned_spearman:+.4f}; "
          f"large positive gap = overfitting)")

    return {
        "layer": args.layer,
        "pooling": args.pooling,
        "rank": args.rank,
        "identity_init": args.identity_init,
        "raw_cosine_pearson": float(raw_pearson),
        "raw_cosine_spearman": float(raw_spearman),
        "aligned_cosine_pearson": float(aligned_pearson),
        "aligned_cosine_spearman": float(aligned_spearman),
        "aligned_cosine_train_fit_spearman": float(aligned_fit_spearman),
        "overfitting_gap": float(aligned_fit_spearman - aligned_spearman),
    }


def attach_reference_numbers(results, output_dir, tag):
    """Pulls the matching cell out of results/residual_probe_{tag}.json (plain
    probe, residual probe) and the lexical floor, so this script's number sits
    in the same table rather than a separate one."""
    probe_path = os.path.join(output_dir, f"residual_probe_{tag}.json")
    if not os.path.exists(probe_path):
        return results
    with open(probe_path, "r", encoding="utf-8") as fp:
        probe_data = json.load(fp)
    cell_key = f"layer{results['layer']}_{results['pooling']}"
    cell = probe_data["grid"].get(cell_key)
    if cell is not None:
        results["plain_probe_spearman"] = cell["plain_probe_spearman"]
        results["residual_probe_spearman"] = cell["residual_probe_spearman"]
    results["lexical_floor_spearman"] = probe_data["lexical_overlap_spearman"]
    return results


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_comparison(output_dir, layer, pooling):
    """Bar chart: raw vs. aligned cosine for random_init and pretrained, plus
    the finetuned model's raw cosine (the target being matched) and the
    lexical floor, all at the same (layer, pooling) site."""
    tags = ["random_init", "pretrained"]
    paths = {tag: os.path.join(output_dir, f"linear_alignment_{tag}.json") for tag in tags}
    if not all(os.path.exists(p) for p in paths.values()):
        return

    data = {tag: json.load(open(paths[tag])) for tag in tags}

    labels, values, colors = [], [], []
    for tag in tags:
        labels.append(f"{tag}\nraw cosine")
        values.append(data[tag]["raw_cosine_spearman"])
        colors.append("#888888")
        labels.append(f"{tag}\naligned cos(Wu,Wv)")
        values.append(data[tag]["aligned_cosine_spearman"])
        colors.append("#1f77b4" if tag == "pretrained" else "#d62728")

    finetuned_path = os.path.join(output_dir, "residual_probe_finetuned.json")
    if os.path.exists(finetuned_path):
        finetuned_data = json.load(open(finetuned_path))
        cell = finetuned_data["grid"].get(f"layer{layer}_{pooling}")
        if cell is not None:
            labels.append("finetuned\nraw cosine\n(target)")
            values.append(cell["cos_vs_gold_spearman"])
            colors.append("#2ca02c")

    lex_floor = data["pretrained"].get("lexical_floor_spearman")

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, values, color=colors)
    if lex_floor is not None:
        plt.axhline(lex_floor, color="red", linestyle="--", label=f"Lexical floor (Spearman={lex_floor:.3f})")
        plt.legend()
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.ylabel("Spearman correlation with gold STS score")
    plt.title(f"Can a linear readout fix recover finetuning's gain? (layer {layer}, {pooling})")
    plt.xticks(rotation=0, fontsize=8)
    plt.tight_layout()

    filepath = os.path.join(output_dir, f"linear_alignment_comparison_layer{layer}_{pooling}.png")
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison plot to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, default="models/finetune-10-1e-05-sts.pt",
        help="Path to a finetuned MultitaskBERT checkpoint (ignored if --pretrained_only or --random_init is set).",
    )
    parser.add_argument("--pretrained_only", action="store_true")
    parser.add_argument("--random_init", action="store_true")
    parser.add_argument("--sts_train", type=str, default="data/sts-similarity-train.csv")
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--layer", type=int, default=12, help="1-indexed BERT layer to align.")
    parser.add_argument("--pooling", type=str, default="cls", choices=["cls", "mean", "mean_no_special", "max"])
    parser.add_argument(
        "--rank", type=int, default=None,
        help="Low-rank W (A: hidden->rank, B: rank->hidden). Default: full rank. "
             "Run a sweep (e.g. 64/128/256/None) to check whether full-rank overfits.",
    )
    parser.add_argument(
        "--identity_init", action=argparse.BooleanOptionalAction, default=True,
        help="Initialize W=I, bias=0 (only valid for full rank). This anchors the fitted "
             "result so it can never score worse than raw cosine on the model-selection "
             "split -- a drop below raw cosine on dev then clearly signals overfitting, "
             "not an optimization bug. Use --no-identity_init to test default random init instead.",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    return parser.parse_args()


def main():
    args = get_args()
    if args.identity_init and args.rank is not None:
        args.identity_init = False  # identity isn't defined for low-rank; silently disable rather than crash sweeps
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    results = run_analysis(args, device)

    tag = "random_init" if args.random_init else ("pretrained" if args.pretrained_only else "finetuned")
    results = attach_reference_numbers(results, args.output_dir, tag)
    # rank sweeps and init-mode comparisons get their own filenames so they don't
    # clobber the headline (full-rank, identity-init) result
    suffix = f"_rank{args.rank}" if args.rank is not None else ""
    if not args.identity_init:
        suffix += "_randominit_W"
    save_results(results, args.output_dir, f"linear_alignment_{tag}{suffix}.json")
    plot_comparison(args.output_dir, args.layer, args.pooling)


if __name__ == "__main__":
    main()
