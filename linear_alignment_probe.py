#!/usr/bin/env python3

"""
Linear alignment test: closes the "readout vs. representation" loop.

The plain probe (residualized_probe_analysis.py) is NOT a fair test of the
readout hypothesis, because its features [u, v, |u-v|] let it compute things
cosine similarity structurally cannot (asymmetric pairwise interactions). A
high probe score does not prove cosine similarity itself could be "fixed" --
it only proves *some* linear function of the pair can predict gold.

This script asks the narrower, honest question: can a single linear map W,
applied independently to each frozen sentence embedding and then read out
with plain cosine similarity -- cos(Wu, Wv), the exact functional form
actually deployed -- recover what full finetuning achieved at the same
readout site?

W is fit on STS TRAIN (with an internal held-out slice of train for early
stopping -- STS DEV is never touched during fitting) to minimize MSE against
gold scores, mirroring the exact loss multitask_classifier.py uses to train
predict_similarity ((cos_sim + 1) * 2.5 vs. gold). It is then evaluated on
STS DEV, using the identical train/dev split as
residualized_probe_analysis.py, so the resulting number sits directly next
to the raw-cosine and plain-probe numbers already in results/residual_probe_*.json.

--rank and --identity_init are independently controllable. An earlier version
of this script silently forced identity_init=False whenever --rank was set,
so a rank sweep confounded rank with initialization (full-rank used identity
init, every low-rank point used random init). Now: for low rank with
identity_init requested, W is warm-started from a truncated identity (the
first `rank` standard basis directions of the hidden space -- literally what
"truncated SVD of the identity" reduces to, since every singular value of I
is 1 and every direction is an equally valid singular vector). This is a
principled but arbitrary choice of *which* rank directions to keep (the first
`rank` embedding coordinates, not the top-variance ones); a PCA-derived warm
start using the data's own top directions would be a stronger alternative and
is not implemented here.

If early stopping never selects an epoch past initialization, W never moved
and aligned_cosine is identical to raw_cosine. This is now recorded explicitly
in the JSON via "W_never_left_init" (general: true whenever early stopping's
best epoch was 0) and "W_is_identity" (specifically true when W_never_left_init
AND identity_init was used) -- "alignment didn't help" and "training never
happened" are different claims and must not be conflated.

Run over --checkpoints (default: all five canonical conditions). Each
checkpoint's default pooling is its own CHECKPOINT_REGISTRY["native_pooling"]
(part1 was trained with a pooler-output/[CLS]-based readout; meanpool and
tunedC were trained with mean pooling over all tokens) -- pass --pooling to
override this for every checkpoint uniformly.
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

from pooling_geometry_analysis import (
    CANONICAL_TAGS,
    CHECKPOINT_REGISTRY,
    CHECKPOINT_TAGS,
    encode_all_layers_pooled,
    load_bert_for_tag,
    load_canonical_lexical_floor,
    load_sentences,
)
from tokenizer import BertTokenizer

SEED = 11711


class LinearMap(nn.Module):
    """A single linear map W, optionally low-rank (rank < hidden_size)."""

    def __init__(self, hidden_size, rank=None, identity_init=False):
        super().__init__()
        self.rank = rank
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
            self.net = nn.Sequential(
                nn.Linear(hidden_size, rank, bias=False),
                nn.Linear(rank, hidden_size, bias=True),
            )
            if identity_init:
                # Truncated identity warm start: A selects the first `rank`
                # coordinates, B places them back into their original slots and
                # zeros the rest. Every singular value of I is 1 and every
                # standard basis direction is an equally valid singular vector,
                # so this is what "truncated SVD of the identity" reduces to --
                # it privileges the first `rank` embedding dimensions rather
                # than the data's top-variance directions, which is an
                # arbitrary but principled (not random) choice.
                down, up = self.net[0], self.net[1]
                with torch.no_grad():
                    down.weight.zero_()
                    down.weight[:, :rank].copy_(torch.eye(rank))
                    up.weight.zero_()
                    up.weight[:rank, :].copy_(torch.eye(rank))
                    up.bias.zero_()

    def forward(self, x):
        return self.net(x)


def train_linear_map(u_fit, v_fit, y_fit, u_val, v_val, y_val, rank, epochs, lr, weight_decay, patience, identity_init):
    """
    Fits W to minimize MSE((cos(Wu, Wv) + 1) * 2.5, gold) -- the same loss
    predict_similarity is trained with -- using an internal train/val split
    for early stopping. STS dev is never touched here.

    Returns (model, best_epoch) where best_epoch is 0 if early stopping never
    selected an epoch past the initialization (W never left its starting point).
    """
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
    best_epoch = 0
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
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


def resolve_pooling(tag, args_pooling):
    """
    If --pooling was not passed, uses this checkpoint's own native pooling
    (the pooling method its own training actually used, from
    CHECKPOINT_REGISTRY) rather than defaulting silently to one fixed choice
    for every checkpoint. part1 was trained with a pooler_output/[CLS]-based
    readout; meanpool and tunedC were trained with mean pooling over all
    tokens -- using each checkpoint's own native site is the fair way to ask
    "can alignment recover this checkpoint's OWN readout," rather than
    grading every checkpoint against a readout it was never trained for.
    """
    if args_pooling is not None:
        return args_pooling, "explicit"
    return CHECKPOINT_REGISTRY[tag]["native_pooling"], "native_pooling"


def run_analysis_for_tag(tag, args, device):
    pooling, pooling_source = resolve_pooling(tag, args.pooling)
    layer_idx = args.layer - 1  # results/JSON elsewhere are 1-indexed by layer number

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    bert, meta = load_bert_for_tag(tag, device, args.local_files_only)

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

    print(f"[{tag}] pooling={pooling} ({pooling_source}); encoding {len(fit_rows)} train-fit + "
          f"{len(val_rows)} train-val + {len(dev_rows)} dev pairs...")
    fit_sent1 = encode_all_layers_pooled(bert, [r[0] for r in fit_rows], tokenizer, device, args.batch_size)
    fit_sent2 = encode_all_layers_pooled(bert, [r[1] for r in fit_rows], tokenizer, device, args.batch_size)
    val_sent1 = encode_all_layers_pooled(bert, [r[0] for r in val_rows], tokenizer, device, args.batch_size)
    val_sent2 = encode_all_layers_pooled(bert, [r[1] for r in val_rows], tokenizer, device, args.batch_size)
    dev_sent1 = encode_all_layers_pooled(bert, [r[0] for r in dev_rows], tokenizer, device, args.batch_size)
    dev_sent2 = encode_all_layers_pooled(bert, [r[1] for r in dev_rows], tokenizer, device, args.batch_size)

    key = (layer_idx, pooling)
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

    print(f"[{tag}] Training linear map W (rank={args.rank or 'full'}, identity_init={args.identity_init}) "
          f"on frozen layer {args.layer} ({pooling}) features...")
    W, best_epoch = train_linear_map(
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
    aligned_fit_pearson, _ = pearsonr(aligned_cos_fit, y_fit.numpy())
    aligned_fit_spearman, _ = spearmanr(aligned_cos_fit, y_fit.numpy())

    # W_never_left_init: early stopping's best epoch was 0, i.e. no epoch ever
    # beat the initialization on the validation split -- W is still whatever it
    # started as. W_is_identity: the stronger, specific claim that W is
    # literally still the identity map (only possible when identity_init=True).
    # These are separate flags because "training never improved on a random
    # init" and "W is provably still I" are different findings.
    w_never_left_init = best_epoch == 0
    w_is_identity = bool(w_never_left_init and identity_init_is_exact(args.identity_init, args.rank))

    if w_never_left_init:
        if w_is_identity:
            # Full-rank identity init: W=I exactly reproduces raw cosine, so
            # "never left init" DOES mean aligned_cosine == raw_cosine here.
            print(
                f"[{tag}] WARNING: W_is_identity=True -- early stopping selected epoch 0, "
                f"and W was initialized to the exact identity, so aligned_cosine == "
                f"raw_cosine to numerical precision. Do not read this as 'alignment did "
                f"not help'; the optimizer simply never improved on the identity under "
                f"this lr/epochs/patience."
            )
        else:
            # Low-rank truncated-identity or random init: the starting W is NOT the
            # identity, so its cosine differs from raw_cosine even though training
            # never improved on it -- these two numbers should NOT be expected to match.
            print(
                f"[{tag}] WARNING: W_never_left_init=True -- early stopping selected "
                f"epoch 0. W is still at its (non-identity) initialization; "
                f"aligned_cosine reflects that starting point, not a fitted map, and is "
                f"NOT expected to equal raw_cosine. Do not read this as 'a fitted W "
                f"failed to help'; the optimizer simply never improved on the starting "
                f"point under this lr/epochs/patience."
            )

    print(f"[{tag}] Raw cosine (untrained readout):    pearson={raw_pearson:.4f} spearman={raw_spearman:.4f}")
    print(f"[{tag}] Aligned cos(Wu,Wv) (linear readout): pearson={aligned_pearson:.4f} spearman={aligned_spearman:.4f}")
    print(f"[{tag}] Aligned cos(Wu,Wv) on train-fit split: spearman={aligned_fit_spearman:.4f} "
          f"(train-fit minus dev = {aligned_fit_spearman - aligned_spearman:+.4f}; "
          f"large positive gap = overfitting)")

    lex_pearson, lex_spearman = load_canonical_lexical_floor(args.output_dir)

    results = {
        "metadata": {
            "tag": tag,
            "checkpoint_path": meta["checkpoint_path"],
            "readout": meta["readout"],
            "layer": args.layer,
            "pooling": pooling,
            "pooling_source": pooling_source,
            "num_examples": len(dev_rows),
            "rank": args.rank,
            "identity_init": args.identity_init,
            "best_epoch": best_epoch,
            "W_never_left_init": w_never_left_init,
            "W_is_identity": w_is_identity,
            "headline_pearson": float(aligned_pearson),
            "headline_spearman": float(aligned_spearman),
            "lexical_floor_pearson": lex_pearson,
            "lexical_floor_spearman": lex_spearman,
        },
        "layer": args.layer,
        "pooling": pooling,
        "rank": args.rank,
        "identity_init": args.identity_init,
        "raw_cosine_pearson": float(raw_pearson),
        "raw_cosine_spearman": float(raw_spearman),
        "aligned_cosine_pearson": float(aligned_pearson),
        "aligned_cosine_spearman": float(aligned_spearman),
        "aligned_cosine_train_fit_pearson": float(aligned_fit_pearson),
        "aligned_cosine_train_fit_spearman": float(aligned_fit_spearman),
        "overfitting_gap_pearson": float(aligned_fit_pearson - aligned_pearson),
        "overfitting_gap_spearman": float(aligned_fit_spearman - aligned_spearman),
        "W_never_left_init": w_never_left_init,
        "W_is_identity": w_is_identity,
    }
    return results


def identity_init_is_exact(identity_init, rank):
    """True only when identity_init produces an EXACT identity map at init --
    i.e. full rank. The low-rank truncated-identity warm start is a real,
    non-identity linear map (it zeros out hidden_size - rank dimensions), so
    W_is_identity should never fire for a low-rank run even if training never
    moves W."""
    return bool(identity_init and rank is None)


def attach_reference_numbers(results, output_dir, tag):
    """Pulls the matching cell out of results/residual_probe_{tag}.json (plain
    probe, residual probe) so this script's number sits in the same table
    rather than a separate one. The lexical floor is read directly from the
    canonical results/lexical_baseline.json in run_analysis_for_tag, not from
    here, so it is never stale relative to a specific checkpoint's residual
    probe run."""
    probe_path = os.path.join(output_dir, f"residual_probe_{tag}.json")
    if not os.path.exists(probe_path):
        return results
    with open(probe_path, "r", encoding="utf-8") as fp:
        probe_data = json.load(fp)
    cell_key = f"layer{results['layer']}_{results['pooling']}"
    cell = probe_data.get("grid", {}).get(cell_key)
    if cell is not None:
        results["plain_probe_dev_spearman"] = cell.get("plain_probe_dev_spearman", cell.get("plain_probe_spearman"))
        results["residual_probe_dev_spearman"] = cell.get("residual_probe_dev_spearman", cell.get("residual_probe_spearman"))
    return results


def save_results(results, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved results to {filepath}")


def plot_comparison(output_dir, plot_dir, layer):
    """Bar chart: raw vs. aligned cosine (Spearman) for every checkpoint tag
    that has a saved linear_alignment_{tag}.json at the requested layer, plus
    the canonical lexical floor."""
    available = {}
    for tag in CHECKPOINT_TAGS:
        path = os.path.join(output_dir, f"linear_alignment_{tag}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if data.get("layer") == layer:
                available[tag] = data
    if len(available) < 2:
        return

    labels, values, colors = [], [], []
    palette = ["#888888", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    for i, (tag, data) in enumerate(available.items()):
        labels.append(f"{tag}\nraw")
        values.append(data["raw_cosine_spearman"])
        colors.append("#cccccc")
        labels.append(f"{tag}\naligned")
        values.append(data["aligned_cosine_spearman"])
        colors.append(palette[i % len(palette)])

    lex_floor = next(
        (d["metadata"].get("lexical_floor_spearman") for d in available.values()
         if d.get("metadata", {}).get("lexical_floor_spearman") is not None),
        None,
    )

    plt.figure(figsize=(2 * len(available) + 3, 5))
    bars = plt.bar(labels, values, color=colors)
    if lex_floor is not None:
        plt.axhline(lex_floor, color="red", linestyle="--", label=f"Canonical lexical floor (Spearman={lex_floor:.3f})")
        plt.legend()
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.ylabel("Spearman correlation with gold STS score")
    plt.title(f"Can a linear readout fix recover finetuning's gain? (layer {layer})")
    plt.xticks(rotation=0, fontsize=8)
    plt.tight_layout()

    os.makedirs(plot_dir, exist_ok=True)
    filepath = os.path.join(plot_dir, f"linear_alignment_comparison_layer{layer}.png")
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison plot to {filepath}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=str, nargs="+", choices=CHECKPOINT_TAGS, default=list(CANONICAL_TAGS),
        help="Which of the five canonical model conditions to align.",
    )
    parser.add_argument("--sts_train", type=str, default="data/sts-similarity-train.csv")
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--plot_dir", type=str, default="results/plots/")
    parser.add_argument("--layer", type=int, default=12, help="1-indexed BERT layer to align.")
    parser.add_argument(
        "--pooling", type=str, default=None, choices=["cls", "mean", "mean_no_special", "max"],
        help="Pooling to align. Default: each checkpoint's own native pooling "
             "(CHECKPOINT_REGISTRY[tag]['native_pooling']) -- part1 used a "
             "pooler_output/[CLS]-based readout, meanpool/tunedC used mean pooling. "
             "Pass this to force the SAME pooling for every requested checkpoint instead.",
    )
    parser.add_argument(
        "--rank", type=int, default=None,
        help="Low-rank W (A: hidden->rank, B: rank->hidden). Default: full rank. "
             "--rank and --identity_init are independently controllable; run a sweep "
             "(e.g. 64/128/256/None) at a FIXED --identity_init value to isolate the "
             "effect of rank alone.",
    )
    parser.add_argument(
        "--identity_init", action=argparse.BooleanOptionalAction, default=True,
        help="Initialize W at (a full-rank identity, or a low-rank truncated-identity "
             "warm start -- see module docstring). This anchors the fitted result so it "
             "can never score worse than raw cosine on the model-selection split -- a "
             "drop below raw cosine on dev then clearly signals overfitting, not an "
             "optimization bug. Use --no-identity_init for the standard random-init control.",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    return parser.parse_args()


def main():
    args = get_args()
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    suffix = f"_rank{args.rank}" if args.rank is not None else ""
    suffix += "_identity" if args.identity_init else "_randominit"

    for tag in args.checkpoints:
        results = run_analysis_for_tag(tag, args, device)
        results = attach_reference_numbers(results, args.output_dir, tag)
        save_results(results, args.output_dir, f"linear_alignment_{tag}{suffix}.json")
        if suffix == "_identity":
            # also save the headline (full-rank, identity-init) run under the bare
            # tag name, so plot_comparison and other scripts can find "the" result
            # for this checkpoint without needing to know the suffix convention
            save_results(results, args.output_dir, f"linear_alignment_{tag}.json")

    plot_comparison(args.output_dir, args.plot_dir, args.layer)


if __name__ == "__main__":
    main()
