#!/usr/bin/env python3
"""QQP diagnostics -- the measurements that turn accuracy into a finding.

  D1  accuracy at tau=0.5 and at the dev-optimal threshold
  D2  accuracy stratified by Jaccard word overlap, SPLIT BY GOLD LABEL.
      The cells that matter are low-overlap positives and high-overlap negatives:
      those are exactly where a lexical-overlap shortcut fails.
  D3  zero-shot accuracy on an external set (e.g. PAWS-Wiki)   [--paws FILE]
  D4  flip rate: fraction of pairs whose predicted label changes when the two
      questions are swapped. The relation is symmetric; a cross-encoder is not.
      Xu et al. (2019) measured ~4.7% for BERT on QQP.

Usage:
  python analysis/3_Quora_Paraphrase_Detection/qqp_diagnostics.py --ckpt models/<file>.pt [--paws data/paws_dev.tsv]

Honor code: reads the dev split only (allowed for tuning/evaluation). Never test.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# This file lives at analysis/<n>_<Task_Name>/, so the repository root is
# three levels up. Getting this wrong silently imports the installed
# `datasets` package instead of the project's datasets.py.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, _REPO_ROOT)
from datasets import SentencePairDataset, load_multitask_data  # noqa: E402
from multitask_classifier import MultitaskBERT, infer_checkpoint_config  # noqa: E402


def jaccard(a, b):
    A, B = set(a.split()), set(b.split())
    return len(A & B) / max(1, len(A | B))


@torch.no_grad()
def score(model, rows, args, device, swap=False):
    """Return sigmoid probabilities for `rows`, optionally with the pair swapped."""
    data = [(r[1], r[0], r[2], r[3]) if swap else (r[0], r[1], r[2], r[3]) for r in rows]
    ds = SentencePairDataset(
        data, args, pair_encoding=(args.para_mode == "cross"), max_length=args.max_length
    )
    dl = DataLoader(ds, shuffle=False, batch_size=args.batch_size, collate_fn=ds.collate_fn)
    out = []
    for batch in dl:
        logits = model.predict_paraphrase(
            batch["token_ids_1"].to(device),
            batch["attention_mask_1"].to(device),
            batch["token_ids_2"].to(device),
            batch["attention_mask_2"].to(device),
            batch["token_type_ids_1"].to(device),
        )
        out.append(torch.sigmoid(logits.view(-1)).float().cpu().numpy())
    return np.concatenate(out)


def best_threshold(p, y):
    grid = np.unique(np.round(np.linspace(0.05, 0.95, 91), 3))
    accs = [( (p >= t).astype(int) == y).mean() for t in grid]
    i = int(np.argmax(accs))
    return float(grid[i]), float(accs[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dev", default="data/quora-paraphrase-dev.csv")
    ap.add_argument("--paws", default=None, help="TSV with columns sentence1/sentence2/label")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--out", default=None, help="JSON output path")
    ap.add_argument("--limit", type=int, default=0, help="debug: only N dev rows")
    cli = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        saved = torch.load(cli.ckpt, map_location=device, weights_only=False)
    except TypeError:
        saved = torch.load(cli.ckpt, map_location=device)
    cfg, targs = infer_checkpoint_config(saved), saved["args"]
    model = MultitaskBERT(cfg)
    model.load_state_dict(saved["model"])
    model.to(device).eval()

    targs.batch_size = cli.batch_size
    targs.max_length = getattr(targs, "max_length", 128)
    targs.para_mode = getattr(targs, "para_mode", "bi")
    print("checkpoint: %s" % cli.ckpt)
    print("  para_mode=%s reinit=%s epochs=%s lr=%s device=%s"
          % (targs.para_mode, getattr(targs, "reinit_layers", "?"),
             targs.epochs, targs.lr, device))

    _, _, dev, _, _ = load_multitask_data(
        "data/sst-sentiment-train.csv", cli.dev, "data/sts-similarity-train.csv", None, split="dev"
    )
    if cli.limit:
        dev = dev[: cli.limit]
    y = np.array([int(r[2]) for r in dev])
    ov = np.array([jaccard(r[0], r[1]) for r in dev])
    print("\ndev rows: %d  positive rate: %.3f" % (len(dev), y.mean()))

    p = score(model, dev, targs, device, swap=False)
    p_sw = score(model, dev, targs, device, swap=True)
    res = {"ckpt": cli.ckpt, "n_dev": len(dev)}

    # ---- D1 ----
    acc05 = ((p >= 0.5).astype(int) == y).mean()
    tau, acc_tau = best_threshold(p, y)
    p_avg = (p + p_sw) / 2.0
    acc_avg05 = ((p_avg >= 0.5).astype(int) == y).mean()
    tau_a, acc_avg_tau = best_threshold(p_avg, y)
    res["D1"] = {"acc_tau0.5": float(acc05), "best_tau": tau, "acc_best_tau": acc_tau,
                 "acc_symavg_tau0.5": float(acc_avg05),
                 "best_tau_symavg": tau_a, "acc_symavg_best_tau": acc_avg_tau}
    print("\n=== D1 accuracy ===")
    print("  tau=0.5                     %.4f" % acc05)
    print("  best tau=%.2f                %.4f   (+%.4f)" % (tau, acc_tau, acc_tau - acc05))
    print("  symmetry-averaged, tau=0.5  %.4f   (+%.4f)" % (acc_avg05, acc_avg05 - acc05))
    print("  symmetry-averaged, tau=%.2f  %.4f   (+%.4f)" % (tau_a, acc_avg_tau, acc_avg_tau - acc05))

    # ---- D4 ----
    flip = ((p >= 0.5).astype(int) != (p_sw >= 0.5).astype(int)).mean()
    res["D4"] = {"flip_rate": float(flip), "mean_abs_prob_delta": float(np.abs(p - p_sw).mean())}
    print("\n=== D4 symmetry ===")
    print("  flip rate                   %.4f   (Xu et al. 2019 report ~0.047 for BERT)" % flip)
    print("  mean |p(a,b) - p(b,a)|      %.4f" % np.abs(p - p_sw).mean())

    # ---- D2 ----
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
    pred = (p >= 0.5).astype(int)
    print("\n=== D2 accuracy by Jaccard overlap x gold label ===")
    print("  %-12s %10s %8s %10s %8s" % ("overlap", "acc(y=1)", "n", "acc(y=0)", "n"))
    d2 = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ov >= lo) & (ov < hi)
        row = {"lo": lo, "hi": hi}
        cells = []
        for lab in (1, 0):
            mm = m & (y == lab)
            a = float((pred[mm] == y[mm]).mean()) if mm.sum() else float("nan")
            row["acc_y%d" % lab] = a
            row["n_y%d" % lab] = int(mm.sum())
            cells += [a, int(mm.sum())]
        d2.append(row)
        print("  [%.1f,%.1f)   %10.4f %8d %10.4f %8d" % (lo, hi, cells[0], cells[1], cells[2], cells[3]))
    res["D2"] = d2
    lowpos = [r for r in d2 if r["lo"] < 0.4]
    n = sum(r["n_y1"] for r in lowpos)
    a = sum(r["acc_y1"] * r["n_y1"] for r in lowpos if r["n_y1"]) / max(1, n)
    print("  --> low-overlap POSITIVES (<0.4): acc %.4f over n=%d   <-- the shortcut's blind spot" % (a, n))
    res["D2_summary"] = {"low_overlap_positive_acc": a, "n": n}

    # ---- D3 ----
    if cli.paws and os.path.exists(cli.paws):
        import csv
        rows = []
        with open(cli.paws) as f:
            for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
                rows.append((r["sentence1"].lower().strip(), r["sentence2"].lower().strip(),
                             int(r["label"]), "paws-%d" % i))
        pp = score(model, rows, targs, device)
        yy = np.array([r[2] for r in rows])
        acc = ((pp >= 0.5).astype(int) == yy).mean()
        res["D3"] = {"paws_n": len(rows), "paws_acc": float(acc)}
        print("\n=== D3 PAWS zero-shot ===")
        print("  n=%d  accuracy %.4f   (PAWS paper: BERT ~0.91 on QQP -> 0.32 on PAWS)"
              % (len(rows), acc))

    out = cli.out or (
        "analysis/3_Quora_Paraphrase_Detection/diag/%s.json" % os.path.basename(cli.ckpt).replace(".pt", "")
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
