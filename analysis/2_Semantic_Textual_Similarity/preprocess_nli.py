#!/usr/bin/env python3

"""
Turns the raw SNLI + MultiNLI jsonl files into two compact CSVs.

The raw files carry parse trees and are ~500MB each; we only need the two
sentences and the label, which gets it down to something that moves to the
cluster easily.

Output:
  data/nli-train.csv   SNLI train + MultiNLI train, combined, full size
  data/nli-dev.csv     SNLI dev + MultiNLI dev_matched, combined

WARNING about that second file. nli-dev.csv is for monitoring the NLI stage
ONLY (accuracy per epoch, picking the best NLI checkpoint). It is NOT the STS
dev set and must never be used as one. STS dev stays data/sts-similarity-dev.csv
for every checkpoint in this project, so the comparison against tunedC etc.
stays valid.

Rows with gold_label "-" (no annotator consensus) are dropped, which is what
everyone does with these datasets.
"""

import argparse
import csv
import json
import os

# entailment=0, neutral=1, contradiction=2.
# nli_pretrain.py imports this -- if it ever changes, both move together.
LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}


def read_jsonl(path):
    """Yields (sentence1, sentence2, int_label), skipping unusable rows."""
    kept = dropped_nolabel = dropped_empty = 0
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            record = json.loads(line)
            label = record.get("gold_label")
            if label not in LABEL_MAP:
                dropped_nolabel += 1
                continue
            # collapse any embedded newlines/tabs so the csv stays one row per pair
            s1 = " ".join((record.get("sentence1") or "").split())
            s2 = " ".join((record.get("sentence2") or "").split())
            if not s1 or not s2:
                dropped_empty += 1
                continue
            kept += 1
            yield s1, s2, LABEL_MAP[label]
    print(f"  {path}: kept {kept:,}, dropped {dropped_nolabel:,} no-consensus, "
          f"{dropped_empty:,} empty")


def write_csv(rows, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["sentence1", "sentence2", "label"])
        for s1, s2, label in rows:
            writer.writerow([s1, s2, label])
            n += 1
    print(f"wrote {n:,} rows -> {out_path}")
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snli_dir", type=str, default="dataset_new/snli_1.0")
    p.add_argument("--mnli_dir", type=str, default="dataset_new/multinli_1.0")
    p.add_argument("--out_train", type=str, default="data/nli-train.csv")
    p.add_argument("--out_dev", type=str, default="data/nli-dev.csv")
    args = p.parse_args()

    snli_train = os.path.join(args.snli_dir, "snli_1.0_train.jsonl")
    mnli_train = os.path.join(args.mnli_dir, "multinli_1.0_train.jsonl")
    snli_dev = os.path.join(args.snli_dir, "snli_1.0_dev.jsonl")
    mnli_dev = os.path.join(args.mnli_dir, "multinli_1.0_dev_matched.jsonl")

    for f in (snli_train, mnli_train, snli_dev, mnli_dev):
        if not os.path.exists(f):
            raise FileNotFoundError(f"missing {f} -- check --snli_dir/--mnli_dir")

    print("NLI train (SNLI train + MultiNLI train):")
    train_rows = list(read_jsonl(snli_train)) + list(read_jsonl(mnli_train))
    n_train = write_csv(train_rows, args.out_train)

    print("\nNLI dev, for NLI monitoring only, NOT STS dev "
          "(SNLI dev + MultiNLI dev_matched):")
    dev_rows = list(read_jsonl(snli_dev)) + list(read_jsonl(mnli_dev))
    n_dev = write_csv(dev_rows, args.out_dev)

    # label balance is worth a glance -- these sets are near-uniform and a big
    # skew here would mean something went wrong in parsing
    from collections import Counter
    print(f"\ntrain label counts: {dict(sorted(Counter(r[2] for r in train_rows).items()))}")
    print(f"dev   label counts: {dict(sorted(Counter(r[2] for r in dev_rows).items()))}")
    print(f"\ntotals: train={n_train:,}  nli-dev={n_dev:,}")


if __name__ == "__main__":
    main()
