#!/usr/bin/env python3
"""Relational augmentation for QQP (Part 2, Phase 1).

`is_duplicate` is not a binary attribute of a pair -- it is an equivalence relation
over questions. Standard training discards that structure. This module recovers it.

Two properties are exploited:

  symmetry     dup(a, b) == dup(b, a)
  transitivity dup(a, b) and dup(b, c)  =>  dup(a, c)

Transitivity was validated against the held-out dev split at 99.86% precision
(n = 4394); the converse rule (a==b and b!=c => a!=c) measured only 77.4% (n = 31).
The validation and downstream ablations are reported in docs/3_Quora_Paraphrase_Detection/task-qqp.md.

HONOR CODE: every function here takes TRAIN rows only. The duplicate graph must
never be built over dev or test. Test inputs are never touched -- this is what
separates it from the Kaggle "magic features", which count over the whole corpus.
"""

import itertools
from collections import defaultdict

import numpy as np

# A row is (sentence1, sentence2, label, sent_id[, weight]).
LABEL, SID = 2, 3


def _find(parent, x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent, a, b):
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[ra] = rb


def build_components(train_rows):
    """Union-find over is_duplicate=1 edges. Returns (parent, components)."""
    parent = {}
    for s1, s2, y, _ in (r[:4] for r in train_rows):
        _find(parent, s1)
        _find(parent, s2)
        if int(y) == 1:
            _union(parent, s1, s2)
    comps = defaultdict(list)
    for q in parent:
        comps[_find(parent, q)].append(q)
    return parent, comps


def transitive_positives(train_rows, cap=60, weight=1.0):
    """Within-component pairs that are not already labelled.

    cap: skip components larger than this. The largest is 96 questions; very large
    components are where topic drift accumulates, and a 96-clique asserts 4560 pairs
    from far fewer annotations.
    """
    parent, comps = build_components(train_rows)
    existing = {frozenset((r[0], r[1])) for r in train_rows}
    out = []
    for members in comps.values():
        if not (3 <= len(members) <= cap):
            continue
        for a, b in itertools.combinations(sorted(members), 2):
            if frozenset((a, b)) not in existing:
                out.append((a, b, 1, "aug-closure-%d" % len(out), weight))
    return out


def derived_negatives(train_rows, cap=60, weight=1.0):
    """a == b (same component) and b != c (labelled negative)  =>  a != c.

    WARNING: only 77.4% precise on dev (n = 31). Included so the asymmetry between
    the two directions of the relational algebra can be measured, not because it is
    expected to help.
    """
    parent, comps = build_components(train_rows)
    existing = {frozenset((r[0], r[1])) for r in train_rows}
    out = []
    for s1, s2, y, _ in (r[:4] for r in train_rows):
        if int(y) != 0:
            continue
        for b, c in ((s1, s2), (s2, s1)):
            members = comps[_find(parent, b)]
            if not (2 <= len(members) <= cap):
                continue
            for a in members:
                if a == b or frozenset((a, c)) in existing:
                    continue
                out.append((a, c, 0, "aug-negderiv-%d" % len(out), weight))
    return out


def swap_augment(rows, weight=None):
    """Add (b, a, y) for every (a, b, y). The relation is symmetric; a cross-encoder
    with segment embeddings is not, so this has to be taught."""
    out = []
    for i, r in enumerate(rows):
        w = r[4] if (weight is None and len(r) > 4) else (weight if weight is not None else 1.0)
        out.append((r[1], r[0], r[2], "aug-swap-%d" % i, w))
    return out


def replace_positives(base_rows, extra_rows, frac=0.5, seed=11711):
    """Swap `frac` of the labelled positives for derived ones.

    Holds BOTH the row count and the positive rate exactly constant, so any
    difference is attributable to *which* positives the model saw, not how many.

    This replaces an earlier (broken) "subsample to match the prior" control: since
    transitive closure yields only positives, ANY number of them raises the positive
    rate. Matching the prior while adding positives is arithmetically impossible.
    """
    base_pos = [r for r in base_rows if int(r[LABEL]) == 1]
    base_neg = [r for r in base_rows if int(r[LABEL]) == 0]
    extra_pos = [r for r in extra_rows if int(r[LABEL]) == 1]

    m = int(min(len(extra_pos), round(len(base_pos) * frac)))
    rng = np.random.RandomState(seed)
    keep = rng.choice(len(base_pos), size=len(base_pos) - m, replace=False)
    take = rng.choice(len(extra_pos), size=m, replace=False)
    rows = base_neg + [base_pos[i] for i in keep] + [extra_pos[i] for i in take]
    rng.shuffle(rows)
    return rows, m


def take_fraction(extra_rows, frac, seed=11711):
    """Keep a random `frac` of the derived pairs -- for the dose-response sweep."""
    if frac >= 1.0:
        return list(extra_rows)
    k = int(round(len(extra_rows) * max(0.0, frac)))
    if k == 0:
        return []
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(extra_rows), size=k, replace=False)
    return [extra_rows[i] for i in idx]


def positive_rate(rows):
    return sum(1 for r in rows if int(r[LABEL]) == 1) / float(max(1, len(rows)))


def augment_train(
    train_rows,
    use_closure=False,
    use_derived_neg=False,
    use_swap=False,
    cap=60,
    closure_weight=1.0,
    closure_frac=1.0,
    balance="none",
    replace_frac=0.5,
    seed=11711,
    verbose=True,
):
    """Build the Phase 1 training set. Returns 5-tuples (s1, s2, y, id, weight).

    balance:
      "none"    add the derived pairs on top (positive rate rises 0.368 -> 0.563)
      "replace" swap `replace_frac` of labelled positives for derived ones; row
                count and positive rate stay fixed, isolating pair *quality*
    closure_frac: keep only this fraction of derived pairs (dose-response sweep)
    """
    base = [(r[0], r[1], int(r[2]), r[3], 1.0) for r in train_rows]
    extra = []
    if use_closure:
        extra += transitive_positives(train_rows, cap=cap, weight=closure_weight)
    if use_derived_neg:
        extra += derived_negatives(train_rows, cap=cap, weight=closure_weight)
    if closure_frac < 1.0:
        n0 = len(extra)
        extra = take_fraction(extra, closure_frac, seed=seed)
        if verbose:
            print("  closure_frac=%.2f: kept %d/%d derived pairs" % (closure_frac, len(extra), n0))

    if balance == "replace" and extra:
        rows, m = replace_positives(base, extra, frac=replace_frac, seed=seed)
        if verbose:
            print("  balance=replace: swapped %d labelled positives for derived ones" % m)
    else:
        rows = base + extra

    if use_swap:
        rows = rows + swap_augment(rows)

    if verbose:
        print(
            "AUGMENT: base=%d  derived_used=%d  swap=%s  ->  total=%d  positive_rate %.3f -> %.3f"
            % (len(base), len(extra), use_swap, len(rows),
               positive_rate(base), positive_rate(rows))
        )
    return rows


if __name__ == "__main__":
    import sys
    from datasets import load_multitask_data

    path = sys.argv[1] if len(sys.argv) > 1 else "data/quora-paraphrase-train.csv"
    _, _, quora, _, _ = load_multitask_data(
        "data/sst-sentiment-train.csv", path, "data/sts-similarity-train.csv", None, split="train"
    )
    print("\nloaded %d train rows, positive rate %.3f\n" % (len(quora), positive_rate(quora)))
    for name, kw in [
        ("E3  swap only",            dict(use_swap=True)),
        ("E4  closure (all)",        dict(use_closure=True)),
        ("E5  closure REPLACE 50%",  dict(use_closure=True, balance="replace")),
        ("E5b closure 25% dose",     dict(use_closure=True, closure_frac=0.25)),
        ("E7  closure + derived neg",dict(use_closure=True, use_derived_neg=True)),
        ("E4+E3 closure + swap",     dict(use_closure=True, use_swap=True)),
    ]:
        print(name)
        augment_train(quora, **kw)
        print()
