#!/usr/bin/env python3
"""Evaluate every BONUS D.2 checkpoint on the development split.

The result is one tracked JSON file backing the architecture-screen table in
`docs/7_Bonus_Multitask_Classification/bonus-d2-multitask.md`, so that no number in the report depends on a
SLURM log. Single-task checkpoints are scored on their own task only;
multitask checkpoints are scored on all three and summarised by the mean of
SST accuracy, QQP accuracy and STS Pearson correlation.

Official test labels are never read.
"""

import argparse
import glob
import json
import os
import re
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

from datasets import (  # noqa: E402
    SentenceClassificationDataset,
    SentencePairDataset,
    load_multitask_data,
)
from evaluation import model_eval_multitask  # noqa: E402
from moe import iter_moe_blocks  # noqa: E402
from multitask_classifier import MultitaskBERT, infer_checkpoint_config  # noqa: E402


TASKS = ("sst", "qqp", "sts")
RUN_PATTERN = re.compile(r"bonus2-(?P<run>.+?)-s(?P<seed>\d+)\.pt$")
PREFIX_PATTERN = re.compile(r"^finetune-\d+-[\d.e-]+-")


def run_name(basename):
    """Derive a stable run label from a checkpoint filename."""
    match = RUN_PATTERN.search(basename)
    if match:
        return match.group("run"), int(match.group("seed"))
    stem = PREFIX_PATTERN.sub("", basename[:-3] if basename.endswith(".pt") else basename)
    seed = re.search(r"-s(\d+)$", stem)
    return (stem[: seed.start()] if seed else stem), (int(seed.group(1)) if seed else None)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--glob",
        nargs="+",
        default=["models/*bonus2-*.pt", "models/*qqp-cross-ri0-swp.pt"],
        help="checkpoint globs; the run name and seed are read from the filename. "
        "The second default picks up the single-task QQP control, which predates "
        "the bonus2 naming convention.",
    )
    parser.add_argument("--out", default="analysis/7_Bonus_Multitask_Classification/diag/architecture_screen.json")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device(name)


def build_dev_loaders(saved_args, tasks, batch_size, cache):
    """Dev loaders for the requested tasks, reusing tokenised datasets."""
    key = (
        tuple(sorted(tasks)),
        getattr(saved_args, "para_mode", "cross"),
        getattr(saved_args, "sts_mode", "cross"),
        getattr(saved_args, "max_length", 128),
        batch_size,
    )
    if key in cache:
        return cache[key]

    sst_raw, _, qqp_raw, sts_raw, _ = load_multitask_data(
        saved_args.sst_dev,
        saved_args.quora_dev,
        saved_args.sts_dev,
        None,
        split="dev",
    )
    datasets = {}
    if "sst" in tasks:
        datasets["sst"] = SentenceClassificationDataset(sst_raw, saved_args)
    if "qqp" in tasks:
        datasets["qqp"] = SentencePairDataset(
            qqp_raw,
            saved_args,
            pair_encoding=getattr(saved_args, "para_mode", "cross") == "cross",
            max_length=getattr(saved_args, "max_length", 128),
        )
    if "sts" in tasks:
        datasets["sts"] = SentencePairDataset(
            sts_raw,
            saved_args,
            isRegression=True,
            pair_encoding=getattr(saved_args, "sts_mode", "cross") == "cross",
            max_length=getattr(saved_args, "max_length", 128),
        )
    loaders = {
        task: DataLoader(
            dataset,
            shuffle=False,
            batch_size=batch_size,
            collate_fn=dataset.collate_fn,
        )
        for task, dataset in datasets.items()
    }
    cache[key] = loaders
    return loaders


def describe(model, saved_args):
    """The configuration fields that distinguish one run from another."""
    architecture = getattr(saved_args, "mt_arch", "shared")
    entry = {
        "task": getattr(saved_args, "task", "unknown"),
        "architecture": architecture if saved_args.task == "multitask" else "single-task",
        "schedule": getattr(saved_args, "mt_schedule", None)
        if saved_args.task == "multitask"
        else None,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    if architecture == "smoe":
        blocks = [block for _, block in iter_moe_blocks(model)]
        entry["moe"] = {
            "layers": [name for name, _ in iter_moe_blocks(model)],
            "num_experts": blocks[0].num_experts,
            "top_k": blocks[0].top_k,
            "expert_width": blocks[0].intermediate_size,
            "init": getattr(saved_args, "moe_init", None),
            "activation": getattr(saved_args, "moe_expert_act", None),
            "aux_weight": getattr(saved_args, "moe_aux_weight", None),
            "zloss_weight": getattr(saved_args, "moe_zloss_weight", None),
        }
    elif architecture in {"expert1", "dense", "omoe", "mmoe"}:
        entry["adapter"] = {
            "num_experts": getattr(saved_args, "mt_num_experts", None),
            "expert_hidden": getattr(saved_args, "mt_expert_hidden", None),
            "dense_hidden": getattr(saved_args, "mt_dense_hidden", None),
        }
    return entry


def evaluate_checkpoint(path, device, batch_size, cache):
    try:
        saved = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        saved = torch.load(path, map_location=device)
    model = MultitaskBERT(infer_checkpoint_config(saved))
    model.load_state_dict(saved["model"])
    model = model.to(device).eval()
    saved_args = saved["args"]

    if saved_args.task == "multitask":
        requested = {
            item.strip()
            for item in getattr(saved_args, "mt_tasks", "sst,qqp,sts").split(",")
            if item.strip()
        }
        tasks = tuple(task for task in TASKS if task in requested)
    else:
        tasks = (saved_args.task,)

    loaders = build_dev_loaders(saved_args, tasks, batch_size, cache)
    metrics = model_eval_multitask(
        loaders.get("sst"),
        loaders.get("qqp"),
        loaders.get("sts"),
        None,
        model=model,
        device=device,
        task=saved_args.task,
        active_tasks=tasks,
    )
    values = {"qqp": metrics[0], "sst": metrics[3], "sts": metrics[6]}
    scores = {
        f"{task}_{'pearson' if task == 'sts' else 'accuracy'}": float(values[task])
        for task in tasks
        if values[task] is not None
    }
    entry = describe(model, saved_args)
    entry["tasks"] = list(tasks)
    entry["metrics"] = scores
    if len(tasks) == 3:
        entry["metrics"]["mean"] = float(np.mean(list(scores.values())))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return entry


def main():
    args = parse_args()
    device = choose_device(args.device)
    paths = sorted({path for pattern in args.glob for path in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"No checkpoint matched {args.glob!r}")

    cache = {}
    runs = {}
    for path in paths:
        name, seed = run_name(os.path.basename(path))
        print(f"[{len(runs) + 1}/{len(paths)}] {name} seed={seed}", flush=True)
        entry = evaluate_checkpoint(path, device, args.batch_size, cache)
        entry["checkpoint"] = path
        entry["seed"] = seed
        runs.setdefault(name, []).append(entry)

    report = {
        "official_test_labels_used": False,
        "split": "dev",
        "runs": runs,
    }
    parent = os.path.dirname(args.out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"\nWrote {args.out}\n")
    for name in sorted(runs):
        for entry in runs[name]:
            scores = " ".join(
                f"{key}={value:.4f}" for key, value in sorted(entry["metrics"].items())
            )
            print(f"{name:<16} seed={entry['seed']} params={entry['parameters']:>12,}  {scores}")


if __name__ == "__main__":
    main()
