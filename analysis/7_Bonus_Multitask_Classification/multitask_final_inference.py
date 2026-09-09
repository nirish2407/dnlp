#!/usr/bin/env python3
"""Generate train/dev/test predictions for a trained Bonus-D.2 checkpoint.

Test predictions go to predictions/bert/multitask/; train and dev go to
analysis/7_Bonus_Multitask_Classification/predictions/.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# Repo root is three levels up from analysis/<n>_<Task_Name>/. Get it wrong and
# `from datasets import ...` quietly picks up HuggingFace's package, not ours.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, _REPO_ROOT)

from datasets import (  # noqa: E402
    SentenceClassificationDataset,
    SentenceClassificationTestDataset,
    SentencePairDataset,
    SentencePairTestDataset,
    load_multitask_data,
)
from evaluation import model_eval_multitask, model_eval_test_multitask  # noqa: E402
from multitask_classifier import MultitaskBERT, infer_checkpoint_config  # noqa: E402


TASKS = ("sst", "qqp", "sts")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--output_dir",
        default="predictions/bert/multitask",
        help="destination for the test predictions",
    )
    parser.add_argument(
        "--train_dev_output_dir",
        default="analysis/7_Bonus_Multitask_Classification/predictions",
        help="destination for the train and dev predictions, which stay out "
             "of predictions/ so that directory holds only the test files",
    )
    parser.add_argument("--report", default="analysis/7_Bonus_Multitask_Classification/diag/final_metrics.json")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device(name)


def load_checkpoint(path, device, batch_size):
    try:
        saved = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        saved = torch.load(path, map_location=device)
    model = MultitaskBERT(infer_checkpoint_config(saved))
    model.load_state_dict(saved["model"])
    model = model.to(device).eval()
    args = saved["args"]
    args.batch_size = batch_size
    args.max_length = getattr(args, "max_length", 128)
    return model, args


def source_paths(args, split):
    suffix = "test" if split == "test" else split
    defaults = {
        "sst": f"data/sst-sentiment-{suffix}{'-student' if split == 'test' else ''}.csv",
        "qqp": f"data/quora-paraphrase-{suffix}{'-student' if split == 'test' else ''}.csv",
        "sts": f"data/sts-similarity-{suffix}{'-student' if split == 'test' else ''}.csv",
    }
    names = {"sst": f"sst_{split}", "qqp": f"quora_{split}", "sts": f"sts_{split}"}
    return {
        task: getattr(args, names[task], None) or defaults[task]
        for task in TASKS
    }


def build_loaders(raw, args, split, batch_size):
    sst_raw, _, qqp_raw, sts_raw, _ = raw
    pair_kwargs = {
        "pair_encoding": getattr(args, "para_mode", "bi") == "cross",
        "max_length": args.max_length,
    }
    sts_kwargs = {
        "pair_encoding": getattr(args, "sts_mode", "bi") == "cross",
        "max_length": args.max_length,
    }
    if split == "test":
        datasets = {
            "sst": SentenceClassificationTestDataset(sst_raw, args),
            "qqp": SentencePairTestDataset(qqp_raw, args, **pair_kwargs),
            "sts": SentencePairTestDataset(sts_raw, args, **sts_kwargs),
        }
    else:
        datasets = {
            "sst": SentenceClassificationDataset(sst_raw, args),
            "qqp": SentencePairDataset(qqp_raw, args, **pair_kwargs),
            "sts": SentencePairDataset(sts_raw, args, isRegression=True, **sts_kwargs),
        }
    return {
        task: DataLoader(
            dataset,
            shuffle=False,
            batch_size=batch_size,
            collate_fn=dataset.collate_fn,
        )
        for task, dataset in datasets.items()
    }


def write_prediction(path, header, ids, predictions, clip=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"id,{header}\n")
        for sent_id, prediction in zip(ids, predictions):
            value = float(prediction)
            if clip is not None:
                value = float(np.clip(value, clip[0], clip[1]))
            elif header != "Predicted_Similarity":
                value = int(value)
            handle.write(f"{sent_id}\t{value}\n")


def main():
    cli = parse_args()
    device = choose_device(cli.device)
    model, saved_args = load_checkpoint(cli.ckpt, device, cli.batch_size)
    report = {
        "checkpoint": cli.ckpt,
        "official_test_labels_used": False,
        "prediction_postprocessing": {
            "sts_clip": [0.0, 5.0],
            "reported_metrics_before_postprocessing": True,
        },
        "metrics": {},
    }

    for split in ("train", "dev", "test"):
        paths = source_paths(saved_args, split)
        raw = load_multitask_data(paths["sst"], paths["qqp"], paths["sts"], None, split=split)
        loaders = build_loaders(raw, saved_args, split, cli.batch_size)
        if split == "test":
            qqp_pred, qqp_ids, sst_pred, sst_ids, sts_pred, sts_ids, _, _ = (
                model_eval_test_multitask(
                    loaders["sst"], loaders["qqp"], loaders["sts"], None,
                    model, device, "multitask", active_tasks=TASKS,
                )
            )
        else:
            values = model_eval_multitask(
                loaders["sst"], loaders["qqp"], loaders["sts"], None,
                model, device, "multitask", active_tasks=TASKS,
            )
            qqp_acc, qqp_pred, qqp_ids = values[0:3]
            sst_acc, sst_pred, sst_ids = values[3:6]
            sts_corr, sts_pred, sts_ids = values[6:9]
            report["metrics"][split] = {
                "sst_accuracy": float(sst_acc),
                "qqp_accuracy": float(qqp_acc),
                "sts_pearson": float(sts_corr),
                "mean": float(np.mean([sst_acc, qqp_acc, sts_corr])),
            }
        out_dir = cli.output_dir if split == "test" else cli.train_dev_output_dir
        write_prediction(
            os.path.join(out_dir, f"sst-sentiment-{split}-output.csv"),
            "Predicted_Sentiment", sst_ids, sst_pred,
        )
        write_prediction(
            os.path.join(out_dir, f"quora-paraphrase-{split}-output.csv"),
            "Predicted_Is_Paraphrase", qqp_ids, qqp_pred,
        )
        write_prediction(
            os.path.join(out_dir, f"sts-similarity-{split}-output.csv"),
            "Predicted_Similarity", sts_ids, sts_pred, clip=(0.0, 5.0),
        )

    parent = os.path.dirname(cli.report)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(cli.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
