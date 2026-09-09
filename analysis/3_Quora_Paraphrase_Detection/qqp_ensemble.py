#!/usr/bin/env python3
"""QQP ensemble selection and final prediction generation.

Development labels only. Five-fold cross-fitting scores the selection procedure
without reporting the same examples that chose the members and the threshold.
The final equal-weight ensemble and threshold are refit on all of dev and then
applied unchanged to train and test.
"""

import argparse
import csv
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

from datasets import SentencePairDataset, preprocess_string  # noqa: E402
from multitask_classifier import MultitaskBERT, infer_checkpoint_config  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--dev", default="data/quora-paraphrase-dev.csv")
    parser.add_argument("--train", default="data/quora-paraphrase-train.csv")
    parser.add_argument("--test", default="data/quora-paraphrase-test-student.csv")
    parser.add_argument(
        "--output_dir",
        default="predictions/bert",
        help="destination for the submitted test predictions",
    )
    parser.add_argument(
        "--train_dev_output_dir",
        default="analysis/3_Quora_Paraphrase_Detection/predictions",
        help="destination for the train and dev predictions, which stay out "
             "of predictions/ so that directory holds only the test files",
    )
    parser.add_argument(
        "--report", default="analysis/3_Quora_Paraphrase_Detection/diag/final_ensemble_plain.json"
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument(
        "--max_members",
        type=int,
        default=0,
        help="greedy ensemble-size cap; 0 permits every supplied checkpoint",
    )
    parser.add_argument(
        "--symmetry_average",
        action="store_true",
        help="average p(a,b) and p(b,a) for every checkpoint",
    )
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--selection_only",
        action="store_true",
        help="select/report on dev without running train and official-test inference",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="debug-only dev row limit; requires --selection_only",
    )
    return parser.parse_args()


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device(name)


def load_rows(path, labeled):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            label = int(float(row["is_duplicate"])) if labeled else 0
            sent_id = row.get("id", str(index)).lower().strip()
            rows.append(
                (
                    preprocess_string(row["sentence1"]),
                    preprocess_string(row["sentence2"]),
                    label,
                    sent_id,
                )
            )
    if not rows:
        raise ValueError(f"No QQP rows loaded from {path}")
    return rows


def load_model(checkpoint, device, batch_size):
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        saved = torch.load(checkpoint, map_location="cpu")
    config = infer_checkpoint_config(saved)
    train_args = saved["args"]
    model = MultitaskBERT(config)
    model.load_state_dict(saved["model"])
    del saved
    model = model.to(device).eval()
    train_args.batch_size = batch_size
    train_args.max_length = getattr(train_args, "max_length", 128)
    train_args.para_mode = getattr(train_args, "para_mode", "bi")
    return model, train_args


@torch.no_grad()
def score_rows(model, rows, train_args, device, swap=False):
    if swap:
        rows = [(right, left, label, sent_id) for left, right, label, sent_id in rows]
    dataset = SentencePairDataset(
        rows,
        train_args,
        pair_encoding=train_args.para_mode == "cross",
        max_length=train_args.max_length,
    )
    loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=train_args.batch_size,
        collate_fn=dataset.collate_fn,
    )
    probabilities = []
    for batch in loader:
        logits = model.predict_paraphrase(
            batch["token_ids_1"].to(device),
            batch["attention_mask_1"].to(device),
            batch["token_ids_2"].to(device),
            batch["attention_mask_2"].to(device),
            batch["token_type_ids_1"].to(device),
        )
        probabilities.append(torch.sigmoid(logits.view(-1)).float().cpu().numpy())
    return np.concatenate(probabilities)


def score_checkpoint(checkpoint, rows, device, batch_size, symmetry_average):
    print(f"scoring {checkpoint} on {len(rows)} examples")
    model, train_args = load_model(checkpoint, device, batch_size)
    probabilities = score_rows(model, rows, train_args, device)
    if symmetry_average:
        probabilities = 0.5 * (
            probabilities + score_rows(model, rows, train_args, device, swap=True)
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probabilities


def optimal_threshold(probabilities, labels):
    """Find the exact accuracy-optimal >= threshold without splitting ties."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order]

    correct = int(np.sum(labels == 0))
    best_correct = correct
    best_threshold = float(np.nextafter(1.0, 2.0))
    index = 0
    while index < len(labels):
        end = index + 1
        value = sorted_probabilities[index]
        while end < len(labels) and sorted_probabilities[end] == value:
            end += 1
        group = sorted_labels[index:end]
        correct += int(np.sum(group == 1) - np.sum(group == 0))
        candidate = float(value)
        if correct > best_correct or (
            correct == best_correct
            and abs(candidate - 0.5) < abs(best_threshold - 0.5)
        ):
            best_correct = correct
            best_threshold = candidate
        index = end
    return best_threshold, best_correct / len(labels)


def greedy_ensemble(probability_matrix, labels, candidate_indices, max_members=0):
    selected = []
    remaining = list(candidate_indices)
    best_accuracy = float("-inf")
    best_threshold = 0.5
    limit = max_members if max_members > 0 else len(remaining)

    while remaining and len(selected) < limit:
        best_addition = None
        best_addition_accuracy = float("-inf")
        best_addition_threshold = 0.5
        for candidate in remaining:
            members = selected + [candidate]
            probabilities = probability_matrix[members].mean(axis=0)
            threshold, accuracy = optimal_threshold(probabilities, labels)
            if accuracy > best_addition_accuracy + 1e-15 or (
                abs(accuracy - best_addition_accuracy) <= 1e-15
                and (best_addition is None or candidate < best_addition)
            ):
                best_addition = candidate
                best_addition_accuracy = accuracy
                best_addition_threshold = threshold

        if selected and best_addition_accuracy <= best_accuracy + 1e-15:
            break
        selected.append(best_addition)
        remaining.remove(best_addition)
        best_accuracy = best_addition_accuracy
        best_threshold = best_addition_threshold

    return selected, best_threshold, best_accuracy


def stratified_folds(labels, folds, seed):
    labels = np.asarray(labels, dtype=np.int64)
    if folds < 2:
        raise ValueError("--folds must be at least 2")
    smallest_class = min(int(np.sum(labels == 0)), int(np.sum(labels == 1)))
    if folds > smallest_class:
        raise ValueError("--folds exceeds the number of examples in the smallest class")
    rng = np.random.RandomState(seed)
    assignments = np.empty(len(labels), dtype=np.int64)
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        assignments[indices] = np.arange(len(indices)) % folds
    return assignments


def cross_fitted_selection(probability_matrix, labels, names, folds, seed, max_members):
    assignments = stratified_folds(labels, folds, seed)
    out_of_fold_predictions = np.zeros(len(labels), dtype=np.int64)
    reports = []
    all_candidates = list(range(probability_matrix.shape[0]))
    for fold in range(folds):
        held_out = assignments == fold
        training = ~held_out
        selected, threshold, selection_accuracy = greedy_ensemble(
            probability_matrix[:, training],
            labels[training],
            all_candidates,
            max_members=max_members,
        )
        held_out_probabilities = probability_matrix[selected][:, held_out].mean(axis=0)
        held_out_predictions = (held_out_probabilities >= threshold).astype(np.int64)
        out_of_fold_predictions[held_out] = held_out_predictions
        reports.append(
            {
                "fold": fold,
                "selected": [names[index] for index in selected],
                "threshold": threshold,
                "selection_accuracy": selection_accuracy,
                "held_out_examples": int(np.sum(held_out)),
                "held_out_accuracy": float(np.mean(held_out_predictions == labels[held_out])),
            }
        )
    return out_of_fold_predictions, reports


def probability_metrics(probabilities, labels, bins=15):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    nll = -np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))
    brier = np.mean((probabilities - labels) ** 2)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (probabilities >= lower) & (
            probabilities <= upper if upper == 1.0 else probabilities < upper
        )
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(probabilities[mask]) - np.mean(labels[mask]))
    return {"nll": float(nll), "brier": float(brier), "ece_15": float(ece)}


def paired_bootstrap(predictions_a, predictions_b, labels, samples, seed):
    if samples <= 0:
        return None
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    correct_a = (np.asarray(predictions_a) == labels).astype(np.float64)
    correct_b = (np.asarray(predictions_b) == labels).astype(np.float64)
    differences = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sample = rng.randint(0, len(labels), size=len(labels))
        differences[index] = np.mean(correct_a[sample] - correct_b[sample])
    lower, upper = np.percentile(differences, [2.5, 97.5])
    # The add-one correction avoids claiming an impossible Monte-Carlo p=0
    # when no sampled difference crosses zero.
    lower_tail = (np.sum(differences <= 0) + 1.0) / (samples + 1.0)
    upper_tail = (np.sum(differences >= 0) + 1.0) / (samples + 1.0)
    p_value = min(1.0, 2.0 * min(lower_tail, upper_tail))
    return {
        "mean_accuracy_difference": float(np.mean(differences)),
        "ci95": [float(lower), float(upper)],
        "two_sided_p": float(p_value),
        "samples": samples,
    }


def write_predictions(path, rows, probabilities, threshold):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    predictions = (np.asarray(probabilities) >= threshold).astype(np.int64)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("id,Predicted_Is_Paraphrase\n")
        for row, prediction in zip(rows, predictions):
            handle.write(f"{row[3]}\t{int(prediction)}\n")


def write_json(path, value):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main():
    args = parse_args()
    if args.limit and not args.selection_only:
        raise ValueError("--limit is debug-only and requires --selection_only")
    missing = [path for path in args.checkpoints if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")

    device = choose_device(args.device)
    dev_rows = load_rows(args.dev, labeled=True)
    if args.limit:
        dev_rows = dev_rows[: args.limit]
    labels = np.asarray([row[2] for row in dev_rows], dtype=np.int64)
    names = [os.path.basename(path) for path in args.checkpoints]
    dev_matrix = np.stack(
        [
            score_checkpoint(
                checkpoint,
                dev_rows,
                device,
                args.batch_size,
                args.symmetry_average,
            )
            for checkpoint in args.checkpoints
        ]
    )

    out_of_fold_predictions, fold_reports = cross_fitted_selection(
        dev_matrix,
        labels,
        names,
        args.folds,
        args.seed,
        args.max_members,
    )
    candidates = list(range(len(args.checkpoints)))
    selected, threshold, refit_accuracy = greedy_ensemble(
        dev_matrix, labels, candidates, max_members=args.max_members
    )
    selected_probabilities = dev_matrix[selected].mean(axis=0)
    refit_predictions = (selected_probabilities >= threshold).astype(np.int64)
    fixed_predictions = (selected_probabilities >= 0.5).astype(np.int64)
    baseline_predictions = (dev_matrix[0] >= 0.5).astype(np.int64)

    report = {
        "protocol": {
            "selection_split": args.dev,
            "folds": args.folds,
            "seed": args.seed,
            "equal_member_weights": True,
            "symmetry_average": args.symmetry_average,
            "official_test_labels_used": False,
        },
        "checkpoints": args.checkpoints,
        "cross_fitted": {
            "accuracy": float(np.mean(out_of_fold_predictions == labels)),
            "folds": fold_reports,
        },
        "refit_on_all_dev": {
            "selected": [args.checkpoints[index] for index in selected],
            "threshold": threshold,
            "accuracy_at_selected_threshold": refit_accuracy,
            "accuracy_at_0.5": float(np.mean(fixed_predictions == labels)),
            "probability_metrics": probability_metrics(selected_probabilities, labels),
        },
        "first_checkpoint_baseline": {
            "checkpoint": args.checkpoints[0],
            "accuracy_at_0.5": float(np.mean(baseline_predictions == labels)),
        },
        "paired_bootstrap_refit_vs_first_checkpoint": paired_bootstrap(
            refit_predictions,
            baseline_predictions,
            labels,
            args.bootstrap_samples,
            args.seed,
        ),
    }
    write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))

    if args.selection_only:
        return

    split_specs = (
        ("train", args.train, True, "quora-paraphrase-train-output.csv"),
        ("dev", args.dev, True, "quora-paraphrase-dev-output.csv"),
        ("test", args.test, False, "quora-paraphrase-test-output.csv"),
    )
    for split_name, path, labeled, filename in split_specs:
        rows = dev_rows if split_name == "dev" else load_rows(path, labeled=labeled)
        if split_name == "dev":
            probabilities = selected_probabilities
        else:
            probabilities = np.mean(
                [
                    score_checkpoint(
                        args.checkpoints[index],
                        rows,
                        device,
                        args.batch_size,
                        args.symmetry_average,
                    )
                    for index in selected
                ],
                axis=0,
            )
        target_dir = (
            args.output_dir if split_name == "test" else args.train_dev_output_dir
        )
        output_path = os.path.join(target_dir, filename)
        write_predictions(output_path, rows, probabilities, threshold)
        print(f"wrote {split_name} predictions to {output_path}")


if __name__ == "__main__":
    main()
