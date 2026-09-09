#!/usr/bin/env python3
"""Routing diagnostics for the Bonus Task D.2 mixture-of-experts checkpoints.

Two model families are supported and reported separately:

``smoe``
    the Mixtral-style sparse mixture inside the encoder, where every *token* is
    routed to its top-k experts. The report contains per-layer expert load,
    routing entropy, the load of the ``[CLS]`` token that feeds the task heads,
    the divergence between the routing distributions of different tasks, and a
    per-expert masking ablation.

``omoe``/``mmoe``
    the dense example-level gates above the pooled representation (Ma et al.,
    2018), reported as mean gate weights, entropy and the same style of expert
    ablation.

Official test labels are never read: every number here comes from the
development split.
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

from datasets import (  # noqa: E402
    SentenceClassificationDataset,
    SentencePairDataset,
    load_multitask_data,
)
from evaluation import model_eval_multitask  # noqa: E402
from moe import (  # noqa: E402
    iter_moe_blocks,
    reset_router_statistics,
    routing_report,
    set_masked_expert,
)
from multitask_classifier import MultitaskBERT, infer_checkpoint_config  # noqa: E402


TASKS = ("sst", "qqp", "sts")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--skip_expert_ablation",
        action="store_true",
        help="skip the extra full-dev pass for each masked expert",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device(name)


def load_checkpoint(path, device):
    try:
        saved = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        saved = torch.load(path, map_location=device)
    model = MultitaskBERT(infer_checkpoint_config(saved))
    model.load_state_dict(saved["model"])
    model = model.to(device).eval()
    if model.mt_arch not in {"omoe", "mmoe", "smoe"}:
        raise ValueError(
            f"Routing diagnostics need an omoe/mmoe/smoe checkpoint, got "
            f"{model.mt_arch!r}"
        )
    return saved, model


def active_tasks(saved_args):
    if getattr(saved_args, "task", None) != "multitask":
        raise ValueError("Expected a --task multitask checkpoint")
    requested = {
        item.strip()
        for item in getattr(saved_args, "mt_tasks", "sst,qqp,sts").split(",")
        if item.strip()
    }
    return tuple(task for task in TASKS if task in requested)


def build_dev_loaders(saved_args, tasks, batch_size):
    sst_raw, _, qqp_raw, sts_raw, _ = load_multitask_data(
        saved_args.sst_dev,
        saved_args.quora_dev,
        saved_args.sts_dev,
        saved_args.etpc_dev,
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
    return {
        task: DataLoader(
            dataset,
            shuffle=False,
            batch_size=batch_size,
            collate_fn=dataset.collate_fn,
        )
        for task, dataset in datasets.items()
    }


def encode_batch(model, task, batch, device):
    """Run the encoder exactly as the corresponding task head would."""
    if task == "sst":
        return model.forward(
            batch["token_ids"].to(device),
            batch["attention_mask"].to(device),
        )
    token_types = batch.get("token_type_ids_1")
    if token_types is not None:
        token_types = token_types.to(device)
    return model.forward(
        batch["token_ids_1"].to(device),
        batch["attention_mask_1"].to(device),
        token_types,
    )


# --- dense example-level gates (OMoE / MMoE) ----------------------------
def collect_gate_stats(model, loaders, tasks, device):
    stats = {}
    with torch.no_grad():
        for task in tasks:
            gate_sum = None
            entropy_sum = 0.0
            count = 0
            for batch in loaders[task]:
                pooled = encode_batch(model, task, batch, device)
                gates = model.router.gate_weights(pooled, task).float()
                entropy = -(gates * gates.clamp_min(1e-12).log()).sum(dim=-1)
                batch_sum = gates.sum(dim=0)
                gate_sum = batch_sum if gate_sum is None else gate_sum + batch_sum
                entropy_sum += float(entropy.sum().cpu())
                count += gates.shape[0]

            mean_gate = (gate_sum / count).cpu().numpy()
            stats[task] = {
                "examples": count,
                "mean_gate": [float(value) for value in mean_gate],
                "mean_entropy": entropy_sum / count,
                "effective_experts": float(np.exp(entropy_sum / count)),
            }
    return stats


# --- sparse token-level routing (SMoE) ----------------------------------
def collect_routing_stats(model, loaders, tasks, device):
    """Per-task, per-layer expert load measured on the development split."""
    stats = {}
    with torch.no_grad():
        for task in tasks:
            reset_router_statistics(model)
            for batch in loaders[task]:
                encode_batch(model, task, batch, device)
            stats[task] = routing_report(model)
    reset_router_statistics(model)
    return stats


def jensen_shannon(left, right):
    """Symmetric divergence between two expert-load distributions, in nats."""
    left = np.asarray(left, dtype=np.float64) + 1e-12
    right = np.asarray(right, dtype=np.float64) + 1e-12
    left = left / left.sum()
    right = right / right.sum()
    mixture = 0.5 * (left + right)

    def kl(p, q):
        return float(np.sum(p * np.log(p / q)))

    return 0.5 * kl(left, mixture) + 0.5 * kl(right, mixture)


def routing_divergence(stats, tasks, key="load_fraction"):
    """Task-pair divergence of the routing distribution, per MoE layer."""
    layers = sorted(stats[tasks[0]])
    report = {}
    for layer in layers:
        pairs = {}
        for index, left in enumerate(tasks):
            for right in tasks[index + 1 :]:
                pairs[f"{left}__{right}"] = jensen_shannon(
                    stats[left][layer][key], stats[right][layer][key]
                )
        report[layer] = pairs
    return report


# --- shared reporting ---------------------------------------------------
def scores_from_metrics(metrics, tasks):
    values = {"qqp": metrics[0], "sst": metrics[3], "sts": metrics[6]}
    return {task: None if values[task] is None else float(values[task]) for task in tasks}


def evaluate(model, loaders, tasks, device):
    metrics = model_eval_multitask(
        loaders.get("sst"),
        loaders.get("qqp"),
        loaders.get("sts"),
        None,
        model=model,
        device=device,
        task="multitask",
        active_tasks=tasks,
    )
    return scores_from_metrics(metrics, tasks)


def expert_ablation(model, loaders, tasks, device, baseline, num_experts, mask_fn):
    """Development cost of removing each expert from the router."""
    results = []
    try:
        for expert_index in range(num_experts):
            mask_fn(expert_index)
            scores = evaluate(model, loaders, tasks, device)
            results.append(
                {
                    "disabled_expert": expert_index,
                    "metrics": scores,
                    "drops": {task: baseline[task] - scores[task] for task in tasks},
                    "mean_drop": float(
                        np.mean([baseline[task] - scores[task] for task in tasks])
                    ),
                }
            )
    finally:
        mask_fn(None)
        model.eval()
    return results


def main():
    args = parse_args()
    device = choose_device(args.device)
    saved, model = load_checkpoint(args.ckpt, device)
    saved_args = saved["args"]
    tasks = active_tasks(saved_args)
    loaders = build_dev_loaders(saved_args, tasks, args.batch_size)

    baseline = evaluate(model, loaders, tasks, device)
    report = {
        "checkpoint": args.ckpt,
        "architecture": model.mt_arch,
        "tasks": list(tasks),
        "metrics": baseline,
        "official_test_labels_used": False,
    }

    if model.mt_arch == "smoe":
        blocks = [block for _, block in iter_moe_blocks(model)]
        num_experts = blocks[0].num_experts
        report["configuration"] = {
            "layers": [name for name, _ in iter_moe_blocks(model)],
            "num_experts": num_experts,
            "top_k": blocks[0].top_k,
            "expert_width": blocks[0].intermediate_size,
            "init": getattr(saved_args, "moe_init", "upcycle"),
            "aux_weight": getattr(saved_args, "moe_aux_weight", None),
        }
        stats = collect_routing_stats(model, loaders, tasks, device)
        report["routing"] = stats
        report["routing_divergence"] = routing_divergence(stats, tasks)
        report["cls_routing_divergence"] = routing_divergence(
            stats, tasks, key="cls_load_fraction"
        )
        mask_fn = lambda index: set_masked_expert(model, index)  # noqa: E731
    else:
        num_experts = model.router.num_experts
        report["residual_scale"] = float(model.router.residual_scale.detach().cpu())
        stats = collect_gate_stats(model, loaders, tasks, device)
        report["gate_usage"] = stats
        report["mean_gate_divergence"] = {
            f"{left}__{right}": jensen_shannon(
                stats[left]["mean_gate"], stats[right]["mean_gate"]
            )
            for index, left in enumerate(tasks)
            for right in tasks[index + 1 :]
        }

        def mask_fn(index):
            model.router.disabled_expert = index

    if not args.skip_expert_ablation:
        report["expert_ablation"] = expert_ablation(
            model, loaders, tasks, device, baseline, num_experts, mask_fn
        )

    parent = os.path.dirname(args.out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
