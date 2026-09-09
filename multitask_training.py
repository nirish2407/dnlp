"""Correct training engine for QQP Part 2 and Bonus Task 2.

This module is intentionally separate from the original scaffold loop. The public
entry point in multitask_classifier.py delegates here while the legacy function
remains available for comparison during the refactor.
"""

import csv
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import (
    SentenceClassificationDataset,
    SentencePairDataset,
    load_multitask_data,
    preprocess_string,
)
from evaluation import model_eval_multitask
from moe import collect_router_loss, iter_moe_blocks, reset_router_statistics
from qqp_augment import augment_train


BONUS_TASKS = ("sst", "qqp", "sts")


def _weighted_mean(values, weights):
    if weights is None:
        return values.mean()
    # Match BCEWithLogitsLoss(weight=..., reduction="mean"): divide by the
    # number of elements rather than by the sum of weights.
    return (values * weights).mean()


def symmetric_bernoulli_kl(logits_a, logits_b):
    """Per-example symmetric KL between Bernoulli distributions."""
    logits_a = logits_a.float()
    logits_b = logits_b.float()
    log_pa = F.logsigmoid(logits_a)
    log_qa = F.logsigmoid(-logits_a)
    log_pb = F.logsigmoid(logits_b)
    log_qb = F.logsigmoid(-logits_b)
    pa = log_pa.exp()
    qa = log_qa.exp()
    pb = log_pb.exp()
    qb = log_qb.exp()
    kl_ab = pa * (log_pa - log_pb) + qa * (log_qa - log_qb)
    kl_ba = pb * (log_pb - log_pa) + qb * (log_qb - log_qa)
    return 0.5 * (kl_ab + kl_ba)


def binary_rdrop_loss(logits_a, logits_b, labels, alpha, weights=None):
    """R-Drop objective for a binary QQP logit."""
    labels = labels.float().view(-1)
    logits_a = logits_a.view(-1)
    logits_b = logits_b.view(-1)
    if weights is not None:
        weights = weights.float().view(-1)

    bce_a = F.binary_cross_entropy_with_logits(logits_a, labels, reduction="none")
    bce_b = F.binary_cross_entropy_with_logits(logits_b, labels, reduction="none")
    supervised = 0.5 * (_weighted_mean(bce_a, weights) + _weighted_mean(bce_b, weights))
    consistency = _weighted_mean(symmetric_bernoulli_kl(logits_a, logits_b), weights)
    return supervised + alpha * consistency


def pearson_distance(predictions, targets, eps=1e-8):
    """Differentiable 1-Pearson loss, returning zero for degenerate batches."""
    predictions = predictions.float().view(-1)
    targets = targets.float().view(-1)
    if predictions.numel() < 2:
        return predictions.sum() * 0.0
    pred_centered = predictions - predictions.mean()
    target_centered = targets - targets.mean()
    pred_norm = torch.sqrt(torch.sum(pred_centered.square()))
    target_norm = torch.sqrt(torch.sum(target_centered.square()))
    denominator = pred_norm * target_norm
    if denominator.detach().item() <= eps:
        return predictions.sum() * 0.0
    correlation = torch.sum(pred_centered * target_centered) / denominator.clamp_min(eps)
    return 1.0 - correlation


def load_paws_train(path):
    """Load only a labeled PAWS-Wiki training TSV.

    Validation/test paths are rejected to make accidental diagnostic leakage a
    loud error rather than a silent change to the training distribution.
    """
    basename = os.path.basename(path).lower()
    if "validation" in basename or "test" in basename or "dev" in basename:
        raise ValueError("--paws_train must point to a PAWS training split, not dev/test")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"PAWS training file not found: {path}. "
            "Place the labeled PAWS-Wiki train TSV there or set --paws_ratio 0."
        )

    examples = []
    with open(path, "r", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle, delimiter="\t")):
            if not {"sentence1", "sentence2", "label"}.issubset(row):
                raise ValueError(
                    "PAWS TSV must contain sentence1, sentence2, and label columns"
                )
            examples.append(
                (
                    preprocess_string(row["sentence1"]),
                    preprocess_string(row["sentence2"]),
                    int(float(row["label"])),
                    f"paws-train-{index}",
                )
            )
    if not examples:
        raise ValueError(f"PAWS training file is empty: {path}")
    return examples


def parse_active_tasks(args):
    if args.task != "multitask":
        return (args.task,)
    requested = [item.strip().lower() for item in args.mt_tasks.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(BONUS_TASKS))
    if unknown:
        raise ValueError(f"Unknown --mt_tasks values: {unknown}; expected {BONUS_TASKS}")
    active = tuple(task for task in BONUS_TASKS if task in requested)
    if len(active) < 2:
        raise ValueError("--task multitask requires at least two tasks")
    return active


def build_epoch_schedule(active_tasks, loaders, args, epoch):
    """Return task names for one fixed-update virtual epoch."""
    counts = {task: len(loaders[task]) for task in active_tasks}
    natural_updates = sum(counts.values())
    requested_updates = int(args.mt_updates_per_epoch)
    updates = requested_updates if requested_updates > 0 else natural_updates
    rng = random.Random(args.seed + 1009 * epoch)

    if len(active_tasks) == 1:
        return [active_tasks[0]] * counts[active_tasks[0]]

    schedule = args.mt_schedule
    if schedule == "shuffled":
        schedule = "proportional"
    if schedule == "temperature":
        schedule = "sqrt"

    if schedule == "sequential" and requested_updates <= 0:
        return [task for task in active_tasks for _ in range(counts[task])]

    if schedule == "proportional" and requested_updates <= 0:
        tasks = [task for task in active_tasks for _ in range(counts[task])]
        rng.shuffle(tasks)
        return tasks

    if schedule == "roundrobin":
        return [active_tasks[index % len(active_tasks)] for index in range(updates)]

    alpha = {
        "proportional": 1.0,
        "sqrt": float(args.mt_sampling_alpha),
        "uniform": 0.0,
    }.get(schedule)
    if alpha is None:
        raise ValueError(f"Unsupported multitask schedule: {args.mt_schedule}")

    # Use row counts, as specified in the experiment plan, rather than rounded
    # batch counts. The total update budget remains identical across samplers.
    sizes = {task: len(loaders[task].dataset) for task in active_tasks}
    weights = [sizes[task] ** alpha for task in active_tasks]
    return rng.choices(list(active_tasks), weights=weights, k=updates)


class CyclingBatchSource:
    """Cycle dataloaders when a sampled task exhausts its current iterator."""

    def __init__(self, loaders):
        self.loaders = {name: loader for name, loader in loaders.items() if loader is not None}
        self.iterators = {}

    def next(self, name):
        if name not in self.loaders:
            raise KeyError(f"No dataloader registered for {name}")
        iterator = self.iterators.get(name)
        if iterator is None:
            iterator = iter(self.loaders[name])
            self.iterators[name] = iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(self.loaders[name])
            self.iterators[name] = iterator
            return next(iterator)


def _task_step(model, task, batch, args, device):
    if task == "sst":
        token_ids = batch["token_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device).view(-1)
        logits = model.predict_sentiment(token_ids, attention_mask)
        return F.cross_entropy(logits, labels)

    ids1 = batch["token_ids_1"].to(device)
    mask1 = batch["attention_mask_1"].to(device)
    ids2 = batch["token_ids_2"].to(device)
    mask2 = batch["attention_mask_2"].to(device)
    token_types = batch.get("token_type_ids_1")
    if token_types is not None:
        token_types = token_types.to(device)
    labels = batch["labels"].to(device)

    if task == "qqp":
        weights = batch.get("weights")
        if weights is not None:
            weights = weights.to(device).view(-1)
        logits_a = model.predict_paraphrase(ids1, mask1, ids2, mask2, token_types)
        if args.rdrop_alpha > 0:
            logits_b = model.predict_paraphrase(ids1, mask1, ids2, mask2, token_types)
            return binary_rdrop_loss(
                logits_a, logits_b, labels, args.rdrop_alpha, weights=weights
            )
        return F.binary_cross_entropy_with_logits(
            logits_a.view(-1), labels.float().view(-1), weight=weights
        )

    if task == "sts":
        predictions = model.predict_similarity(
            ids1,
            mask1,
            ids2,
            mask2,
            token_types,
            output_standardized=True,
        ).view(-1)
        targets = (labels.float().view(-1) - model.sts_mean) / model.sts_std
        loss = F.mse_loss(predictions.float(), targets)
        if args.sts_corr_weight > 0:
            loss = loss + args.sts_corr_weight * pearson_distance(predictions, targets)
        return loss

    raise ValueError(f"Unsupported task step: {task}")


def _format_metric(value):
    return "n/a" if value is None else f"{float(value):.4f}"


def train_multitask_v2(
    args,
    model_cls,
    reinit_fn,
    build_optimizer_fn,
    build_scheduler_fn,
    autocast_fn,
    subsample_loader_fn,
    save_model_fn,
):
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    active_tasks = parse_active_tasks(args)

    sst_train_raw, _, qqp_train_raw, sts_train_raw, _ = load_multitask_data(
        args.sst_train, args.quora_train, args.sts_train, args.etpc_train, split="train"
    )
    sst_dev_raw, _, qqp_dev_raw, sts_dev_raw, _ = load_multitask_data(
        args.sst_dev, args.quora_dev, args.sts_dev, args.etpc_dev, split="dev"
    )

    if "qqp" in active_tasks and (
        args.aug_closure or args.aug_swap or args.aug_derived_neg
    ):
        qqp_train_raw = augment_train(
            qqp_train_raw,
            use_closure=args.aug_closure,
            use_derived_neg=args.aug_derived_neg,
            use_swap=args.aug_swap,
            cap=args.closure_cap,
            closure_weight=args.closure_weight,
            closure_frac=args.closure_frac,
            balance=args.closure_balance,
            replace_frac=args.replace_frac,
            seed=args.seed,
        )

    train_sets = {}
    dev_sets = {}
    if "sst" in active_tasks:
        train_sets["sst"] = SentenceClassificationDataset(sst_train_raw, args)
        dev_sets["sst"] = SentenceClassificationDataset(sst_dev_raw, args)
    if "qqp" in active_tasks:
        pair_encoding = args.para_mode == "cross"
        train_sets["qqp"] = SentencePairDataset(
            qqp_train_raw,
            args,
            pair_encoding=pair_encoding,
            max_length=args.max_length,
        )
        dev_sets["qqp"] = SentencePairDataset(
            qqp_dev_raw,
            args,
            pair_encoding=pair_encoding,
            max_length=args.max_length,
        )
    if "sts" in active_tasks:
        pair_encoding = args.sts_mode == "cross"
        train_sets["sts"] = SentencePairDataset(
            sts_train_raw,
            args,
            isRegression=True,
            pair_encoding=pair_encoding,
            max_length=args.max_length,
        )
        dev_sets["sts"] = SentencePairDataset(
            sts_dev_raw,
            args,
            isRegression=True,
            pair_encoding=pair_encoding,
            max_length=args.max_length,
        )

    train_loaders = {
        task: DataLoader(
            dataset,
            shuffle=True,
            batch_size=args.batch_size,
            collate_fn=dataset.collate_fn,
        )
        for task, dataset in train_sets.items()
    }
    dev_loaders = {
        task: DataLoader(
            dataset,
            shuffle=False,
            batch_size=args.batch_size,
            collate_fn=dataset.collate_fn,
        )
        for task, dataset in dev_sets.items()
    }
    train_eval_loaders = {
        task: DataLoader(
            dataset,
            shuffle=False,
            batch_size=args.batch_size,
            collate_fn=dataset.collate_fn,
        )
        for task, dataset in train_sets.items()
        if task != "qqp"
    }
    if "qqp" in train_sets:
        train_eval_loaders["qqp"] = subsample_loader_fn(
            train_sets["qqp"], args, args.train_eval_samples
        )

    paws_loader = None
    if args.paws_ratio > 0:
        if "qqp" not in active_tasks:
            raise ValueError("--paws_ratio requires QQP to be active")
        paws_examples = load_paws_train(args.paws_train)
        paws_dataset = SentencePairDataset(
            paws_examples,
            args,
            pair_encoding=args.para_mode == "cross",
            max_length=args.max_length,
        )
        paws_loader = DataLoader(
            paws_dataset,
            shuffle=True,
            batch_size=args.batch_size,
            collate_fn=paws_dataset.collate_fn,
        )
        print(
            f"Loaded {len(paws_dataset)} PAWS-Wiki train examples; "
            f"{args.paws_ratio:.1%} of QQP updates use PAWS"
        )

    sts_labels = np.asarray([row[2] for row in sts_train_raw], dtype=np.float32)
    sts_mean = float(sts_labels.mean()) if len(sts_labels) else 0.0
    sts_std = float(sts_labels.std()) if len(sts_labels) else 1.0
    if args.sts_mode == "cosine":
        # The cosine head already emits the [0, 5] label range, so it trains
        # against raw targets rather than standardized ones.
        sts_mean, sts_std = 0.0, 1.0
    config = SimpleNamespace(
        hidden_dropout_prob=args.hidden_dropout_prob,
        hidden_size=768,
        data_dir=".",
        option=args.option,
        local_files_only=args.local_files_only,
        task=args.task,
        para_mode=args.para_mode,
        sts_mode=args.sts_mode,
        sts_mean=sts_mean,
        sts_std=max(sts_std, 1e-8),
        # This engine trains SST/QQP/STS only. Without this the ETPC heads
        # would be built and saved untrained in every checkpoint.
        build_etpc_heads=False,
        mt_arch=args.mt_arch,
        mt_num_experts=args.mt_num_experts,
        mt_expert_hidden=args.mt_expert_hidden,
        mt_dense_hidden=args.mt_dense_hidden,
        moe_layers=args.moe_layers,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        moe_expert_intermediate=args.moe_expert_intermediate,
        moe_expert_act=args.moe_expert_act,
        moe_init=args.moe_init,
        moe_jitter=args.moe_jitter,
    )

    model = model_cls(config)
    reinitialized = reinit_fn(model, args.reinit_layers)
    if reinitialized:
        print(f"Re-initialized the top {reinitialized} BERT layer(s) + pooler.")
    model = model.to(device)

    optimizer = build_optimizer_fn(model, args.lr, args.weight_decay)
    first_schedule = build_epoch_schedule(active_tasks, train_loaders, args, epoch=0)
    updates_per_epoch = len(first_schedule)
    total_steps = max(1, updates_per_epoch * args.epochs)
    scheduler = (
        build_scheduler_fn(optimizer, total_steps, args.warmup_ratio)
        if args.warmup_ratio > 0
        else None
    )

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"active_tasks={active_tasks} | schedule={args.mt_schedule} | "
        f"updates/epoch={updates_per_epoch} | total_steps={total_steps}"
    )
    print(
        f"architecture={args.mt_arch} | parameters={total_parameters:,} | "
        f"trainable={trainable:,} | rdrop_alpha={args.rdrop_alpha} | "
        f"paws_ratio={args.paws_ratio}"
    )

    moe_blocks = [(name, block) for name, block in iter_moe_blocks(model)]
    if moe_blocks:
        first = moe_blocks[0][1]
        print(
            f"sparse MoE: layers={[name for name, _ in moe_blocks]} | "
            f"experts={first.num_experts} | top_k={first.top_k} | "
            f"expert_width={first.intermediate_size} | init={args.moe_init} | "
            f"activation={args.moe_expert_act} | aux_weight={args.moe_aux_weight} | "
            f"zloss_weight={args.moe_zloss_weight}"
        )

    best_dev_score = float("-inf")
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        model.train()
        schedule = (
            first_schedule
            if epoch == 0
            else build_epoch_schedule(active_tasks, train_loaders, args, epoch)
        )
        source_loaders = dict(train_loaders)
        if paws_loader is not None:
            source_loaders["paws"] = paws_loader
        sources = CyclingBatchSource(source_loaders)
        source_rng = random.Random(args.seed + 7919 * (epoch + 1))
        task_losses = {task: [] for task in active_tasks}
        router_loss_sum = torch.zeros((), device=device)
        router_loss_steps = 0
        if moe_blocks:
            reset_router_statistics(model)

        for task in schedule:
            source = task
            if task == "qqp" and paws_loader is not None:
                if source_rng.random() < args.paws_ratio:
                    source = "paws"
            batch = sources.next(source)

            optimizer.zero_grad()
            with autocast_fn(args, device):
                loss = _task_step(model, task, batch, args, device)
                if moe_blocks:
                    # The router regularisation is produced during the forward
                    # pass and collected here so it enters the same backward.
                    router_loss = collect_router_loss(
                        model, args.moe_aux_weight, args.moe_zloss_weight
                    )
                    if router_loss is not None:
                        router_loss_sum = router_loss_sum + router_loss.detach()
                        router_loss_steps += 1
                        loss = loss + router_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite {task} loss at epoch {epoch + 1}: {loss.item()}"
                )
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            task_losses[task].append(float(loss.detach().cpu()))

        routing_line = ""
        if moe_blocks:
            summaries = [block.routing_summary() for _, block in moe_blocks]
            entropy = float(np.mean([item["load_entropy"] for item in summaries]))
            max_load = max(item["max_load_fraction"] for item in summaries)
            min_load = min(item["min_load_fraction"] for item in summaries)
            mean_router_loss = (
                float(router_loss_sum.cpu()) / router_loss_steps
                if router_loss_steps
                else 0.0
            )
            uniform_entropy = float(np.log(len(summaries[0]["load_fraction"])))
            routing_line = (
                f"  routing: mean_load_entropy={entropy:.4f} "
                f"(uniform={uniform_entropy:.4f}) | "
                f"load fraction range=[{min_load:.4f}, {max_load:.4f}] | "
                f"mean router loss={mean_router_loss:.4f}"
            )

        metrics_train = model_eval_multitask(
            train_eval_loaders.get("sst"),
            train_eval_loaders.get("qqp"),
            train_eval_loaders.get("sts"),
            None,
            model=model,
            device=device,
            task=args.task,
            active_tasks=active_tasks,
        )
        metrics_dev = model_eval_multitask(
            dev_loaders.get("sst"),
            dev_loaders.get("qqp"),
            dev_loaders.get("sts"),
            None,
            model=model,
            device=device,
            task=args.task,
            active_tasks=active_tasks,
        )
        train_by_task = {
            "qqp": metrics_train[0],
            "sst": metrics_train[3],
            "sts": metrics_train[6],
        }
        dev_by_task = {
            "qqp": metrics_dev[0],
            "sst": metrics_dev[3],
            "sts": metrics_dev[6],
        }
        active_dev_values = [
            float(dev_by_task[task])
            for task in active_tasks
            if dev_by_task[task] is not None and np.isfinite(dev_by_task[task])
        ]
        dev_score = (
            float(np.mean(active_dev_values)) if active_dev_values else float("-inf")
        )

        loss_text = ", ".join(
            f"{task}={np.mean(task_losses[task]):.4f}" for task in active_tasks
        )
        metric_text = ", ".join(
            f"{task}:train={_format_metric(train_by_task[task])}"
            f"/dev={_format_metric(dev_by_task[task])}"
            for task in active_tasks
        )
        print(
            f"Epoch {epoch + 1:02d}: losses[{loss_text}] | "
            f"metrics[{metric_text}] | selection_mean={dev_score:.4f}"
        )
        if routing_line:
            print(routing_line)

        if dev_score > best_dev_score + args.early_stop_min_delta:
            best_dev_score = dev_score
            epochs_no_improve = 0
            save_model_fn(model, optimizer, args, config, args.filepath)
        else:
            epochs_no_improve += 1
            if args.early_stop_patience > 0:
                print(
                    f"  no improvement over {best_dev_score:.4f} "
                    f"({epochs_no_improve}/{args.early_stop_patience})"
                )
                if epochs_no_improve >= args.early_stop_patience:
                    print(
                        f"Early stopping at epoch {epoch + 1}; "
                        f"best selection mean={best_dev_score:.4f}"
                    )
                    break

    return model
