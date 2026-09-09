#!/usr/bin/env python3

"""
Model evaluation functions.

When training your multitask model, you will find it useful to run
model_eval_multitask to be able to evaluate your model on the 3 tasks in the
development set.

Before submission, your code needs to call test_model_multitask(args, model, device) to generate
your predictions. We'll evaluate these predictions against our labels on our end,
which is how the leaderboard will be updated.
The provided test_model() function in multitask_classifier.py **already does this for you**,
so unless you change it you shouldn't need to call anything from here
explicitly aside from model_eval_multitask.
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import (
    SentenceClassificationDataset,
    SentenceClassificationTestDataset,
    SentencePairDataset,
    SentencePairTestDataset,
    load_multitask_data,
)

TQDM_DISABLE = True


def _task_enabled(task, candidate, active_tasks=None):
    """Whether candidate belongs to this evaluation request.

    Appendix D.2 multitask means SST+QQP+STS only; it must never implicitly
    activate ETPC. active_tasks supports controlled no-STS/no-task ablations.
    """
    if task == candidate:
        return True
    if task != "multitask" or candidate == "etpc":
        return False
    return active_tasks is None or candidate in set(active_tasks)


def _safe_pearson(predictions, targets):
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(predictions) < 2 or predictions.std() == 0 or targets.std() == 0:
        return 0.0
    return float(np.corrcoef(predictions, targets)[0, 1])


def _ensure_parent(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


# Perform model evaluation
def model_eval_multitask(
    sst_dataloader, quora_dataloader, sts_dataloader, etpc_dataloader,
    model, device, task, active_tasks=None
):
    model.eval()  # switch to eval model, will turn off randomness like dropout

    with torch.no_grad():
        quora_y_true = []
        quora_y_pred = []
        quora_sent_ids = []

        # Evaluate paraphrase detection.
        if _task_enabled(task, "qqp", active_tasks):
            for step, batch in enumerate(tqdm(quora_dataloader, desc="eval", disable=TQDM_DISABLE)):
                (b_ids1, b_mask1, b_ids2, b_mask2, b_labels, b_sent_ids) = (
                    batch["token_ids_1"],
                    batch["attention_mask_1"],
                    batch["token_ids_2"],
                    batch["attention_mask_2"],
                    batch["labels"],
                    batch["sent_ids"],
                )

                b_ids1 = b_ids1.to(device)
                b_mask1 = b_mask1.to(device)
                b_ids2 = b_ids2.to(device)
                b_mask2 = b_mask2.to(device)
                # Present only when the dataset was built with pair_encoding=True
                # (cross-encoder). None keeps the bi-encoder path unchanged.
                b_tt1 = batch.get("token_type_ids_1")
                if b_tt1 is not None:
                    b_tt1 = b_tt1.to(device)

                logits = model.predict_paraphrase(b_ids1, b_mask1, b_ids2, b_mask2, b_tt1)
                y_hat = logits.sigmoid().round().flatten().cpu().numpy()
                b_labels = b_labels.flatten().cpu().numpy()

                quora_y_pred.extend(y_hat)
                quora_y_true.extend(b_labels)
                quora_sent_ids.extend(b_sent_ids)

        if _task_enabled(task, "qqp", active_tasks):
            quora_accuracy = np.mean(np.array(quora_y_pred) == np.array(quora_y_true))
        else:
            quora_accuracy = None

        sts_y_true = []
        sts_y_pred = []
        sts_sent_ids = []

        # Evaluate semantic textual similarity.
        if _task_enabled(task, "sts", active_tasks):
            for step, batch in enumerate(tqdm(sts_dataloader, desc="eval", disable=TQDM_DISABLE)):
                (b_ids1, b_mask1, b_ids2, b_mask2, b_labels, b_sent_ids) = (
                    batch["token_ids_1"],
                    batch["attention_mask_1"],
                    batch["token_ids_2"],
                    batch["attention_mask_2"],
                    batch["labels"],
                    batch["sent_ids"],
                )

                b_ids1 = b_ids1.to(device)
                b_mask1 = b_mask1.to(device)
                b_ids2 = b_ids2.to(device)
                b_mask2 = b_mask2.to(device)
                b_tt1 = batch.get("token_type_ids_1")
                if b_tt1 is not None:
                    b_tt1 = b_tt1.to(device)

                logits = model.predict_similarity(b_ids1, b_mask1, b_ids2, b_mask2, b_tt1)
                y_hat = logits.flatten().cpu().numpy()
                b_labels = b_labels.flatten().cpu().numpy()

                sts_y_pred.extend(y_hat)
                sts_y_true.extend(b_labels)
                sts_sent_ids.extend(b_sent_ids)

        if _task_enabled(task, "sts", active_tasks):
            sts_corr = _safe_pearson(sts_y_pred, sts_y_true)
        else:
            sts_corr = None

        sst_y_true = []
        sst_y_pred = []
        sst_sent_ids = []

        # Evaluate sentiment classification.
        if _task_enabled(task, "sst", active_tasks):
            for step, batch in enumerate(tqdm(sst_dataloader, desc="eval", disable=TQDM_DISABLE)):
                b_ids, b_mask, b_labels, b_sent_ids = (
                    batch["token_ids"],
                    batch["attention_mask"],
                    batch["labels"],
                    batch["sent_ids"],
                )

                b_ids = b_ids.to(device)
                b_mask = b_mask.to(device)

                logits = model.predict_sentiment(b_ids, b_mask)
                y_hat = logits.argmax(dim=-1).flatten().cpu().numpy()
                b_labels = b_labels.flatten().cpu().numpy()

                sst_y_pred.extend(y_hat)
                sst_y_true.extend(b_labels)
                sst_sent_ids.extend(b_sent_ids)

        if _task_enabled(task, "sst", active_tasks):
            sst_accuracy = np.mean(np.array(sst_y_pred) == np.array(sst_y_true))
        else:
            sst_accuracy = None

        etpc_y_true = []
        etpc_y_pred = []
        etpc_sent_ids = []

        # Evaluate paraphrase type detection.
        if _task_enabled(task, "etpc", active_tasks):
            for step, batch in enumerate(tqdm(etpc_dataloader, desc="eval", disable=TQDM_DISABLE)):
                (b_ids1, b_mask1, b_ids2, b_mask2, b_labels, b_sent_ids) = (
                    batch["token_ids_1"],
                    batch["attention_mask_1"],
                    batch["token_ids_2"],
                    batch["attention_mask_2"],
                    batch["labels"],
                    batch["sent_ids"],
                )

                b_ids1 = b_ids1.to(device)
                b_mask1 = b_mask1.to(device)
                b_ids2 = b_ids2.to(device)
                b_mask2 = b_mask2.to(device)

                logits = model.predict_paraphrase_types(b_ids1, b_mask1, b_ids2, b_mask2)
                y_hat = logits.sigmoid().round().cpu().numpy()
                b_labels = b_labels.cpu().numpy()

                etpc_y_pred.extend(y_hat)
                etpc_y_true.extend(b_labels)
                etpc_sent_ids.extend(b_sent_ids)

        if _task_enabled(task, "etpc", active_tasks):
            correct_pred = np.all(np.array(etpc_y_pred) == np.array(etpc_y_true), axis=1).astype(
                int
            )
            etpc_accuracy = np.mean(correct_pred)
            #etpc_y_pred = etpc_y_pred.tolist()
        else:
            etpc_accuracy = None

        if _task_enabled(task, "qqp", active_tasks):
            print(f"Paraphrase detection accuracy: {quora_accuracy:.3f}")
        if _task_enabled(task, "sst", active_tasks):
            print(f"Sentiment classification accuracy: {sst_accuracy:.3f}")
        if _task_enabled(task, "sts", active_tasks):
            print(f"Semantic Textual Similarity correlation: {sts_corr:.3f}")
        if _task_enabled(task, "etpc", active_tasks):
            print(f"Paraphrase Type detection accuracy: {etpc_accuracy:.3f}")

    model.train()  # switch back to train model

    return (
        quora_accuracy,
        quora_y_pred,
        quora_sent_ids,
        sst_accuracy,
        sst_y_pred,
        sst_sent_ids,
        sts_corr,
        sts_y_pred,
        sts_sent_ids,
        etpc_accuracy,
        etpc_y_pred,
        etpc_sent_ids,
    )


# Perform model evaluation in terms by averaging accuracies across tasks.
def model_eval_test_multitask(
    sst_dataloader, quora_dataloader, sts_dataloader, etpc_dataloader,
    model, device, task, active_tasks=None
):
    model.eval()  # switch to eval model, will turn off randomness like dropout

    with torch.no_grad():
        quora_y_pred = []
        quora_sent_ids = []
        # Evaluate paraphrase detection.
        if _task_enabled(task, "qqp", active_tasks):
            for step, batch in enumerate(tqdm(quora_dataloader, desc="eval", disable=TQDM_DISABLE)):
                (b_ids1, b_mask1, b_ids2, b_mask2, b_sent_ids) = (
                    batch["token_ids_1"],
                    batch["attention_mask_1"],
                    batch["token_ids_2"],
                    batch["attention_mask_2"],
                    batch["sent_ids"],
                )

                b_ids1 = b_ids1.to(device)
                b_mask1 = b_mask1.to(device)
                b_ids2 = b_ids2.to(device)
                b_mask2 = b_mask2.to(device)
                # Present only when the dataset was built with pair_encoding=True
                # (cross-encoder). None keeps the bi-encoder path unchanged.
                b_tt1 = batch.get("token_type_ids_1")
                if b_tt1 is not None:
                    b_tt1 = b_tt1.to(device)

                logits = model.predict_paraphrase(b_ids1, b_mask1, b_ids2, b_mask2, b_tt1)
                y_hat = logits.sigmoid().round().flatten().cpu().numpy()

                quora_y_pred.extend(y_hat)
                quora_sent_ids.extend(b_sent_ids)

        sts_y_pred = []
        sts_sent_ids = []

        # Evaluate semantic textual similarity.
        if _task_enabled(task, "sts", active_tasks):
            for step, batch in enumerate(tqdm(sts_dataloader, desc="eval", disable=TQDM_DISABLE)):
                (b_ids1, b_mask1, b_ids2, b_mask2, b_sent_ids) = (
                    batch["token_ids_1"],
                    batch["attention_mask_1"],
                    batch["token_ids_2"],
                    batch["attention_mask_2"],
                    batch["sent_ids"],
                )

                b_ids1 = b_ids1.to(device)
                b_mask1 = b_mask1.to(device)
                b_ids2 = b_ids2.to(device)
                b_mask2 = b_mask2.to(device)
                b_tt1 = batch.get("token_type_ids_1")
                if b_tt1 is not None:
                    b_tt1 = b_tt1.to(device)

                logits = model.predict_similarity(b_ids1, b_mask1, b_ids2, b_mask2, b_tt1)
                y_hat = logits.flatten().cpu().numpy()

                sts_y_pred.extend(y_hat)
                sts_sent_ids.extend(b_sent_ids)

        sst_y_pred = []
        sst_sent_ids = []

        # Evaluate sentiment classification.
        if _task_enabled(task, "sst", active_tasks):
            for step, batch in enumerate(tqdm(sst_dataloader, desc="eval", disable=TQDM_DISABLE)):
                b_ids, b_mask, b_sent_ids = (
                    batch["token_ids"],
                    batch["attention_mask"],
                    batch["sent_ids"],
                )

                b_ids = b_ids.to(device)
                b_mask = b_mask.to(device)

                logits = model.predict_sentiment(b_ids, b_mask)
                y_hat = logits.argmax(dim=-1).flatten().cpu().numpy()

                sst_y_pred.extend(y_hat)
                sst_sent_ids.extend(b_sent_ids)

        etpc_y_pred = []
        etpc_sent_ids = []
        if _task_enabled(task, "etpc", active_tasks):
            for step, batch in enumerate(tqdm(etpc_dataloader, desc="eval", disable=TQDM_DISABLE)):
                (b_ids1, b_mask1, b_ids2, b_mask2, b_sent_ids) = (
                    batch["token_ids_1"],
                    batch["attention_mask_1"],
                    batch["token_ids_2"],
                    batch["attention_mask_2"],
                    batch["sent_ids"],
                )

                b_ids1 = b_ids1.to(device)
                b_mask1 = b_mask1.to(device)
                b_ids2 = b_ids2.to(device)
                b_mask2 = b_mask2.to(device)

                logits = model.predict_paraphrase_types(b_ids1, b_mask1, b_ids2, b_mask2)
                y_hat = logits.sigmoid().round().cpu().numpy().astype(int).tolist()

                etpc_y_pred.extend(y_hat)
                etpc_sent_ids.extend(b_sent_ids)

        return (
            quora_y_pred,
            quora_sent_ids,
            sst_y_pred,
            sst_sent_ids,
            sts_y_pred,
            sts_sent_ids,
            etpc_y_pred,
            etpc_sent_ids,
        )


def test_model_multitask(args, model, device):
    sst_test_data, _, quora_test_data, sts_test_data, etpc_test_data = load_multitask_data(
        args.sst_test, args.quora_test, args.sts_test, args.etpc_test, split="test"
    )

    sst_dev_data, _, quora_dev_data, sts_dev_data, etpc_dev_data = load_multitask_data(
        args.sst_dev, args.quora_dev, args.sts_dev, args.etpc_dev, split="dev"
    )

    sst_test_data = SentenceClassificationTestDataset(sst_test_data, args)
    sst_dev_data = SentenceClassificationDataset(sst_dev_data, args)

    sst_test_dataloader = DataLoader(
        sst_test_data, shuffle=True, batch_size=args.batch_size, collate_fn=sst_test_data.collate_fn
    )
    sst_dev_dataloader = DataLoader(
        sst_dev_data, shuffle=False, batch_size=args.batch_size, collate_fn=sst_dev_data.collate_fn
    )

    # Mirror the training-time encoding so the cross-encoder sees joint inputs.
    _pair_enc = getattr(args, "para_mode", "bi") == "cross"
    _max_len = getattr(args, "max_length", 128)
    quora_test_data = SentencePairTestDataset(
        quora_test_data, args, pair_encoding=_pair_enc, max_length=_max_len
    )
    quora_dev_data = SentencePairDataset(
        quora_dev_data, args, pair_encoding=_pair_enc, max_length=_max_len
    )

    quora_test_dataloader = DataLoader(
        quora_test_data,
        shuffle=True,
        batch_size=args.batch_size,
        collate_fn=quora_test_data.collate_fn,
    )
    quora_dev_dataloader = DataLoader(
        quora_dev_data,
        shuffle=False,
        batch_size=args.batch_size,
        collate_fn=quora_dev_data.collate_fn,
    )

    _sts_pair_enc = getattr(args, "sts_mode", "cross") == "cross"
    sts_test_data = SentencePairTestDataset(
        sts_test_data,
        args,
        pair_encoding=_sts_pair_enc,
        max_length=_max_len,
    )
    sts_dev_data = SentencePairDataset(
        sts_dev_data,
        args,
        isRegression=True,
        pair_encoding=_sts_pair_enc,
        max_length=_max_len,
    )

    sts_test_dataloader = DataLoader(
        sts_test_data, shuffle=True, batch_size=args.batch_size, collate_fn=sts_test_data.collate_fn
    )
    sts_dev_dataloader = DataLoader(
        sts_dev_data, shuffle=False, batch_size=args.batch_size, collate_fn=sts_dev_data.collate_fn
    )

    etpc_test_data = SentencePairTestDataset(etpc_test_data, args)
    etpc_dev_data = SentencePairDataset(etpc_dev_data, args)

    etpc_test_dataloader = DataLoader(
        etpc_test_data,
        shuffle=True,
        batch_size=args.batch_size,
        collate_fn=etpc_test_data.collate_fn,
    )
    etpc_dev_dataloader = DataLoader(
        etpc_dev_data,
        shuffle=False,
        batch_size=args.batch_size,
        collate_fn=etpc_dev_data.collate_fn,
    )

    task = args.task
    if task == "multitask":
        active_tasks = tuple(
            item.strip() for item in getattr(args, "mt_tasks", "sst,qqp,sts").split(",")
            if item.strip()
        )
    else:
        active_tasks = (task,)

    (
        dev_quora_accuracy,
        dev_quora_y_pred,
        dev_quora_sent_ids,
        dev_sst_accuracy,
        dev_sst_y_pred,
        dev_sst_sent_ids,
        dev_sts_corr,
        dev_sts_y_pred,
        dev_sts_sent_ids,
        dev_etpc_accuracy,
        dev_etpc_y_pred,
        dev_etpc_sent_ids,
    ) = model_eval_multitask(
        sst_dev_dataloader,
        quora_dev_dataloader,
        sts_dev_dataloader,
        etpc_dev_dataloader,
        model,
        device,
        task,
        active_tasks=active_tasks,
    )

    (
        test_quora_y_pred,
        test_quora_sent_ids,
        test_sst_y_pred,
        test_sst_sent_ids,
        test_sts_y_pred,
        test_sts_sent_ids,
        test_etpc_y_pred,
        test_etpc_sent_ids,
    ) = model_eval_test_multitask(
        sst_test_dataloader,
        quora_test_dataloader,
        sts_test_dataloader,
        etpc_test_dataloader,
        model,
        device,
        task,
        active_tasks=active_tasks,
    )

    if _task_enabled(task, "sst", active_tasks):
        _ensure_parent(args.sst_dev_out)
        _ensure_parent(args.sst_test_out)
        with open(args.sst_dev_out, "w+") as f:
            print(f"dev sentiment acc :: {dev_sst_accuracy :.3f}")
            f.write("id,Predicted_Sentiment\n")
            for p, s in zip(dev_sst_sent_ids, dev_sst_y_pred):
                f.write(f"{p}\t{s}\n")

        with open(args.sst_test_out, "w+") as f:
            f.write("id,Predicted_Sentiment\n")
            for p, s in zip(test_sst_sent_ids, test_sst_y_pred):
                f.write(f"{p}\t{s}\n")

    if _task_enabled(task, "qqp", active_tasks):
        _ensure_parent(args.quora_dev_out)
        _ensure_parent(args.quora_test_out)
        with open(args.quora_dev_out, "w+") as f:
            print(f"dev paraphrase acc :: {dev_quora_accuracy :.3f}")
            f.write("id,Predicted_Is_Paraphrase\n")
            for p, s in zip(dev_quora_sent_ids, dev_quora_y_pred):
                f.write(f"{p}\t{s}\n")

        with open(args.quora_test_out, "w+") as f:
            f.write("id,Predicted_Is_Paraphrase\n")
            for p, s in zip(test_quora_sent_ids, test_quora_y_pred):
                f.write(f"{p}\t{s}\n")

    if _task_enabled(task, "sts", active_tasks):
        _ensure_parent(args.sts_dev_out)
        _ensure_parent(args.sts_test_out)
        with open(args.sts_dev_out, "w+") as f:
            print(f"dev sts corr :: {dev_sts_corr :.3f}")
            f.write("id,Predicted_Similarity\n")
            for p, s in zip(dev_sts_sent_ids, dev_sts_y_pred):
                f.write(f"{p}\t{float(np.clip(s, 0.0, 5.0))}\n")

        with open(args.sts_test_out, "w+") as f:
            f.write("id,Predicted_Similarity\n")
            for p, s in zip(test_sts_sent_ids, test_sts_y_pred):
                f.write(f"{p}\t{float(np.clip(s, 0.0, 5.0))}\n")

    if _task_enabled(task, "etpc", active_tasks):
        _ensure_parent(args.etpc_dev_out)
        _ensure_parent(args.etpc_test_out)
        with open(args.etpc_dev_out, "w+") as f:
            print(f"dev etpc acc :: {dev_etpc_accuracy :.3f}")
            f.write("id,Predicted_Paraphrase_Types\n")
            for p, s in zip(dev_etpc_sent_ids, dev_etpc_y_pred):
                f.write(f"{p}\t{s}\n")

        with open(args.etpc_test_out, "w+") as f:
            f.write("id,Predicted_Paraphrase_Types\n")
            for p, s in zip(test_etpc_sent_ids, test_etpc_y_pred):
                f.write(f"{p}\t{s}\n")
