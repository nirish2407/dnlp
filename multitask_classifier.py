import argparse
import os
from pprint import pformat
import random
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from bert import BertModel
from datasets import (
    SentenceClassificationDataset,
    SentencePairDataset,
    load_multitask_data,
)
from evaluation import model_eval_multitask, test_model_multitask
from optimizer import AdamW

# Allow disabling tqdm progress bars via environment variable (useful on cluster)
TQDM_DISABLE = False


# Fix the random seed for reproducibility
def seed_everything(seed=11711):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


BERT_HIDDEN_SIZE = 768
N_SENTIMENT_CLASSES = 5
N_PARAPHRASE_TYPES = 26

# ETPC uses labels 1..31, but these five IDs are not used for detection.
ETPC_UNUSED_TYPES = {12, 19, 20, 23, 27}
ETPC_ACTIVE_TYPES = [i for i in range(1, 32) if i not in ETPC_UNUSED_TYPES]
ETPC_TYPE_TO_INDEX = {label: idx for idx, label in enumerate(ETPC_ACTIVE_TYPES)}

def etpc_labels_to_binary(labels):
    """Convert ETPC paraphrase-type labels to a 26-dimensional multi-hot vector."""
    if labels is None:
        return [0.0] * N_PARAPHRASE_TYPES

    # load_multitask_data may return labels as a list, number, or a string.
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().tolist()

    if isinstance(labels, str):
        labels = [int(x) for x in re.findall(r"\d+", labels)]
    elif isinstance(labels, (int, np.integer)):
        labels = [int(labels)]
    elif isinstance(labels, (float, np.floating)):
        labels = [int(labels)]
    else:
        labels = list(labels)

    # If it is already a 26-dimensional binary vector, keep it.
    if len(labels) == N_PARAPHRASE_TYPES and all(float(x) in (0.0, 1.0) for x in labels):
        return [float(x) for x in labels]

    binary = [0.0] * N_PARAPHRASE_TYPES
    for label in labels:
        label = int(label)
        if label in ETPC_TYPE_TO_INDEX:
            binary[ETPC_TYPE_TO_INDEX[label]] = 1.0
    return binary

def binarize_etpc_dataset(dataset):
    """Replace the label field (index 2) of each ETPC example by a 26-way multi-hot label."""
    converted = []
    for example in dataset:
        example = list(example)
        if len(example) < 3:
            raise ValueError(f"Unexpected ETPC example format: {example}")
        example[2] = etpc_labels_to_binary(example[2])
        converted.append(tuple(example))
    return converted

class MultitaskBERT(nn.Module):
    """
    This module should use BERT for these tasks:

    - Sentiment classification (predict_sentiment)
    - Paraphrase detection (predict_paraphrase)
    - Semantic Textual Similarity (predict_similarity)
    (- Paraphrase type detection (predict_paraphrase_types))
    """

    def __init__(self, config):
        super(MultitaskBERT, self).__init__()

        # Load pre-trained BERT model
        self.bert = BertModel.from_pretrained(
            "bert-base-uncased", local_files_only=config.local_files_only
        )

        # Freeze BERT parameters for pretraining, unfreeze for finetuning
        for param in self.bert.parameters():
            if config.option == "pretrain":
                param.requires_grad = False
            elif config.option == "finetune":
                param.requires_grad = True

        # QQP — binary paraphrase classifier on concatenated embeddings
        self.paraphrase_classifier = nn.Linear(BERT_HIDDEN_SIZE * 2, 1)
        # Shared dropout layer used across tasks
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        # SST — 5-class sentiment classifier on top of [CLS] token (768-dim)
        self.sentiment_classifier = nn.Linear(BERT_HIDDEN_SIZE, N_SENTIMENT_CLASSES)

        # The ETPC task compares two BERT sentence representations.  Besides the
        # two embeddings, |h1-h2| and h1*h2 provide simple interaction features.
        self.paraphrase_type_classifier = nn.Sequential(
            nn.Linear(4 * config.hidden_size, 1024),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(1024, N_PARAPHRASE_TYPES)
        )

    def forward(self, input_ids, attention_mask):
        """Takes a batch of sentences and produces embeddings for them."""
        # Returns pooler_output (CLS token representation) directly as a tensor
        outputs = self.bert(input_ids, attention_mask)
        return outputs["pooler_output"]   # shape: (batch_size, 768)

    def predict_sentiment(self, input_ids, attention_mask):
        """
        Given a batch of sentences, outputs logits for classifying sentiment.
        There are 5 sentiment classes:
        (0 - negative, 1- somewhat negative, 2- neutral, 3- somewhat positive, 4- positive)
        Thus, your output should contain 5 logits for each sentence.
        Dataset: SST
        """
        # Encode sentence and apply dropout before classification
        pooled = self.forward(input_ids, attention_mask)   # (batch, 768)
        pooled = self.dropout(pooled)
        logits = self.sentiment_classifier(pooled)         # (batch, 5)
        return logits

    def predict_paraphrase(self, input_ids_1, attention_mask_1, input_ids_2, attention_mask_2):
        """
        Given a batch of pairs of sentences, outputs a single logit for predicting whether they are paraphrases.
        Note that your output should be unnormalized (a logit); it will be passed to the sigmoid function
        during evaluation, and handled as a logit by the appropriate loss function.
        Dataset: Quora
        """
        # Encode both sentences independently, apply dropout, concatenate and classify
        emb1 = self.dropout(self.forward(input_ids_1, attention_mask_1))
        emb2 = self.dropout(self.forward(input_ids_2, attention_mask_2))
        combined = torch.cat([emb1, emb2], dim=-1)
        return self.paraphrase_classifier(combined)

    def predict_similarity(self, input_ids_1, attention_mask_1, input_ids_2, attention_mask_2):
        """
        Given a batch of pairs of sentences, outputs a single logit corresponding to how similar they are.
        Since the similarity label is a number in the interval [0,5], your output should be normalized to the interval [0,5];
        it will be handled as a logit by the appropriate loss function.
        Dataset: STS
        """
        # Encode both sentences through BERT — forward() returns pooler_output directly
        pool1 = self.forward(input_ids_1, attention_mask_1)
        pool2 = self.forward(input_ids_2, attention_mask_2)

        # Compute cosine similarity between sentence embeddings.
        # More principled than a linear layer for similarity tasks
        # as it directly measures the angular distance between vectors.
        cos_sim = F.cosine_similarity(pool1, pool2, dim=-1)

        # Scale output from (-1, 1) to (0, 5) to match the STS label range
        return (cos_sim + 1) * 2.5

    def predict_paraphrase_types(
        self, input_ids_1, attention_mask_1, input_ids_2, attention_mask_2
    ):
        """
        Given a batch of pairs of sentences, outputs logits for detecting the paraphrase types.
        There are 26 different types of paraphrases.
        Thus, your output should contain 26 unnormalized logits for each sentence. It will be passed to the sigmoid function
        during evaluation, and handled as a logit by the appropriate loss function.
        Dataset: ETPC
        """

        h1 = self.forward(input_ids_1, attention_mask_1)
        h2 = self.forward(input_ids_2, attention_mask_2)

        pair_embedding = torch.cat(
            [h1, h2, torch.abs(h1 - h2), h1 * h2], dim=-1
        )

        pair_embedding = self.dropout(pair_embedding)

        return self.paraphrase_type_classifier(pair_embedding)

def save_model(model, optimizer, args, config, filepath):
    save_info = {
        "model": model.state_dict(),
        "optim": optimizer.state_dict(),
        "args": args,
        "model_config": config,
        "system_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.random.get_rng_state(),
    }

    torch.save(save_info, filepath)
    print(f"Saving the model to {filepath}.")


def train_multitask(args):
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    # Load all datasets (train and dev splits)
    sst_train_data, _, quora_train_data, sts_train_data, etpc_train_data = load_multitask_data(
        args.sst_train, args.quora_train, args.sts_train, args.etpc_train, split="train"
    )
    sst_dev_data, _, quora_dev_data, sts_dev_data, etpc_dev_data = load_multitask_data(
        args.sst_dev, args.quora_dev, args.sts_dev, args.etpc_dev, split="train"
    )

    # Initialize all dataloaders as None — only relevant ones will be set below
    sst_train_dataloader = None
    sst_dev_dataloader = None
    quora_train_dataloader = None
    quora_dev_dataloader = None
    sts_train_dataloader = None
    sts_dev_dataloader = None
    etpc_train_dataloader = None
    etpc_dev_dataloader = None

    # SST dataset — sentiment classification
    if args.task == "sst" or args.task == "multitask":
        sst_train_data = SentenceClassificationDataset(sst_train_data, args)
        sst_dev_data = SentenceClassificationDataset(sst_dev_data, args)

        sst_train_dataloader = DataLoader(
            sst_train_data,
            shuffle=True,
            batch_size=args.batch_size,
            collate_fn=sst_train_data.collate_fn,
        )
        sst_dev_dataloader = DataLoader(
            sst_dev_data,
            shuffle=False,
            batch_size=args.batch_size,
            collate_fn=sst_dev_data.collate_fn,
        )

    # STS dataset — semantic textual similarity (regression task)
    if args.task == "sts" or args.task == "multitask":
        # isRegression=True ensures labels are treated as floats not class indices
        sts_train_data = SentencePairDataset(sts_train_data, args, isRegression=True)
        sts_dev_data = SentencePairDataset(sts_dev_data, args, isRegression=True)

        sts_train_dataloader = DataLoader(
            sts_train_data,
            shuffle=True,
            batch_size=args.batch_size,
            collate_fn=sts_train_data.collate_fn,
        )
        sts_dev_dataloader = DataLoader(
            sts_dev_data,
            shuffle=False,
            batch_size=args.batch_size,
            collate_fn=sts_dev_data.collate_fn,
        )
        print(
            f"STS train batches per epoch: {len(sts_train_dataloader)}; dev batches: {len(sts_dev_dataloader)}",
            flush=True,
        )

    # QQP dataset — paraphrase detection (implemented by teammate)
    if args.task == "qqp" or args.task == "multitask":
        quora_train_data = SentencePairDataset(quora_train_data, args)
        quora_dev_data = SentencePairDataset(quora_dev_data, args)
        quora_train_dataloader = DataLoader(
            quora_train_data, shuffle=True, batch_size=args.batch_size,
            collate_fn=quora_train_data.collate_fn,
        )
        quora_dev_dataloader = DataLoader(
            quora_dev_data, shuffle=False, batch_size=args.batch_size,
            collate_fn=quora_dev_data.collate_fn,
        )

    if args.task == "etpc" or args.task == "multitask":
        etpc_train_data = binarize_etpc_dataset(etpc_train_data)
        etpc_dev_data = binarize_etpc_dataset(etpc_dev_data)

        etpc_train_data = SentencePairDataset(etpc_train_data, args)
        etpc_dev_data = SentencePairDataset(etpc_dev_data, args)

        etpc_train_dataloader = DataLoader(
            etpc_train_data,
            shuffle=True,
            batch_size=args.batch_size,
            collate_fn=etpc_train_data.collate_fn,
        )
        etpc_dev_dataloader = DataLoader(
            etpc_dev_data,
            shuffle=False,
            batch_size=args.batch_size,
            collate_fn=etpc_dev_data.collate_fn,
        )

    # Model config
    config = {
        "hidden_dropout_prob": args.hidden_dropout_prob,
        "hidden_size": BERT_HIDDEN_SIZE,
        "data_dir": ".",
        "option": args.option,
        "local_files_only": args.local_files_only,
    }

    config = SimpleNamespace(**config)

    separator = "-" * 30
    print(separator, flush=True)
    print("    BERT Model Configuration", flush=True)
    print(separator, flush=True)
    print(
        pformat({k: v for k, v in vars(args).items() if "csv" not in str(v)}),
        flush=True,
    )
    print(separator, flush=True)
    print(f"Using device: {device}", flush=True)
    print(f"Training task: {args.task}", flush=True)

    model = MultitaskBERT(config)
    model = model.to(device)

    lr = args.lr
    optimizer = AdamW(model.parameters(), lr=lr)
    best_dev_acc = float("-inf")

    print(f"Starting training for {args.epochs} epoch(s)...", flush=True)

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        num_batches = 0

        # SST training — cross entropy loss for 5-class sentiment classification
        if args.task == "sst" or args.task == "multitask":
            for batch in tqdm(
                sst_train_dataloader, desc=f"train-{epoch+1:02}", disable=TQDM_DISABLE
            ):
                b_ids, b_mask, b_labels = (
                    batch["token_ids"],
                    batch["attention_mask"],
                    batch["labels"],
                )

                b_ids = b_ids.to(device)
                b_mask = b_mask.to(device)
                b_labels = b_labels.to(device)

                optimizer.zero_grad()
                logits = model.predict_sentiment(b_ids, b_mask)
                loss = F.cross_entropy(logits, b_labels.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += loss.item()
                num_batches += 1

        # STS training — MSE loss for regression (predicting similarity score 0-5)
        if args.task == "sts" or args.task == "multitask":
            for batch in tqdm(
                sts_train_dataloader, desc=f"train-{epoch+1:02}", disable=TQDM_DISABLE
            ):
                b_ids_1 = batch["token_ids_1"].to(device)
                b_mask_1 = batch["attention_mask_1"].to(device)
                b_ids_2 = batch["token_ids_2"].to(device)
                b_mask_2 = batch["attention_mask_2"].to(device)
                b_labels = batch["labels"].float().to(device)

                optimizer.zero_grad()
                logits = model.predict_similarity(
                    b_ids_1, b_mask_1, b_ids_2, b_mask_2
                )
                # MSE loss since STS is a regression task
                loss = F.mse_loss(logits, b_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += loss.item()
                num_batches += 1

        # QQP training — binary cross entropy loss for paraphrase detection
        if args.task == "qqp" or args.task == "multitask":
            for batch in tqdm(quora_train_dataloader, desc=f"train-{epoch+1:02}", disable=TQDM_DISABLE):
                b_ids1, b_mask1, b_ids2, b_mask2, b_labels = (
                    batch["token_ids_1"].to(device),
                    batch["attention_mask_1"].to(device),
                    batch["token_ids_2"].to(device),
                    batch["attention_mask_2"].to(device),
                    batch["labels"].to(device),
                )
                optimizer.zero_grad()
                logits = model.predict_paraphrase(b_ids1, b_mask1, b_ids2, b_mask2)
                loss = F.binary_cross_entropy_with_logits(
                    logits.squeeze(), b_labels.float().squeeze()
                )
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                num_batches += 1

        if args.task == "etpc" or args.task == "multitask":
            # Trains the model on the etpc dataset

            # ETPC is multi-label classification: one sentence pair can have
            # several paraphrase types at the same time.
            for batch in tqdm(etpc_train_dataloader, desc=f"train-etpc-{epoch+1:02}", disable=TQDM_DISABLE,):

                b_ids_1 = batch["token_ids_1"].to(device)
                b_mask_1 = batch["attention_mask_1"].to(device)
                b_ids_2 = batch["token_ids_2"].to(device)
                b_mask_2 = batch["attention_mask_2"].to(device)
                b_labels = batch["labels"].to(device).float()

                optimizer.zero_grad()

                logits = model.predict_paraphrase_types(
                    b_ids_1, b_mask_1, b_ids_2, b_mask_2
                )

                loss = F.binary_cross_entropy_with_logits(logits, b_labels)

                loss.backward()

                optimizer.step()

                train_loss += loss.item()

                num_batches += 1

        train_loss = train_loss / num_batches

        # Evaluate on train and dev sets after each epoch
        quora_train_acc, _, _, sst_train_acc, _, _, sts_train_corr, _, _, etpc_train_acc, _, _ = (
            model_eval_multitask(
                sst_train_dataloader,
                quora_train_dataloader,
                sts_train_dataloader,
                etpc_train_dataloader,
                model=model,
                device=device,
                task=args.task,
            )
        )

        quora_dev_acc, _, _, sst_dev_acc, _, _, sts_dev_corr, _, _, etpc_dev_acc, _, _ = (
            model_eval_multitask(
                sst_dev_dataloader,
                quora_dev_dataloader,
                sts_dev_dataloader,
                etpc_dev_dataloader,
                model=model,
                device=device,
                task=args.task,
            )
        )

        # Select the relevant metric for the current task
        train_acc, dev_acc = {
            "sst": (sst_train_acc, sst_dev_acc),
            "sts": (sts_train_corr, sts_dev_corr),
            "qqp": (quora_train_acc, quora_dev_acc),
            "etpc": (etpc_train_acc, etpc_dev_acc),
            "multitask": (0, 0),  # TODO
        }[args.task]

        print(
            f"Epoch {epoch+1:02} ({args.task}): train loss :: {train_loss:.3f}, train :: {train_acc:.3f}, dev :: {dev_acc:.3f}",
            flush=True,
        )

        # Save model checkpoint if dev performance improved
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            save_model(model, optimizer, args, config, args.filepath)


def test_model(args):
    with torch.no_grad():
        device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
        saved = torch.load(args.filepath)
        config = saved["model_config"]

        model = MultitaskBERT(config)
        model.load_state_dict(saved["model"])
        model = model.to(device)
        print(f"Loaded model to test from {args.filepath}")

        return test_model_multitask(args, model, device)


def get_args():
    parser = argparse.ArgumentParser()

    # Training task
    parser.add_argument(
        "--task",
        type=str,
        help='choose between "sst","sts","qqp","etpc","multitask" to train for different tasks ',
        choices=("sst", "sts", "qqp", "etpc", "multitask"),
        default="sst",
    )

    # Model configuration
    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--option",
        type=str,
        help="pretrain: the BERT parameters are frozen; finetune: BERT parameters are updated",
        choices=("pretrain", "finetune"),
        default="pretrain",
    )
    parser.add_argument("--use_gpu", action="store_true")

    args, _ = parser.parse_known_args()

    # Dataset paths
    parser.add_argument("--sst_train", type=str, default="data/sst-sentiment-train.csv")
    parser.add_argument("--sst_dev", type=str, default="data/sst-sentiment-dev.csv")
    parser.add_argument("--sst_test", type=str, default="data/sst-sentiment-test-student.csv")

    parser.add_argument("--quora_train", type=str, default="data/quora-paraphrase-train.csv")
    parser.add_argument("--quora_dev", type=str, default="data/quora-paraphrase-dev.csv")
    parser.add_argument("--quora_test", type=str, default="data/quora-paraphrase-test-student.csv")

    parser.add_argument("--sts_train", type=str, default="data/sts-similarity-train.csv")
    parser.add_argument("--sts_dev", type=str, default="data/sts-similarity-dev.csv")
    parser.add_argument("--sts_test", type=str, default="data/sts-similarity-test-student.csv")

    parser.add_argument("--etpc_train", type=str, default="data/etpc-paraphrase-minBert-split-train.csv")
    parser.add_argument("--etpc_dev", type=str, default="data/etpc-paraphrase-minBert-split-dev.csv")
    parser.add_argument(
        "--etpc_test", type=str, default="data/etpc-paraphrase-detection-test-student.csv"
    )

    # Output paths for predictions
    parser.add_argument(
        "--sst_dev_out",
        type=str,
        default=(
            "predictions/bert/sst-sentiment-dev-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/sst-sentiment-dev-output.csv"
        ),
    )
    parser.add_argument(
        "--sst_test_out",
        type=str,
        default=(
            "predictions/bert/sst-sentiment-test-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/sst-sentiment-test-output.csv"
        ),
    )

    parser.add_argument(
        "--quora_dev_out",
        type=str,
        default=(
            "predictions/bert/quora-paraphrase-dev-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/quora-paraphrase-dev-output.csv"
        ),
    )
    parser.add_argument(
        "--quora_test_out",
        type=str,
        default=(
            "predictions/bert/quora-paraphrase-test-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/quora-paraphrase-test-output.csv"
        ),
    )

    parser.add_argument(
        "--sts_dev_out",
        type=str,
        default=(
            "predictions/bert/sts-similarity-dev-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/sts-similarity-dev-output.csv"
        ),
    )
    parser.add_argument(
        "--sts_test_out",
        type=str,
        default=(
            "predictions/bert/sts-similarity-test-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/sts-similarity-test-output.csv"
        ),
    )

    parser.add_argument(
        "--etpc_dev_out",
        type=str,
        default=(
            "predictions/bert/etpc-paraphrase-detection-dev-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/etpc-paraphrase-detection-dev-output.csv"
        ),
    )
    parser.add_argument(
        "--etpc_test_out",
        type=str,
        default=(
            "predictions/bert/etpc-paraphrase-detection-test-output.csv"
            if not args.task == "multitask"
            else "predictions/bert/multitask/etpc-paraphrase-detection-test-output.csv"
        ),
    )

    # Hyperparameters
    parser.add_argument("--batch_size", help="sst: 64 can fit a 12GB GPU", type=int, default=64)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.3)
    parser.add_argument(
        "--lr",
        type=float,
        help="learning rate, default lr for 'pretrain': 1e-3, 'finetune': 1e-5",
        default=1e-3 if args.option == "pretrain" else 1e-5,
    )
    parser.add_argument("--local_files_only", action="store_true")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    # Filepath for saving the best model checkpoint
    args.filepath = f"models/{args.option}-{args.epochs}-{args.lr}-{args.task}.pt"

    # Create output directories if they don't exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("predictions/bert", exist_ok=True)
    os.makedirs("predictions/bert/multitask", exist_ok=True)

    seed_everything(args.seed)
    train_multitask(args)
    test_model(args)