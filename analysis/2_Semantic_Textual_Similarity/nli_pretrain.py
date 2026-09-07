#!/usr/bin/env python3

"""
NLI pretraining stage, bi-encoder.

Encodes the two sentences INDEPENDENTLY (no [SEP]-joining), mean-pools each,
then classifies [u, v, |u-v|] into entailment/neutral/contradiction. A
cross-encoder would score higher on NLI itself but produces no reusable
sentence embedding, and the whole point here is the encoder: afterwards the
bert.* weights get fine-tuned on STS-B, and the analysis scripts need
independently-encoded sentences to do cosine/probes at all.

The [u, v, |u-v|] readout is the same feature form residualized_probe_analysis.py
uses for its probes, which is convenient but not load-bearing.

NAMING WARNING. "nli_dev" throughout means SNLI dev + MultiNLI dev_matched, and
it is used ONLY to monitor this stage and pick its best checkpoint. It is NOT
STS dev. STS dev is data/sts-similarity-dev.csv and is never read by this
script -- grep this file for "sts" and you'll find nothing, which is the point.

Checkpoint format is deliberately the same shape multitask_classifier.py's
save_model writes, so pooling_geometry_analysis.py's load_bert_for_tag() can
consume it unmodified later: saved["model_config"] (needs .local_files_only)
and saved["model"] with bert.* prefixed keys, which that function filters and
loads with a STRICT load_state_dict.
"""

# Lives in analysis/2_Semantic_Textual_Similarity/, but bert.py / multitask_classifier.py / optimizer.py
# / tokenizer.py stay at the repo root. Puts the root on sys.path regardless
# of the caller's cwd, so `python analysis/2_Semantic_Textual_Similarity/nli_pretrain.py` from the repo
# root (the convention every scripts/2_Semantic_Textual_Similarity/ job uses) resolves them.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import csv
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from bert import BertModel
from multitask_classifier import masked_mean_pool
from optimizer import AdamW
from preprocess_nli import LABEL_MAP
from tokenizer import BertTokenizer

BERT_HIDDEN_SIZE = 768
NUM_NLI_CLASSES = len(LABEL_MAP)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NLIDataset(Dataset):
    def __init__(self, filepath):
        self.rows = []
        with open(filepath, "r", encoding="utf-8") as fp:
            for record in csv.DictReader(fp):
                self.rows.append(
                    (record["sentence1"], record["sentence2"], int(record["label"]))
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class NLICollator:
    """
    Tokenizes the two sides separately -- that's what makes this a bi-encoder.

    A class rather than a closure on purpose: with num_workers > 0 the DataLoader
    pickles collate_fn to send it to the worker processes, and a nested function
    isn't picklable ("Can't pickle local object"). This crashes at the first
    batch, so it has to be a module-level callable.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        sent1 = [b[0] for b in batch]
        sent2 = [b[1] for b in batch]
        labels = torch.LongTensor([b[2] for b in batch])
        enc1 = self.tokenizer(sent1, return_tensors="pt", padding=True, truncation=True)
        enc2 = self.tokenizer(sent2, return_tensors="pt", padding=True, truncation=True)
        return {
            "token_ids_1": torch.LongTensor(enc1["input_ids"]),
            "attention_mask_1": torch.LongTensor(enc1["attention_mask"]),
            "token_ids_2": torch.LongTensor(enc2["input_ids"]),
            "attention_mask_2": torch.LongTensor(enc2["attention_mask"]),
            "labels": labels,
        }


class NLIBiEncoder(nn.Module):
    def __init__(self, local_files_only=False, classifier_dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(
            "bert-base-uncased", local_files_only=local_files_only
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(BERT_HIDDEN_SIZE * 3, NUM_NLI_CLASSES)

    def encode(self, input_ids, attention_mask):
        out = self.bert(input_ids, attention_mask)
        return masked_mean_pool(out["last_hidden_state"], attention_mask)

    def forward(self, ids1, mask1, ids2, mask2):
        u = self.encode(ids1, mask1)
        v = self.encode(ids2, mask2)
        features = torch.cat([u, v, torch.abs(u - v)], dim=-1)
        return self.classifier(self.dropout(features))


@torch.no_grad()
def evaluate_nli(model, dataloader, device, desc="nli-dev"):
    """Accuracy on the NLI monitoring set. Not STS anything."""
    model.eval()
    correct = total = 0
    for batch in tqdm(dataloader, desc=desc):
        logits = model(
            batch["token_ids_1"].to(device), batch["attention_mask_1"].to(device),
            batch["token_ids_2"].to(device), batch["attention_mask_2"].to(device),
        )
        preds = logits.argmax(dim=-1).cpu()
        correct += (preds == batch["labels"]).sum().item()
        total += len(preds)
    model.train()
    return correct / max(1, total)


def save_checkpoint(model, optimizer, args, filepath):
    """
    Mirrors multitask_classifier.save_model's structure. model_config is a
    SimpleNamespace with the same fields MultitaskBERT builds, so anything
    reading model_config.local_files_only (load_bert_for_tag, apply_centering)
    works against this file unchanged.
    """
    config = SimpleNamespace(
        hidden_dropout_prob=args.classifier_dropout,
        hidden_size=BERT_HIDDEN_SIZE,
        data_dir=".",
        option="finetune",
        local_files_only=args.local_files_only,
        bert_dropout=None,
        freeze_bert_layers=0,
        readout_layer=None,
    )
    torch.save(
        {
            "model": model.state_dict(),   # bert.* + classifier.* + dropout has no params
            "optim": optimizer.state_dict(),
            "args": args,
            "model_config": config,
            "system_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.random.get_rng_state(),
        },
        filepath,
    )
    print(f"saved checkpoint -> {filepath}", flush=True)


def main():
    args = get_args()
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    seed_everything(args.seed)
    os.makedirs("models", exist_ok=True)

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    collate = NLICollator(tokenizer)

    train_data = NLIDataset(args.nli_train)
    nli_dev_data = NLIDataset(args.nli_dev)
    print(f"NLI train pairs: {len(train_data):,}")
    print(f"NLI dev pairs (monitoring only, NOT STS dev): {len(nli_dev_data):,}")

    train_loader = DataLoader(
        train_data, shuffle=True, batch_size=args.batch_size, collate_fn=collate,
        num_workers=args.num_workers,
    )
    nli_dev_loader = DataLoader(
        nli_dev_data, shuffle=False, batch_size=args.batch_size, collate_fn=collate,
        num_workers=args.num_workers,
    )

    model = NLIBiEncoder(args.local_files_only, args.classifier_dropout).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"steps per epoch: {len(train_loader):,}", flush=True)
    best_nli_dev_acc = -1.0
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        seen = 0
        for batch in tqdm(train_loader, desc=f"nli-train-{epoch + 1:02}"):
            optimizer.zero_grad()
            logits = model(
                batch["token_ids_1"].to(device), batch["attention_mask_1"].to(device),
                batch["token_ids_2"].to(device), batch["attention_mask_2"].to(device),
            )
            loss = F.cross_entropy(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += loss.item()
            seen += 1

        nli_dev_acc = evaluate_nli(model, nli_dev_loader, device)
        print(
            f"epoch {epoch + 1:02}: train loss {running / max(1, seen):.4f}, "
            f"NLI-dev acc {nli_dev_acc:.4f}",
            flush=True,
        )
        if nli_dev_acc > best_nli_dev_acc:
            best_nli_dev_acc = nli_dev_acc
            save_checkpoint(model, optimizer, args, args.filepath)

    print(f"best NLI-dev accuracy: {best_nli_dev_acc:.4f} -> {args.filepath}", flush=True)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--nli_train", type=str, default="data/nli-train.csv")
    p.add_argument("--nli_dev", type=str, default="data/nli-dev.csv",
                    help="NLI monitoring set only. Not STS dev, do not point this at STS.")
    p.add_argument("--filepath", type=str, default="models/nli-biencoder.pt")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    # 1 epoch over ~942k pairs is already ~29k steps, which is plenty for the
    # encoder to move. Bump to 2 only if epoch 1's NLI-dev accuracy still looks
    # like it's climbing steeply.
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--classifier_dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=11711)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--use_gpu", action="store_true")
    p.add_argument("--local_files_only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main()
