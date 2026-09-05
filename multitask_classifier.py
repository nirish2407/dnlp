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


def masked_mean_pool(hidden_states, attention_mask):
    """
    Mean over the sequence, ignoring padding. [batch, seq, hidden] -> [batch, hidden].

    Kept at module level (not a method) so the analysis scripts can import it and
    pool a checkpoint the same way it was trained.
    """
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    # clamp or an all-padding row divides by zero
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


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

        # Careful with the two dropouts. config.hidden_dropout_prob is only OUR
        # dropout layer (self.dropout, used by the heads) -- it never reaches
        # BERT's internal layers, which read their rate off the pretrained
        # BertConfig and default to 0.1. bert_dropout is the one that actually
        # overrides that. Leaving it None keeps the pretrained value.
        bert_kwargs = {"local_files_only": config.local_files_only}
        bert_dropout = getattr(config, "bert_dropout", None)
        if bert_dropout is not None:
            bert_kwargs["hidden_dropout_prob"] = bert_dropout
        self.bert = BertModel.from_pretrained("bert-base-uncased", **bert_kwargs)

        # None means last_hidden_state, which is what every checkpoint from
        # before this option existed will get via the getattr fallback.
        self.readout_layer = getattr(config, "readout_layer", None)

        # Freeze BERT parameters for pretraining, unfreeze for finetuning
        for param in self.bert.parameters():
            if config.option == "pretrain":
                param.requires_grad = False
            elif config.option == "finetune":
                param.requires_grad = True

        # Freeze embeddings + the bottom N blocks. The layer analysis showed
        # layers 1-3 barely move under STS finetuning anyway, so that capacity
        # was mostly just available for memorising. 0 = train everything.
        freeze_layers = getattr(config, "freeze_bert_layers", 0)
        if config.option == "finetune" and freeze_layers > 0:
            for module in (
                self.bert.word_embedding, self.bert.pos_embedding,
                self.bert.tk_type_embedding, self.bert.embed_layer_norm,
            ):
                for param in module.parameters():
                    param.requires_grad = False
            for layer in self.bert.bert_layers[:freeze_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

        # QQP — binary paraphrase classifier on concatenated embeddings
        self.paraphrase_classifier = nn.Linear(BERT_HIDDEN_SIZE * 2, 1)
        # Shared dropout layer used across tasks
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        # SST — 5-class sentiment classifier on top of [CLS] token (768-dim)
        self.sentiment_classifier = nn.Linear(BERT_HIDDEN_SIZE, N_SENTIMENT_CLASSES)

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
        # Mean pooling here instead of forward()'s pooler_output -- mean beat
        # CLS at every layer in the pooling study. Only this head changed, the
        # others still use forward().
        #
        # The two branches look redundant but aren't, don't merge them.
        # hidden_states[i] is block i+1's output (bert.py's encode() appends
        # after each block and doesn't prepend the embeddings like huggingface
        # does), so hidden_states[11] really is last_hidden_state. BUT asking for
        # output_hidden_states keeps all 12 layers around on every forward pass,
        # and tunedC etc. were trained without paying that, so the None path has
        # to stay exactly as it was.
        if self.readout_layer is None:
            out1 = self.bert(input_ids_1, attention_mask_1)
            out2 = self.bert(input_ids_2, attention_mask_2)
            hidden1 = out1["last_hidden_state"]
            hidden2 = out2["last_hidden_state"]
        else:
            out1 = self.bert(input_ids_1, attention_mask_1, output_hidden_states=True)
            out2 = self.bert(input_ids_2, attention_mask_2, output_hidden_states=True)
            hidden1 = out1["hidden_states"][self.readout_layer - 1]
            hidden2 = out2["hidden_states"][self.readout_layer - 1]
        pool1 = masked_mean_pool(hidden1, attention_mask_1)
        pool2 = masked_mean_pool(hidden2, attention_mask_2)

        # cosine rather than a linear layer, since it's directly measuring the
        # angle between the two sentence vectors
        cos_sim = F.cosine_similarity(pool1, pool2, dim=-1)
        return (cos_sim + 1) * 2.5  # (-1,1) -> (0,5) to match the labels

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
        ### TODO
        raise NotImplementedError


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

    # STS — regression, so isRegression=True to get float labels not class indices
    if args.task == "sts" or args.task == "multitask":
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

    # Model config
    config = {
        "hidden_dropout_prob": args.hidden_dropout_prob,
        "hidden_size": BERT_HIDDEN_SIZE,
        "data_dir": ".",
        "option": args.option,
        "local_files_only": args.local_files_only,
        "bert_dropout": args.bert_dropout,
        "freeze_bert_layers": args.freeze_bert_layers,
        "readout_layer": args.readout_layer,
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
    # Optionally warm-start BERT from an earlier checkpoint (e.g. the NLI
    # bi-encoder) instead of vanilla bert-base-uncased. Only bert.* is copied;
    # the task heads stay freshly initialised, and requires_grad set by
    # freeze_bert_layers in __init__ is unaffected by loading weights.
    # Default None = untouched behaviour for every existing run.
    if args.init_from_checkpoint:
        saved_init = torch.load(
            args.init_from_checkpoint, map_location="cpu", weights_only=False
        )
        bert_weights = {
            k[len("bert."):]: v
            for k, v in saved_init["model"].items()
            if k.startswith("bert.")
        }
        model.bert.load_state_dict(bert_weights)
        print(
            f"Initialised BERT from {args.init_from_checkpoint} "
            f"({len(bert_weights)} tensors); task heads left fresh.",
            flush=True,
        )
    model = model.to(device)

    lr = args.lr
    trainable = [p for p in model.parameters() if p.requires_grad]
    num_frozen = sum(1 for p in model.parameters() if not p.requires_grad)
    print(
        f"Trainable parameter tensors: {len(trainable)} "
        f"({sum(p.numel() for p in trainable):,} params); frozen tensors: {num_frozen}",
        flush=True,
    )
    optimizer = AdamW(trainable, lr=lr, weight_decay=args.weight_decay)
    # Linear warmup only; multiplier is permanently 1.0 when warmup_steps=0, so
    # this is a no-op against every existing run's lr schedule.
    warmup_steps = max(1, args.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps) if args.warmup_steps > 0 else 1.0,
    )
    best_dev_acc = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"Starting training for {args.epochs} epoch(s)...", flush=True)
    if args.patience > 0:
        print(f"Early stopping enabled: patience={args.patience} epochs.", flush=True)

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
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                scheduler.step()

                train_loss += loss.item()
                num_batches += 1

        # STS — MSE against the 0-5 gold score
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
                loss = F.mse_loss(logits, b_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                scheduler.step()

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
                scheduler.step()
                train_loss += loss.item()
                num_batches += 1

        if args.task == "etpc" or args.task == "multitask":
            # Trains the model on the etpc dataset
            ### TODO - teammate implements this
            pass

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

        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            save_model(model, optimizer, args, config, args.filepath)
        else:
            epochs_without_improvement += 1
            # patience=0 turns early stopping off, which is the original
            # behaviour (run every epoch, keep the best checkpoint)
            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping after epoch {epoch + 1}: no dev improvement in "
                    f"{epochs_without_improvement} epoch(s).",
                    flush=True,
                )
                break

    print(
        f"Best dev {args.task} score: {best_dev_acc:.4f} at epoch {best_epoch:02} "
        f"(checkpoint: {args.filepath})",
        flush=True,
    )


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

    parser.add_argument("--etpc_train", type=str, default="data/etpc-paraphrase-train.csv")
    parser.add_argument("--etpc_dev", type=str, default="data/etpc-paraphrase-dev.csv")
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
    parser.add_argument(
        "--bert_dropout",
        type=float,
        help="override BERT's internal hidden_dropout_prob (pretrained default: 0.1). "
             "Unlike --hidden_dropout_prob this actually reaches the transformer blocks.",
        default=None,
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        help="decoupled weight decay for AdamW (default 0.0, i.e. plain Adam)",
        default=0.0,
    )
    parser.add_argument(
        "--freeze_bert_layers",
        type=int,
        help="freeze the embeddings and the lowest N transformer blocks (0 = train all)",
        default=0,
    )
    parser.add_argument(
        "--readout_layer",
        type=int,
        default=None,
        choices=range(1, 13),
        help="which layer predict_similarity pools from, 1-indexed. STS only, the "
             "other heads don't care. Default None = last_hidden_state via the "
             "original code path, so old checkpoints stay reproducible.",
    )
    parser.add_argument(
        "--init_from_checkpoint",
        type=str,
        default=None,
        help="warm-start BERT from another checkpoint's bert.* weights (e.g. the NLI "
             "bi-encoder from nli_pretrain.py) instead of vanilla bert-base-uncased. "
             "Task heads are still initialised fresh. Default None = normal behaviour.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        help="stop after this many epochs without dev improvement (0 = disabled, "
             "run all epochs and keep the best checkpoint)",
        default=0,
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        help="linearly ramp lr from 0 to --lr over this many optimizer steps, then "
             "hold constant (no decay). Useful when continuing from a checkpoint "
             "pretrained on a different task, where a large lr step from the start "
             "can disrupt what that stage learned. Default 0 = disabled, identical "
             "to the original constant-lr behaviour.",
        default=0,
    )
    parser.add_argument(
        "--run_name",
        type=str,
        help="optional suffix for the checkpoint filename, to keep runs separate",
        default="",
    )
    parser.add_argument("--local_files_only", action="store_true")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    # Filepath for saving the best model checkpoint
    # Empty --run_name reproduces the original path exactly.
    run_suffix = f"-{args.run_name}" if args.run_name else ""
    args.filepath = (
        f"models/{args.option}-{args.epochs}-{args.lr}-{args.task}{run_suffix}.pt"
    )

    # Create output directories if they don't exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("predictions/bert", exist_ok=True)
    os.makedirs("predictions/bert/multitask", exist_ok=True)

    seed_everything(args.seed)
    train_multitask(args)
    test_model(args)