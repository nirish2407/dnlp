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
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from bert import BertModel
from datasets import (
    SentenceClassificationDataset,
    SentencePairDataset,
    load_multitask_data,
)
from evaluation import model_eval_multitask, test_model_multitask
from moe import (
    PostEncoderRouter,
    convert_bert_to_moe,
    parse_layer_spec,
)
from optimizer import AdamW
from qqp_augment import augment_train
from bonus_d1_minBert_paraphrase_detection_helper_functions import *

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

        # A config without `task` was written by the original training loop,
        # before the heads became task-conditional. Rebuild exactly what that
        # model had, so its checkpoints still load and that loop still runs.
        self.task = getattr(config, "task", None)
        self.legacy = self.task is None
        if self.legacy:
            self.task = "legacy"
        # QQP head.
        #   'cross' : one joint pass over [CLS] q1 [SEP] q2 [SEP] -> 768-d [CLS]
        #   'bi'    : two Siamese passes, concatenated -> 1536-d (the Part 1 baseline)
        self.para_mode = getattr(config, "para_mode", "bi")
        para_in = BERT_HIDDEN_SIZE if self.para_mode == "cross" else BERT_HIDDEN_SIZE * 2
        self.paraphrase_classifier = nn.Linear(para_in, 1)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        # Legacy QQP checkpoints do not contain the two bonus heads. Creating them
        # only for the relevant tasks preserves strict loading of all existing e3
        # and diagnostic checkpoints.
        self.sentiment_classifier = None
        self.similarity_classifier = None
        if self.legacy or self.task in {"sst", "multitask"}:
            self.sentiment_classifier = nn.Linear(BERT_HIDDEN_SIZE, N_SENTIMENT_CLASSES)

        # STS head.
        #   'cosine' : parameter-free cosine of two pooled vectors (single-task STS)
        #   'cross'  : learned head over the joint pair encoding (required by Bonus D.2)
        #   'bi'     : learned head over the two concatenated pooled vectors
        # The original model had no similarity head at all: it scored STS with a
        # parameter-free cosine, which is what "cosine" reproduces.
        self.sts_mode = getattr(config, "sts_mode", "cosine" if self.legacy else "cross")
        if self.task in {"sts", "multitask"} and self.sts_mode != "cosine":
            sts_in = BERT_HIDDEN_SIZE if self.sts_mode == "cross" else BERT_HIDDEN_SIZE * 2
            self.similarity_classifier = nn.Linear(sts_in, 1)

        self.sts_mean = float(getattr(config, "sts_mean", 0.0))
        self.sts_std = max(float(getattr(config, "sts_std", 1.0)), 1e-8)
        self.mt_arch = getattr(config, "mt_arch", "shared")
        self.router = None
        self.moe_layers = ()
        if self.mt_arch != "shared":
            if self.task != "multitask":
                raise ValueError("Bonus routing is only defined for --task multitask")
            if self.para_mode != "cross" or self.sts_mode != "cross":
                raise ValueError("Bonus MoE architectures require cross-encoded QQP and STS")

        if self.mt_arch == "smoe":
            # Mixtral-style sparse MoE: the feed-forward of the selected encoder
            # layers becomes a set of experts with token-level top-k routing.
            self.moe_layers = tuple(
                convert_bert_to_moe(
                    self.bert,
                    layer_indices=parse_layer_spec(
                        getattr(config, "moe_layers", "top4"),
                        len(self.bert.bert_layers),
                    ),
                    num_experts=int(getattr(config, "moe_num_experts", 8)),
                    top_k=int(getattr(config, "moe_top_k", 2)),
                    expert_intermediate=getattr(config, "moe_expert_intermediate", None),
                    activation=getattr(config, "moe_expert_act", "gelu"),
                    init=getattr(config, "moe_init", "upcycle"),
                    jitter_eps=float(getattr(config, "moe_jitter", 0.0)),
                )
            )
        elif self.mt_arch != "shared":
            self.router = PostEncoderRouter(
                architecture=self.mt_arch,
                hidden_size=BERT_HIDDEN_SIZE,
                expert_hidden=int(getattr(config, "mt_expert_hidden", 192)),
                num_experts=int(getattr(config, "mt_num_experts", 4)),
                dense_hidden=int(getattr(config, "mt_dense_hidden", 768)),
                dropout_prob=config.hidden_dropout_prob,
            )
        if not self.legacy:
            for head in (
                self.sentiment_classifier,
                self.similarity_classifier,
            ):
                if head is not None:
                    nn.init.normal_(head.weight, mean=0.0, std=0.02)
                    nn.init.zeros_(head.bias)

        self.paraphrase_type_mode = getattr(config, "paraphrase_type_mode", "cross")
        self.max_length = getattr(config, "max_length", 128)
        if getattr(config, "build_etpc_heads", True):
            # Original ETPC bi-encoder head.
            # Kept for baseline/ablation comparison.
            self.paraphrase_type_classifier_bi_encoder = nn.Sequential(
                nn.Linear(4 * config.hidden_size, 1024),
                nn.ReLU(),
                nn.Dropout(config.hidden_dropout_prob),
                nn.Linear(1024, N_PARAPHRASE_TYPES),
            )

            # ETPC cross-encoder head.
            # Input is the single pooled [CLS] representation from:
            # [CLS] sentence1 [SEP] sentence2 [SEP]
            self.paraphrase_type_classifier_cross = nn.Sequential(
                nn.Linear(BERT_HIDDEN_SIZE, 512),
                nn.ReLU(),
                nn.Dropout(config.hidden_dropout_prob),
                nn.Linear(512, N_PARAPHRASE_TYPES),
            )

    def route_representation(self, pooled, task):
        return pooled if self.router is None else self.router(pooled, task)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """Takes a batch of sentences and produces embeddings for them."""
        # The final BERT embedding is the hidden state of the [CLS] token.
        # token_type_ids carries the segment IDs of a joint pair encoding and is
        # None for single-sentence input, which reproduces the Part 1 behaviour.
        return self.bert(input_ids, attention_mask, token_type_ids)["pooler_output"]

    def predict_sentiment(self, input_ids, attention_mask):
        """
        Given a batch of sentences, outputs logits for classifying sentiment.
        There are 5 sentiment classes:
        (0 - negative, 1- somewhat negative, 2- neutral, 3- somewhat positive, 4- positive)
        Thus, your output should contain 5 logits for each sentence.
        Dataset: SST
        """
        if self.sentiment_classifier is None:
            raise RuntimeError("This checkpoint was not configured with an SST head")
        pooled = self.forward(input_ids, attention_mask)
        pooled = self.route_representation(pooled, "sst")
        return self.sentiment_classifier(self.dropout(pooled))

    def predict_paraphrase(
        self,
        input_ids_1,
        attention_mask_1,
        input_ids_2,
        attention_mask_2,
        token_type_ids_1=None,
    ):
        """
        Given a batch of pairs of sentences, outputs a single logit for predicting whether they are paraphrases.
        Note that your output should be unnormalized (a logit); it will be passed to the sigmoid function
        during evaluation, and handled as a logit by the appropriate loss function.
        Dataset: Quora
        """
        if self.para_mode == "cross":
            # input_ids_1 already holds the joint sequence [CLS] q1 [SEP] q2 [SEP];
            # the *_2 arguments are unused in this mode.
            pooled = self.forward(input_ids_1, attention_mask_1, token_type_ids_1)
            pooled = self.route_representation(pooled, "qqp")
            return self.paraphrase_classifier(self.dropout(pooled))

        emb1 = self.dropout(self.forward(input_ids_1, attention_mask_1))
        emb2 = self.dropout(self.forward(input_ids_2, attention_mask_2))
        combined = torch.cat([emb1, emb2], dim=-1)
        return self.paraphrase_classifier(combined)

    def predict_similarity(
        self,
        input_ids_1,
        attention_mask_1,
        input_ids_2,
        attention_mask_2,
        token_type_ids_1=None,
        output_standardized=False,
    ):
        """
        Predict semantic similarity.

        The head learns standardized train-set targets. Evaluation receives values
        transformed back to the original STS scale; values remain unbounded here
        because clipping would distort Pearson correlation.
        Dataset: STS
        """
        if self.sts_mode == "cosine":
            # Parameter-free head: cosine of the two pooled sentence vectors,
            # rescaled from [-1, 1] to the [0, 5] STS label range. This is the
            # single-task STS model and carries no standardization.
            #
            # Mean pooling here instead of forward()'s pooler_output -- mean beat
            # CLS at every layer in the pooling study (see the STS section of the
            # README). Only this head does this, the others still use forward().
            #
            # The two branches look redundant but aren't, don't merge them.
            # hidden_states[i] is block i+1's output (bert.py's encode() appends
            # after each block and doesn't prepend the embeddings like huggingface
            # does), so hidden_states[11] really is last_hidden_state. BUT asking
            # for output_hidden_states keeps all 12 layers around on every forward
            # pass, and tunedC etc. were trained without paying that, so the None
            # path has to stay exactly as it was.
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
            return (F.cosine_similarity(pool1, pool2, dim=-1) + 1.0) * 2.5

        if self.similarity_classifier is None:
            raise RuntimeError("This checkpoint was not configured with an STS head")

        if self.sts_mode == "cross":
            pooled = self.forward(input_ids_1, attention_mask_1, token_type_ids_1)
            pooled = self.route_representation(pooled, "sts")
        else:
            emb1 = self.forward(input_ids_1, attention_mask_1)
            emb2 = self.forward(input_ids_2, attention_mask_2)
            pooled = torch.cat([emb1, emb2], dim=-1)

        standardized = self.similarity_classifier(self.dropout(pooled))
        if output_standardized:
            return standardized
        return standardized * self.sts_std + self.sts_mean

    def _merge_pair_inputs(
        self,
        input_ids_1,
        attention_mask_1,
        input_ids_2,
        attention_mask_2,
        max_length=128,
    ):
        """
        Build BERT cross-encoder inputs:

            [CLS] sentence1 [SEP] sentence2 [SEP]

        using longest-first truncation while always preserving all three
        special tokens.

        The inputs are assumed to already be independently tokenized.
        """

        CLS_ID = 101
        SEP_ID = 102
        PAD_ID = 0

        batch_size = input_ids_1.size(0)
        device = input_ids_1.device

        if max_length < 3:
            raise ValueError("max_length must be at least 3")

        merged_ids = []
        merged_masks = []
        merged_types = []

        for i in range(batch_size):
            # Remove padding using the attention masks.
            ids1 = input_ids_1[i][attention_mask_1[i].bool()].tolist()
            ids2 = input_ids_2[i][attention_mask_2[i].bool()].tolist()

            # Remove special tokens if SentencePairDataset already added them.
            if ids1 and ids1[0] == CLS_ID:
                ids1 = ids1[1:]
            if ids1 and ids1[-1] == SEP_ID:
                ids1 = ids1[:-1]

            if ids2 and ids2[0] == CLS_ID:
                ids2 = ids2[1:]
            if ids2 and ids2[-1] == SEP_ID:
                ids2 = ids2[:-1]

            # We need room for:
            #   [CLS] + sentence1 + [SEP] + sentence2 + [SEP]
            available = max_length - 3

            # Longest-first truncation, similar to BERT/HuggingFace pair
            # tokenization: repeatedly remove one token from whichever
            # sentence is currently longer.
            while len(ids1) + len(ids2) > available:
                if len(ids1) > len(ids2):
                    ids1.pop()
                else:
                    ids2.pop()

            # Construct the final pair.
            merged = (
                [CLS_ID]
                + ids1
                + [SEP_ID]
                + ids2
                + [SEP_ID]
            )

            token_types = (
                [0] * (len(ids1) + 2)
                + [1] * (len(ids2) + 1)
            )

            mask = [1] * len(merged)

            merged_ids.append(merged)
            merged_masks.append(mask)
            merged_types.append(token_types)

        # Pad within the batch.
        batch_max_len = max(len(x) for x in merged_ids)

        padded_ids = []
        padded_masks = []
        padded_types = []

        for ids, mask, types in zip(
            merged_ids,
            merged_masks,
            merged_types,
        ):
            pad = batch_max_len - len(ids)

            padded_ids.append(ids + [PAD_ID] * pad)
            padded_masks.append(mask + [0] * pad)
            padded_types.append(types + [0] * pad)

        return (
            torch.tensor(padded_ids, dtype=torch.long, device=device),
            torch.tensor(padded_masks, dtype=torch.long, device=device),
            torch.tensor(padded_types, dtype=torch.long, device=device),
        )

    def predict_paraphrase_types(
        self, input_ids_1, attention_mask_1, input_ids_2, attention_mask_2
    ):
        """
        ETPC 26-way multi-label paraphrase-type classification.

        Cross encoder:
            [CLS] sentence1 [SEP] sentence2 [SEP]
            -> BERT last_hidden_state
            -> masked mean pooling
            -> 26 logits
        """

        if self.paraphrase_type_mode == "cross":
            merged_ids, merged_mask, merged_token_type_ids = (
                self._merge_pair_inputs(
                    input_ids_1,
                    attention_mask_1,
                    input_ids_2,
                    attention_mask_2,
                    max_length=self.max_length,
                )
            )

            bert_output = self.bert(
                merged_ids,
                merged_mask,
                merged_token_type_ids,
            )

            hidden_states = bert_output["last_hidden_state"]

            pooled = masked_mean_pool(
                hidden_states,
                merged_mask,
            )

            pooled = self.dropout(pooled)

            return self.paraphrase_type_classifier_cross(pooled)

        elif self.paraphrase_type_mode == "bi":
            # Original bi-encoder baseline.
            h1 = self.forward(input_ids_1, attention_mask_1)
            h2 = self.forward(input_ids_2, attention_mask_2)

            pair_embedding = torch.cat(
                [
                    h1,
                    h2,
                    torch.abs(h1 - h2),
                    h1 * h2,
                ],
                dim=-1,
            )

            pair_embedding = self.dropout(pair_embedding)

            return self.paraphrase_type_classifier_bi_encoder(pair_embedding)

def _init_module(module, std):
    """BERT's original initialization (Devlin et al., 2019)."""
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=std)
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=std)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)


def reinit_top_layers(model, n_layers):
    """Re-initialize the top n encoder layers + pooler.

    Zhang et al., "Revisiting Few-sample BERT Fine-tuning" (ICLR 2021): BERT's top
    layers are the most MLM/NSP-specialized and transfer worst. Re-initializing them
    improves mean performance and reduces variance across seeds.
    """
    if n_layers <= 0:
        return 0
    std = getattr(model.bert.config, "initializer_range", 0.02)
    for layer in model.bert.bert_layers[-n_layers:]:
        if layer.moe is not None:
            # Re-initialising would discard the upcycled experts, which is the
            # opposite of what --moe_init upcycle is for.
            raise ValueError(
                "--reinit_layers overlaps a sparse MoE layer; choose fewer "
                "re-initialised layers or --moe_layers further down the stack"
            )
        layer.apply(lambda m: _init_module(m, std))
    _init_module(model.bert.pooler_dense, std)
    return n_layers


def build_optimizer(model, lr, weight_decay):
    """AdamW with decay disabled on biases and LayerNorm weights (standard practice)."""
    no_decay = ("bias", "layer_norm", "LayerNorm")
    decay, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay_params if any(k in name for k in no_decay) else decay).append(param)
    return AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def build_scheduler(optimizer, num_training_steps, warmup_ratio):
    """Linear warmup then linear decay to zero."""
    warmup_steps = max(1, int(num_training_steps * warmup_ratio))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        remaining = num_training_steps - warmup_steps
        return max(0.0, (num_training_steps - step) / max(1, remaining))

    return LambdaLR(optimizer, lr_lambda)


def autocast_ctx(args, device):
    """bf16 autocast on CUDA (A100-native, no GradScaler needed); no-op otherwise."""
    enabled = bool(getattr(args, "bf16", False)) and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def subsample_loader(dataset, args, n):
    """Small fixed subset for the per-epoch train-set evaluation."""
    if n <= 0 or n >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        g = np.random.RandomState(args.seed)
        indices = g.choice(len(dataset), size=n, replace=False).tolist()
    return DataLoader(
        Subset(dataset, indices),
        shuffle=False,
        batch_size=args.batch_size,
        collate_fn=dataset.collate_fn,
    )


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
    if getattr(args, "skip_optimizer_state", False):
        # Nothing in this project resumes training, and the AdamW moments are
        # twice the size of the model. Sparse MoE checkpoints are large enough
        # that keeping them is a real storage cost.
        save_info["optim"] = None

    torch.save(save_info, filepath)
    print(f"Saving the model to {filepath}.")


# --- Training entry points ---------------------------------------------------
# Two engines live side by side.
#
#   train_multitask        the original loop, owned by the SST, STS and ETPC
#                          task owners. Restored here byte-for-byte and kept as
#                          the default so their documented commands and their
#                          reported numbers stay reproducible: plain
#                          AdamW(lr) with no weight decay and no scheduler.
#   train_multitask_v2     the Part 2 / Bonus D.2 engine used by the QQP and
#                          multitask work, reached only with --engine v2.
#
# --weight_decay, --warmup_ratio, --early_stop_* and the augmentation flags are
# read by the v2 engine only; the legacy loop ignores them.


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
        "bert_dropout": args.bert_dropout,
        "freeze_bert_layers": args.freeze_bert_layers,
        "readout_layer": args.readout_layer,
        "build_etpc_heads": args.task != "sst",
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

    if args.task == "etpc":

        optimizer = build_etpc_optimizer(
            model,
            bert_lr=args.etpc_bert_lr,
            head_lr=args.etpc_head_lr,
            weight_decay=args.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps) if args.warmup_steps > 0 else 1.0,
        )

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

                if args.rdrop_alpha > 0.0:
                    # Two stochastic forward passes through the same SST model.
                    logits1 = model.predict_sentiment(b_ids, b_mask)
                    logits2 = model.predict_sentiment(b_ids, b_mask)

                    labels = b_labels.view(-1)

                    # Standard classification loss.
                    ce_loss = 0.5 * (
                        F.cross_entropy(logits1, labels)
                        + F.cross_entropy(logits2, labels)
                    )

                    # R-Drop consistency loss.
                    log_p = F.log_softmax(logits1, dim=-1)
                    log_q = F.log_softmax(logits2, dim=-1)
                    p = log_p.exp()
                    q = log_q.exp()

                    kl_loss = 0.5 * (
                        F.kl_div(log_p, q, reduction="batchmean")
                        + F.kl_div(log_q, p, reduction="batchmean")
                    )

                    loss = ce_loss + args.rdrop_alpha * kl_loss

                else:
                    # Original SST behaviour.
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

                if args.etpc_focal_gamma > 0.0:

                    loss = multilabel_focal_loss(
                        logits,
                        b_labels,
                        gamma=args.etpc_focal_gamma
                    )

                else:

                    # Exact original ETPC objective.

                    loss = F.binary_cross_entropy_with_logits(
                        logits,
                        b_labels,
                    )

                loss.backward()

                optimizer.step()
                scheduler.step()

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


def train_multitask_v2_entry(args):
    """Train through the corrected Part 2 / Bonus Task 2 engine (--engine v2)."""
    from multitask_training import train_multitask_v2

    return train_multitask_v2(
        args=args,
        model_cls=MultitaskBERT,
        reinit_fn=reinit_top_layers,
        build_optimizer_fn=build_optimizer,
        build_scheduler_fn=build_scheduler,
        autocast_fn=autocast_ctx,
        subsample_loader_fn=subsample_loader,
        save_model_fn=save_model,
    )


def run_training(args):
    """Dispatch to the engine named by --engine."""
    if args.engine == "v2":
        return train_multitask_v2_entry(args)
    if args.task == "multitask":
        raise SystemExit(
            "--task multitask needs --engine v2; the legacy loop has no "
            "multitask objective (it reports a fixed 0.0 for the metric)."
        )
    print(
        "engine=legacy: AdamW(lr) with --weight_decay and an optional linear "
        "--warmup_steps schedule; --warmup_ratio and --early_stop_* are v2-only "
        "and ignored here, use --patience instead.",
        flush=True,
    )
    return train_multitask(args)


def infer_checkpoint_config(saved):
    """Fill in fields a pre-Part-2 checkpoint's config does not carry.

    Two different models were both saved with the same five-key config: the
    Part 1 QQP model, which had only a paraphrase head, and the original
    multitask model, which also had a sentiment head. The config cannot tell
    them apart, so the head set is read back off the stored parameters.
    """
    config = saved["model_config"]
    keys = set(saved["model"])
    if not hasattr(config, "build_etpc_heads"):
        # The ETPC heads are opt-out and default to on, so a checkpoint trained
        # before they existed would be rebuilt with eight parameters it never
        # stored, and load_state_dict fails on them. Take the head set from what
        # the checkpoint actually holds.
        config.build_etpc_heads = any(
            k.startswith("paraphrase_type_classifier") for k in keys
        )
    if getattr(config, "task", None) is not None:
        return config

    has_sst = any(k.startswith("sentiment_classifier") for k in keys)
    has_sts_head = any(k.startswith("similarity_classifier") for k in keys)

    if not has_sst and not has_sts_head:
        # Part 1 QQP: paraphrase head only.
        config.task = "qqp"
    else:
        config.task = "multitask" if has_sts_head else "sst"
    if not hasattr(config, "sts_mode"):
        config.sts_mode = "cross" if has_sts_head else "cosine"
    weight = saved["model"].get("paraphrase_classifier.weight")
    if weight is not None and not hasattr(config, "para_mode"):
        config.para_mode = "cross" if weight.shape[1] == BERT_HIDDEN_SIZE else "bi"
    return config


def test_model(args):
    with torch.no_grad():
        device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
        try:
            saved = torch.load(args.filepath, weights_only=False)
        except TypeError:
            saved = torch.load(args.filepath)
        config = infer_checkpoint_config(saved)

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
    parser.add_argument(
        "--engine",
        type=str,
        choices=("legacy", "v2"),
        default="legacy",
        help="training engine. 'legacy' (default) is the original loop owned by "
        "the SST/STS/ETPC task owners, kept byte-for-byte so their commands and "
        "reported numbers reproduce. 'v2' is the Part 2 / Bonus D.2 engine used "
        "by the QQP and multitask work; the augmentation, regularisation and "
        "scheduling flags apply to it only.",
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

    # Read only the values needed to choose context-sensitive defaults. Using
    # the main parser here made --help exit before later flags were registered.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--task",
        choices=("sst", "sts", "qqp", "etpc", "multitask"),
        default="sst",
    )
    pre_parser.add_argument(
        "--option",
        choices=("pretrain", "finetune"),
        default="pretrain",
    )
    pre_parser.add_argument(
        "--engine",
        choices=("legacy", "v2"),
        default="legacy",
    )
    args, _ = pre_parser.parse_known_args()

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

    parser.add_argument("--etpc_train", type=str, default="data/etpc-paraphrase-minBert-stratified-split-train.csv")
    parser.add_argument("--etpc_dev", type=str, default="data/etpc-paraphrase-minBert-stratified-split-dev.csv")
    parser.add_argument(
        "--etpc_test", type=str, default="data/etpc-paraphrase-detection-test-student.csv"
    )

    # Output paths for predictions. Test outputs keep the exact paths the
    # course requires. QQP and BONUS D.2 write their train and dev outputs
    # under analysis/<n>_<Task_Name>/predictions/, beside the programs that
    # read them, so predictions/ carries only the test files. Only the QQP
    # and multitask defaults move; every other task is untouched.
    parser.add_argument(
        "--sst_dev_out",
        type=str,
        default=(
            "predictions/bert/sst-sentiment-dev-output.csv"
            if not args.task == "multitask"
            else "analysis/7_Bonus_Multitask_Classification/predictions/sst-sentiment-dev-output.csv"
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
            "analysis/3_Quora_Paraphrase_Detection/predictions/quora-paraphrase-dev-output.csv"
            if not args.task == "multitask"
            else "analysis/7_Bonus_Multitask_Classification/predictions/quora-paraphrase-dev-output.csv"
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
            else "analysis/7_Bonus_Multitask_Classification/predictions/sts-similarity-dev-output.csv"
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
            else "analysis/7_Bonus_Multitask_Classification/predictions/etpc-paraphrase-detection-dev-output.csv"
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
        help="decoupled weight decay for AdamW. Read by both engines: legacy "
             "defaults to 0.0 (plain Adam, the original behaviour), v2 defaults "
             "to 0.01 (its own default optimizer setting).",
        default=0.0 if args.engine != "v2" else 0.01,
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

    # --- Part 2 / Phase 0 ---------------------------------------------------
    parser.add_argument(
        "--para_mode",
        type=str,
        choices=("cross", "bi"),
        default="cross",
        help="QQP head. 'cross': one joint pass over [CLS] q1 [SEP] q2 [SEP] (Part 2). "
        "'bi': two Siamese passes concatenated (reproduces the Part 1 baseline).",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="max wordpieces for the joint pair encoding (p99 of QQP pairs is 56 words)",
    )
    parser.add_argument(
        "--sts_mode",
        type=str,
        choices=("auto", "cosine", "cross", "bi"),
        default="auto",
        help="STS head. 'cosine': parameter-free cosine similarity, the single-task "
        "STS model. 'cross': learned head over the joint pair encoding, required by "
        "Bonus Task D.2. 'bi': learned head over two concatenated pooled vectors. "
        "'auto' (default) resolves to cosine for --task sts and cross otherwise.",
    )
    parser.add_argument(
        "--rdrop_alpha",
        type=float,
        default=0.0,
        help="QQP R-Drop consistency weight; 0 disables the second forward pass.",
    )
    parser.add_argument(
        "--paws_train",
        type=str,
        default="data/external/paws_wiki_train.tsv",
        help="labeled PAWS-Wiki train TSV; validation/test paths are rejected.",
    )
    parser.add_argument(
        "--paws_ratio",
        type=float,
        default=0.0,
        help="fraction of QQP updates replayed from PAWS-Wiki train.",
    )

    # --- Bonus Task 2: task scheduling and post-encoder MoE controls -------
    parser.add_argument(
        "--mt_tasks",
        type=str,
        default="sst,qqp,sts",
        help="comma-separated active tasks for --task multitask; supports the no-STS ablation.",
    )
    parser.add_argument(
        "--mt_schedule",
        type=str,
        choices=(
            "sequential",
            "shuffled",
            "proportional",
            "sqrt",
            "uniform",
            "roundrobin",
            "temperature",
        ),
        default="proportional",
        help="multitask batch schedule; sqrt uses p(task) proportional to n_task^alpha.",
    )
    parser.add_argument(
        "--mt_sampling_alpha",
        type=float,
        default=0.5,
        help="task-size exponent used by the sqrt/temperature sampler.",
    )
    parser.add_argument(
        "--mt_updates_per_epoch",
        type=int,
        default=0,
        help="fixed virtual-epoch update budget; 0 uses the sum of natural batch counts.",
    )
    parser.add_argument(
        "--mt_arch",
        type=str,
        choices=("shared", "expert1", "dense", "omoe", "mmoe", "smoe"),
        default="shared",
        help="Bonus Task 2 sharing architecture. 'shared' is the plain multitask "
        "baseline; 'expert1'/'dense'/'omoe'/'mmoe' are dense example-level "
        "adapters above the pooled vector (Ma et al., 2018); 'smoe' is the "
        "Mixtral-style sparse token-routed mixture inside the encoder.",
    )
    parser.add_argument("--mt_num_experts", type=int, default=4)
    parser.add_argument("--mt_expert_hidden", type=int, default=192)
    parser.add_argument(
        "--mt_dense_hidden",
        type=int,
        default=768,
        help="768 exactly matches the matrix-weight count of four 192-wide experts.",
    )

    # --- Bonus Task 2: Mixtral-style sparse Mixture-of-Experts -------------
    parser.add_argument(
        "--moe_layers",
        type=str,
        default="top4",
        help="encoder layers whose feed-forward becomes a sparse MoE: 'all', "
        "'topN', 'everyN', or an explicit comma-separated index list.",
    )
    parser.add_argument("--moe_num_experts", type=int, default=8)
    parser.add_argument(
        "--moe_top_k",
        type=int,
        default=2,
        help="experts activated per token; 1 reproduces Switch Transformer routing.",
    )
    parser.add_argument(
        "--moe_expert_intermediate",
        type=int,
        default=None,
        help="expert width; fixed by the pretrained feed-forward for "
        "upcycle/split initialisation and only free for --moe_init random.",
    )
    parser.add_argument(
        "--moe_expert_act",
        type=str,
        choices=("gelu", "swiglu"),
        default="gelu",
        help="'gelu' matches BERT's feed-forward so pretrained weights transfer; "
        "'swiglu' is Mixtral's gated block and requires --moe_init random.",
    )
    parser.add_argument(
        "--moe_init",
        type=str,
        choices=("upcycle", "split", "random"),
        default="upcycle",
        help="'upcycle' copies the pretrained feed-forward into every expert "
        "(Komatsuzaki et al., 2023); 'split' partitions its neurons across "
        "experts and keeps the dense parameter count (Zhang et al., 2022); "
        "'random' trains the experts from scratch.",
    )
    parser.add_argument(
        "--moe_aux_weight",
        type=float,
        default=0.01,
        help="weight of the Switch Transformer load-balancing loss; 0 disables it.",
    )
    parser.add_argument(
        "--moe_zloss_weight",
        type=float,
        default=0.0,
        help="weight of the ST-MoE router z-loss.",
    )
    parser.add_argument(
        "--moe_jitter",
        type=float,
        default=0.0,
        help="multiplicative input jitter applied to the router during training.",
    )
    parser.add_argument(
        "--sts_corr_weight",
        type=float,
        default=0.0,
        help="optional weight for differentiable 1-Pearson added to standardized STS MSE.",
    )
    parser.add_argument(
        "--warmup_ratio", type=float, default=0.06, help="0 disables the LR schedule"
    )
    parser.add_argument("--clip_grad", type=float, default=1.0, help="0 disables clipping")
    parser.add_argument(
        "--bf16", action="store_true", help="bf16 autocast on CUDA (A100-native)"
    )
    parser.add_argument(
        "--reinit_layers",
        type=int,
        default=0,
        help="re-initialize the top N BERT layers + pooler (Zhang et al., ICLR 2021)",
    )
    # --- Phase 1: relational augmentation (train split only) ---------------
    parser.add_argument("--aug_closure", action="store_true",
                        help="add transitive-closure positives (99.86%% precise on dev)")
    parser.add_argument("--aug_derived_neg", action="store_true",
                        help="add derived negatives (only 77.4%% precise -- expected to hurt)")
    parser.add_argument("--aug_swap", action="store_true",
                        help="add (b,a,y) for every (a,b,y); the relation is symmetric")
    parser.add_argument("--closure_cap", type=int, default=60,
                        help="skip components larger than this (largest is 96)")
    parser.add_argument("--closure_weight", type=float, default=1.0,
                        help="per-example loss weight for derived pairs")
    parser.add_argument("--closure_frac", type=float, default=1.0,
                        help="keep only this fraction of derived pairs (dose-response)")
    parser.add_argument("--closure_balance", type=str, choices=("none", "replace"),
                        default="none",
                        help="'replace': swap labelled positives for derived ones, "
                             "holding row count and positive rate fixed")
    parser.add_argument("--replace_frac", type=float, default=0.5)

    parser.add_argument(
        "--exp_tag",
        type=str,
        default="",
        help="unique label for this run; appended to the checkpoint filename. "
        "REQUIRED when several experiments share the same flags but differ in "
        "their VALUES (e.g. --closure_frac / --closure_weight / --closure_balance) "
        "-- without it they all write to the same .pt and clobber each other.",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=0,
        help="stop after N epochs without dev improvement (0 = disabled). "
        "Use >=2: dev noise on 33.8k examples is ~+/-0.002, so patience=1 can kill "
        "a run mid-climb (e1a gained only +0.001 at epoch 3, then +0.003 at epoch 4).",
    )
    parser.add_argument(
        "--early_stop_min_delta",
        type=float,
        default=0.0,
        help="improvement below this counts as no improvement",
    )
    parser.add_argument(
        "--skip_optimizer_state",
        action="store_true",
        help="omit the AdamW moments from the checkpoint (a third of the size); "
        "training is never resumed from a checkpoint in this project.",
    )
    parser.add_argument(
        "--train_eval_samples",
        type=int,
        default=5000,
        help="subsample size for the per-epoch train-set evaluation (0 = full set)",
    )

    parser.add_argument(
        "--etpc_focal_gamma",
        type=float,
        default=2.0,
        help=(
            "Focusing parameter for ETPC multi-label Focal Loss. "
            "0 disables focal loss and reproduces BCE; "
        ),
    )

    parser.add_argument(
        "--paraphrase_type_mode",
        type=str,
        choices=("cross", "bi"),
        default="cross",
        help=(
            "ETPC paraphrase-type encoder. "
            "'cross' jointly encodes [CLS] sent1 [SEP] sent2 [SEP]; "
            "'bi' uses the original two-encoder interaction features."
        ),
    )

    parser.add_argument(
        "--etpc_bert_lr",
        type=float,
        default=1e-5,
        help="learning rate for pretrained BERT parameters during ETPC fine-tuning",
    )

    parser.add_argument(
        "--etpc_head_lr",
        type=float,
        default=1e-4,
        help="learning rate for the newly initialized ETPC classifier head",
    )

    args = parser.parse_args()
    if args.sts_mode == "auto":
        # Single-task STS uses the parameter-free cosine head; every multitask
        # configuration needs the learned head over the joint pair encoding.
        args.sts_mode = "cosine" if args.task == "sts" else "cross"
    if args.task == "multitask" and args.sts_mode != "cross":
        parser.error("--task multitask requires --sts_mode cross")
    if args.rdrop_alpha < 0:
        parser.error("--rdrop_alpha must be non-negative")
    if not 0.0 <= args.paws_ratio <= 1.0:
        parser.error("--paws_ratio must be between 0 and 1")
    if args.mt_updates_per_epoch < 0:
        parser.error("--mt_updates_per_epoch must be non-negative")
    if args.mt_num_experts < 1:
        parser.error("--mt_num_experts must be positive")
    if args.moe_num_experts < 2:
        parser.error("--moe_num_experts must be at least 2")
    if not 1 <= args.moe_top_k <= args.moe_num_experts:
        parser.error("--moe_top_k must lie in [1, --moe_num_experts]")
    if args.moe_aux_weight < 0 or args.moe_zloss_weight < 0:
        parser.error("MoE auxiliary loss weights must be non-negative")
    if not 0.0 <= args.moe_jitter < 1.0:
        parser.error("--moe_jitter must lie in [0, 1)")
    if args.sts_corr_weight < 0:
        parser.error("--sts_corr_weight must be non-negative")
    if args.etpc_focal_gamma < 0:
        parser.error("--etpc_focal_gamma must be non-negative")
    return args


if __name__ == "__main__":
    args = get_args()
    if args.engine == "v2":
        # The tag must make the path unique: aug FLAGS alone are not enough, since
        # e4/e5/e5b/e5c/e6 all pass --aug_closure and differ only in its parameters.
        if args.exp_tag:
            _tag = args.exp_tag
        elif args.task == "multitask":
            _tag = (
                f"{args.mt_arch}-{args.mt_schedule}-a{args.mt_sampling_alpha}"
                f"-tasks{args.mt_tasks.replace(',', '_')}"
            )
        else:
            _tag = (
                f"{'-clo' if args.aug_closure else ''}{'-swp' if args.aug_swap else ''}"
                f"{'-dneg' if args.aug_derived_neg else ''}"
                f"-rd{args.rdrop_alpha}-paws{args.paws_ratio}"
                f"-f{args.closure_frac}-w{args.closure_weight}-b{args.closure_balance}"
            )
        args.filepath = (
            f"models/{args.option}-{args.epochs}-{args.lr}-{args.task}"
            f"-{args.para_mode}-ri{args.reinit_layers}-{_tag}-s{args.seed}.pt"
        )  # save path
    else:
        # Legacy engine (SST/STS/ETPC). Empty --run_name reproduces the
        # original path exactly, which is what every already-trained STS
        # checkpoint and SLURM script on record depends on.
        run_suffix = f"-{args.run_name}" if args.run_name else ""
        args.filepath = (
            f"models/{args.option}-{args.epochs}-{args.lr}-{args.task}{run_suffix}.pt"
        )
    seed_everything(args.seed)  # fix the seed for reproducibility
    # Create the output directories the launchers write into.
    os.makedirs("models", exist_ok=True)
    os.makedirs("predictions/bert", exist_ok=True)
    os.makedirs("predictions/bert/multitask", exist_ok=True)
    os.makedirs("analysis/3_Quora_Paraphrase_Detection/predictions", exist_ok=True)
    os.makedirs("analysis/7_Bonus_Multitask_Classification/predictions", exist_ok=True)
    run_training(args)
    test_model(args)