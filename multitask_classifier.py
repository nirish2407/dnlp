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

        self.task = getattr(config, "task", "qqp")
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
        if self.task in {"sst", "multitask"}:
            self.sentiment_classifier = nn.Linear(BERT_HIDDEN_SIZE, N_SENTIMENT_CLASSES)

        # STS head.
        #   'cosine' : parameter-free cosine of two pooled vectors (single-task STS)
        #   'cross'  : learned head over the joint pair encoding (required by Bonus D.2)
        #   'bi'     : learned head over the two concatenated pooled vectors
        self.sts_mode = getattr(config, "sts_mode", "cross")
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

        for head in (
            self.sentiment_classifier,
            self.similarity_classifier,
        ):
            if head is not None:
                nn.init.normal_(head.weight, mean=0.0, std=0.02)
                nn.init.zeros_(head.bias)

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
            pool1 = self.forward(input_ids_1, attention_mask_1)
            pool2 = self.forward(input_ids_2, attention_mask_2)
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


def train_multitask(args):
    """Train through the corrected Part 2 / Bonus Task 2 engine."""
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


def test_model(args):
    with torch.no_grad():
        device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
        try:
            saved = torch.load(args.filepath, weights_only=False)
        except TypeError:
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
    parser.add_argument("--weight_decay", type=float, default=0.01)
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
    return args


if __name__ == "__main__":
    args = get_args()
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
    seed_everything(args.seed)  # fix the seed for reproducibility
    # Create the output directories the launchers write into.
    os.makedirs("models", exist_ok=True)
    os.makedirs("predictions/bert", exist_ok=True)
    os.makedirs("predictions/bert/multitask", exist_ok=True)
    train_multitask(args)
    test_model(args)