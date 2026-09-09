import torch
import numpy as np
from optimizer import AdamW
import torch.nn.functional as F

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

def multilabel_focal_loss(
    logits,
    targets,
    gamma=2.0,
    reduction="mean",
):
    """
    Multi-label Focal Loss for ETPC.

    Each ETPC paraphrase type is treated as an independent binary
    classification problem.

    gamma:
        Controls how strongly easy examples are down-weighted.

    """

    targets = targets.float()

    probs = torch.sigmoid(logits)

    # Probability assigned to the correct class.
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)

    # BCE for every label/example.
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )

    # Focal factor.
    focal_factor = (1.0 - pt).pow(gamma)

    loss = focal_factor * bce

    if reduction == "mean":
        return loss.mean()

    if reduction == "sum":
        return loss.sum()

    if reduction == "none":
        return loss

    raise ValueError(f"Unknown reduction: {reduction}")

def build_etpc_optimizer(model, bert_lr, head_lr, weight_decay):
    """
    ETPC-specific AdamW optimizer.

    Pretrained BERT uses a smaller learning rate because its parameters
    already contain useful pretrained representations.

    The newly initialized ETPC classifier uses a larger learning rate
    so that it can adapt quickly to the paraphrase-type task.

    Biases and LayerNorm parameters do not receive weight decay.
    """

    no_decay = ("bias", "layer_norm", "LayerNorm")

    bert_decay = []
    bert_no_decay = []
    head_decay = []
    head_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_no_decay = any(k in name for k in no_decay)

        if name.startswith("bert."):
            if is_no_decay:
                bert_no_decay.append(param)
            else:
                bert_decay.append(param)
        elif name.startswith("paraphrase_type_classifier_"):
            if is_no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)

    return AdamW(
        [
            {
                "params": bert_decay,
                "lr": bert_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": bert_no_decay,
                "lr": bert_lr,
                "weight_decay": 0.0,
            },
            {
                "params": head_decay,
                "lr": head_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": head_no_decay,
                "lr": head_lr,
                "weight_decay": 0.0,
            },
        ]
    )
