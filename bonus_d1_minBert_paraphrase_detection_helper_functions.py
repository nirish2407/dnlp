import torch
import numpy as np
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
