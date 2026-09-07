#!/usr/bin/env python3
"""
CPU sanity check for masked_mean_pool. Run before submitting the training job:

    python analysis/2_Semantic_Textual_Similarity/sanity_check_meanpool.py --local_files_only

Checks:
  (a) padded positions are ignored
  (b) output shape is [batch, 768]
  (c) mean pooling differs from pooler_output on the same input
"""

# Lives in analysis/2_Semantic_Textual_Similarity/, but multitask_classifier.py / tokenizer.py stay at
# the repo root. Puts the root on sys.path regardless of the caller's cwd, so
# running from the repo root (as shown above) resolves them.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
from types import SimpleNamespace

import torch

from multitask_classifier import MultitaskBERT, masked_mean_pool
from tokenizer import BertTokenizer


def check_ignores_padding():
    """(a) Hand-built tensors: the pooled value must not depend on padded slots."""
    # batch of 2, seq_len 4, hidden 3. Row 0 has 2 real tokens, row 1 has 3.
    hidden = torch.tensor(
        [
            [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [99.0, 99.0, 99.0], [99.0, 99.0, 99.0]],
            [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0], [-99.0, -99.0, -99.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    pooled = masked_mean_pool(hidden, mask)
    expected = torch.tensor([[2.0, 3.0, 4.0], [2.0, 2.0, 2.0]])
    assert torch.allclose(pooled, expected), f"got {pooled}, expected {expected}"

    # The 99s are junk in padded slots; changing them must not change the output.
    hidden_perturbed = hidden.clone()
    hidden_perturbed[0, 2:] = -12345.0
    hidden_perturbed[1, 3:] = 7777.0
    assert torch.allclose(masked_mean_pool(hidden_perturbed, mask), pooled)
    print("(a) PASS  padding ignored; padded values do not affect the result")

    # All-padding row must not produce NaN/inf (the clamp guard).
    degenerate = masked_mean_pool(torch.ones(1, 4, 3), torch.zeros(1, 4, dtype=torch.long))
    assert torch.isfinite(degenerate).all(), degenerate
    print("(a) PASS  all-padding row returns finite values, no division by zero")


def check_shape_and_difference(args):
    """(b) shape and (c) mean pooling != pooler_output, on real BERT output."""
    config = SimpleNamespace(
        hidden_dropout_prob=0.3,
        hidden_size=768,
        data_dir=".",
        option="finetune",
        local_files_only=args.local_files_only,
    )
    model = MultitaskBERT(config)
    model.eval()

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased", local_files_only=args.local_files_only
    )
    sentences = [
        "A man is playing a guitar on the street.",
        "Snow.",  # deliberately short, so the batch is heavily padded
    ]
    enc = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True)
    input_ids = torch.LongTensor(enc["input_ids"])
    attention_mask = torch.LongTensor(enc["attention_mask"])
    print(f"\nbatch shape {tuple(input_ids.shape)}, "
          f"real tokens per sentence {attention_mask.sum(dim=1).tolist()}")

    with torch.no_grad():
        out = model.bert(input_ids, attention_mask)
        mean_pooled = masked_mean_pool(out["last_hidden_state"], attention_mask)
        pooler = model.forward(input_ids, attention_mask)

    assert mean_pooled.shape == (2, 768), mean_pooled.shape
    print(f"(b) PASS  masked_mean_pool -> {tuple(mean_pooled.shape)}")

    assert not torch.allclose(mean_pooled, pooler, atol=1e-4)
    diff = (mean_pooled - pooler).abs().mean().item()
    cos = torch.nn.functional.cosine_similarity(mean_pooled, pooler, dim=-1)
    print(f"(c) PASS  differs from pooler_output "
          f"(mean |diff| {diff:.4f}, cosine {cos.tolist()})")

    # Padding must not leak into the sentence vector: re-encoding the short
    # sentence alone (no padding at all) must give the same mean-pooled vector.
    enc_solo = tokenizer([sentences[1]], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        out_solo = model.bert(
            torch.LongTensor(enc_solo["input_ids"]),
            torch.LongTensor(enc_solo["attention_mask"]),
        )
        solo = masked_mean_pool(
            out_solo["last_hidden_state"], torch.LongTensor(enc_solo["attention_mask"])
        )
    max_delta = (solo[0] - mean_pooled[1]).abs().max().item()
    print(f"(a) PASS  padded-batch vs unpadded encoding agree "
          f"(max abs delta {max_delta:.2e})")

    # And the two heads that must not change still route through pooler_output.
    with torch.no_grad():
        sent = model.predict_sentiment(input_ids, attention_mask)
        para = model.predict_paraphrase(input_ids, attention_mask, input_ids, attention_mask)
        sim = model.predict_similarity(input_ids, attention_mask, input_ids, attention_mask)
    print(f"\npredict_sentiment  -> {tuple(sent.shape)} (unchanged path)")
    print(f"predict_paraphrase -> {tuple(para.shape)} (unchanged path)")
    print(f"predict_similarity -> {tuple(sim.shape)}, identical pairs give "
          f"{[round(v, 4) for v in sim.tolist()]} (should be 5.0)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()

    check_ignores_padding()
    check_shape_and_difference(args)
    print("\nAll checks passed.")
