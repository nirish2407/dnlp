#!/usr/bin/env python3

"""
Export the submitted STS checkpoint's BERT weights to a Hugging Face-ready
folder: model.safetensors + config.json + a model card (README.md).

Only bert.* is exported. This checkpoint's STS head is a parameter-free
cosine (see multitask_classifier.py's predict_similarity, sts_mode="cosine"),
so there is no separate head to ship -- the encoder weights plus the pooling
recipe in the model card are everything needed to reproduce a score.

Writes into hf_export/<repo_name>/, which is gitignored on purpose: weights
and cards are built here and published from here, nothing of this belongs in
git. Push it yourself with your own Hugging Face account:

    huggingface-cli login
    python analysis/2_Semantic_Textual_Similarity/export_hf.py \
        --checkpoint models/finetune-4-5e-06-sts-fromNLI-unfrozen-warmup.pt \
        --repo_name minbert-sts-nli-meanpool
    python -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('minbert-sts-nli-meanpool', repo_type='model', exist_ok=True)
api.upload_folder(folder_path='hf_export/minbert-sts-nli-meanpool',
                   repo_id='<your-username>/minbert-sts-nli-meanpool')
"
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json

import torch
from safetensors.torch import save_file

DEV_PEARSON = 0.7432
DEV_SPEARMAN = 0.7457
SEED_TABLE = [
    (11711, 0.7432, 0.7457),
    (2026, 0.7436, 0.7460),
    (42, 0.7388, 0.7411),
]


def export_weights(checkpoint_path, out_dir):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    bert_state = {
        k[len("bert."):]: v.contiguous().clone()
        for k, v in saved["model"].items()
        if k.startswith("bert.")
    }
    os.makedirs(out_dir, exist_ok=True)
    save_file(bert_state, os.path.join(out_dir, "model.safetensors"))
    print(f"Wrote {len(bert_state)} tensors to {out_dir}/model.safetensors")
    return saved


def write_config(saved, out_dir):
    config = saved["model_config"]
    args = saved.get("args")
    recipe = {}
    if args is not None:
        a = vars(args)
        recipe = {
            "task": a.get("task"),
            "option": a.get("option"),
            "epochs": a.get("epochs"),
            "lr": a.get("lr"),
            "batch_size": a.get("batch_size"),
            "seed": a.get("seed"),
            "patience": a.get("patience"),
            "warmup_steps": a.get("warmup_steps"),
            "weight_decay": a.get("weight_decay"),
            "bert_dropout": a.get("bert_dropout"),
            "freeze_bert_layers": a.get("freeze_bert_layers"),
            "readout_layer": a.get("readout_layer"),
            "init_from_checkpoint": a.get("init_from_checkpoint"),
        }
    out = {
        "architectures": ["BertModel"],
        "model_type": "bert",
        "base_model": "bert-base-uncased",
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "hidden_dropout_prob": getattr(config, "hidden_dropout_prob", None),
        "sts_pooling": "masked mean over last_hidden_state (including [CLS]/[SEP])",
        "sts_readout": "cosine((pool1, pool2)) rescaled from [-1,1] to [0,5]",
        "training_recipe": recipe,
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_dir}/config.json")


def write_model_card(out_dir, repo_id):
    seed_rows = "\n".join(
        f"| {seed} | {p:.4f} | {s:.4f} |" for seed, p, s in SEED_TABLE
    )
    mean_p = sum(p for _, p, _ in SEED_TABLE) / len(SEED_TABLE)
    mean_s = sum(s for _, _, s in SEED_TABLE) / len(SEED_TABLE)
    card = f"""---
license: apache-2.0
base_model: bert-base-uncased
tags:
  - bert
  - sentence-similarity
  - semantic-textual-similarity
  - sts
---

# {repo_id}

A `bert-base-uncased` encoder fine-tuned in two stages for Semantic Textual
Similarity (STS-B style regression, labels in [0, 5]):

1. **NLI pretraining.** The bi-encoder is first trained as a Siamese sentence
   encoder on the combined SNLI + MultiNLI entailment task (942,069 train
   pairs), giving it a head start at telling semantically related sentences
   apart before ever seeing an STS label.
2. **STS fine-tuning.** The NLI-pretrained encoder is then fine-tuned on the
   STS training set: all layers unfrozen, lr 5e-6, batch size 32, 100-step
   linear warmup, weight decay 0.05, dropout 0.2, up to 4 epochs with
   early-stopping patience 2.

**Scoring.** There is no learned similarity head. A sentence is represented by
masked mean pooling over `last_hidden_state` (including the [CLS]/[SEP]
positions), and the similarity score is the cosine of the two sentence
vectors, rescaled from [-1, 1] to [0, 5]:

```python
score = (cosine_similarity(mean_pool(s1), mean_pool(s2)) + 1) * 2.5
```

Mean pooling was chosen over the [CLS]/pooler-output representation because it
outperformed CLS at every layer in a pooling-strategy sweep on this project's
STS dev set.

## Results (STS-B dev set)

| Seed | Pearson | Spearman |
|---|---|---|
{seed_rows}
| **mean (n=3)** | **{mean_p:.4f}** | **{mean_s:.4f}** |

The seed=11711 checkpoint published here (Pearson {DEV_PEARSON:.4f}, Spearman
{DEV_SPEARMAN:.4f}) is the one submitted for this project; report the 3-seed
mean above, not the single-seed number, as the figure the method should be
judged on -- std over 3 seeds is a rough sense of spread, not a precise
estimate.

## Usage

This checkpoint stores only the BERT encoder (`bert.*`); there is no separate
classification head to load. To reproduce the pooling/scoring exactly, use
this project's `bert.BertModel` and `multitask_classifier.masked_mean_pool`
(https://github.com/nirish2407/dnlp), or replicate the same masked mean
pooling + cosine recipe with any BERT loader.

## Training details

See `config.json` in this repository for the full recorded training recipe
(learning rate, epochs, dropout, warmup, weight decay, and the NLI checkpoint
this model was initialised from), and the STS section of the project README
(https://github.com/nirish2407/dnlp) for the full experimental writeup,
including the ablations that motivated each choice (NLI-pretraining control
run, pooling-strategy sweep, layer-wise readout analysis, and a residualized
probe checking the gains are not just lexical overlap).
"""
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    print(f"Wrote {out_dir}/README.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--repo_name", type=str, required=True)
    parser.add_argument("--out_root", type=str, default="hf_export")
    args = parser.parse_args()

    out_dir = os.path.join(args.out_root, args.repo_name)
    saved = export_weights(args.checkpoint, out_dir)
    write_config(saved, out_dir)
    write_model_card(out_dir, args.repo_name)
    print(f"\nDone. Review {out_dir}/ then push it with your own Hugging Face account.")


if __name__ == "__main__":
    main()
