# STS Analysis Walkthrough

A complete technical account of the BERT/STS analysis pipeline in this repository:
what each script does line by line, what each experiment asked, what the numbers
actually are, and what they do and do not license us to claim.

---

## 0. Preliminaries

### 0.1 Filename corrections

Two scripts are referred to elsewhere by names that do not exist in the repo:

| Referred to as | Actual file |
|---|---|
| `pooling_grid.py` | `pooling_geometry_analysis.py` |
| `residual_probe.py` | `residualized_probe_analysis.py` |

This document uses the real filenames throughout.

### 0.1a Everything moved into `analysis/2_Semantic_Textual_Similarity/`

Since the sections below were first written, the whole STS codebase was
reorganized to match the numbered-folder convention the rest of the team uses
on `main` (`analysis/3_Quora_Paraphrase_Detection/`, etc.). The mapping, for
every path this document mentions:

| Old path | New path |
|---|---|
| repo root (`layer_analysis.py`, `pooling_geometry_analysis.py`, etc.) | `analysis/2_Semantic_Textual_Similarity/` |
| `results/` | `analysis/2_Semantic_Textual_Similarity/diag/` (JSON/txt/npz) and `analysis/2_Semantic_Textual_Similarity/plots/` (PNGs) |
| repo-root SLURM scripts (`run_sts_*.sh`, `run_nli_pretrain.sh`, ...) | `scripts/2_Semantic_Textual_Similarity/` |

`bert.py`, `multitask_classifier.py`, `tokenizer.py`, `optimizer.py`,
`datasets.py` stayed at the repo root — every script under
`analysis/2_Semantic_Textual_Similarity/` puts the repo root on `sys.path` at
import time so `python analysis/2_Semantic_Textual_Similarity/<script>.py`
from the repo root resolves them regardless of caller cwd. This document keeps
using the un-prefixed filenames below (`layer_analysis.py` rather than the
full path) for readability; assume the new location everywhere.

### 0.2 What is and is not in this repository

Not everything discussed in the project has a corresponding script. Being precise
about this matters, because a number without a reproducible source is not evidence.

| Item | Status |
|---|---|
| Layer-wise cosine analysis | `layer_analysis.py`, results in `diag/` |
| Pooling × layer × representation grid | `pooling_geometry_analysis.py`, results in `diag/` |
| Lexical overlap baseline (plain Jaccard) | `lexical_baseline_check.py`, results in `diag/` |
| Content-word Jaccard baseline | inside `residualized_probe_analysis.py` |
| Punctuation-stripped-only baseline | **does not exist** — see §2.3 |
| Plain + residualized probe | `residualized_probe_analysis.py`, results in `diag/` |
| Random-init control | `--random_init` flag on the above, results in `diag/` |
| Random-projection-of-bag-of-words check | **no script** — run ad hoc, see §2.6 |
| Multi-feature lexical regressor (Pearson 0.6998) | **no script** — run ad hoc, see §2.3 |
| Linear alignment probe + rank sweep | `linear_alignment_probe.py`, results in `diag/` |
| Mean-pooling retrain | done (job 15499183), see §2.8 |
| NLI dataset preprocessing (SNLI + MultiNLI → CSV) | `preprocess_nli.py`, see §1.8, §2.13 |
| NLI bi-encoder pretraining | `nli_pretrain.py`, see §1.9, §2.13 |
| Paired bootstrap CIs (general purpose, any two checkpoints) | `residual_bootstrap.py`, results in `diag/`, see §1.10 |
| Seed-stability checks | `compare_seeds.py`, see §1.11, §2.10, §2.15 |
| Post-hoc mean-centering (and, per checkpoint, the raw-vs-centered decision) | `apply_centering.py`, results in `diag/`, see §1.12 |
| Hugging Face export of the submitted checkpoint | `export_hf.py`, see §1.13, §2.16 |
| The `bert_dropout` regularization bug and its fix | fixed in `multitask_classifier.py`, see §2.9 |
| Two-stage NLI-pretrained model (the project's best) | `fromNLI-unfrozen-warmup`, see §2.13 |
| Control run isolating recipe from checkpoint | `control-newrecipe`, see §2.14 |
| Re-lexicalization finding (fine-tuning moves layers *toward* word overlap) | uses `residualized_probe_analysis.py`'s existing grid, see §2.11 |

Anything marked "no script" is reported below with its method described in full,
but it is not currently reproducible by running anything in the repo. If those
numbers are going into a report, they need to be turned into committed scripts
first.

### 0.3 Conventions used everywhere

**Layer indexing.** `bert.py`'s `encode()` appends to `all_hidden_states` *after*
each transformer block:

```python
for i, layer_module in enumerate(self.bert_layers):
    hidden_states = layer_module(hidden_states, extended_attention_mask)
    if output_hidden_states:
        all_hidden_states.append(hidden_states)
```

So `hidden_states[0]` is the output of block 1, and `hidden_states[11]` is the
output of block 12. The list has length 12, **not 13** — the embedding-layer
output (before any transformer block) is never captured. Every analysis script
converts to a 1-indexed "layer number" by adding 1, so "layer 1" in every JSON
and plot means "after the first transformer block."

This is a real gap: the embedding layer is a natural baseline (it is literally a
bag of subword vectors plus position), and several findings below would be
sharper if we could compare against it. See §5.

**Preprocessing.** All scripts run sentences through `preprocess_string`
(`datasets.py:20`):

```python
def preprocess_string(s):
    return " ".join(
        s.lower().replace(".", " .").replace("?", " ?")
         .replace(",", " ,").replace("'", " '").split()
    )
```

It lowercases and splits `.`, `?`, `,`, `'` off as separate whitespace tokens.
This matters more than it looks: the lexical baselines tokenize on whitespace,
so **punctuation marks become their own tokens and are counted in the Jaccard
overlap**. Two sentences that both end in a period share that token. See §2.3.

**Evaluation split.** Every script evaluates on `data/sts-similarity-dev.csv`
(1,430 pairs) and, where fitting is involved, fits on
`data/sts-similarity-train.csv` (5,719 pairs). The two share no `id` values.
The test set is never touched by any analysis script.

**Model modes.** Every analysis script calls `bert.eval()` and wraps encoding in
`torch.no_grad()`. Both are necessary and for different reasons: `eval()` disables
the dropout in `BertSelfAttention` and `BertLayer` (with dropout active, the same
sentence would encode differently on every call, injecting noise into every
correlation), and `no_grad()` suppresses the autograd graph, which is pure memory
savings since nothing here is being trained. Where a probe *is* fit, the fitting
happens in scikit-learn or in a separate small `nn.Module`, never through BERT.

---

## Part 1 — Code walkthrough

### 1.1 `bert.py` — what the STS pipeline actually reads out

#### The attention function

```python
def attention(self, key, query, value, attention_mask):
    scores = torch.matmul(query, key.transpose(-1, -2))
    scores = scores / math.sqrt(self.attention_head_size)
    scores = scores + attention_mask
    attn_probs = F.softmax(scores, dim=-1)
    attn_probs = self.dropout(attn_probs)
    context = torch.matmul(attn_probs, value)
    context = context.transpose(1, 2).contiguous()
    bs, seq_len = context.shape[:2]
    context = context.view(bs, seq_len, self.all_head_size)
    return context
```

Shapes, step by step. `transform()` has already produced `query`, `key`, `value`
each of shape `[bs, 12, seq_len, 64]` — batch, heads, positions, head dimension
(768 / 12 = 64).

- `key.transpose(-1, -2)` → `[bs, 12, 64, seq_len]`, so the matmul contracts over
  the head dimension and gives `scores` of `[bs, 12, seq_len, seq_len]`.
  `scores[b, h, i, j]` is how much position `i` attends to position `j` in head `h`.
- Dividing by `sqrt(64) = 8` is the scaled part of scaled dot-product attention.
  Without it, the dot products grow with head dimension, the softmax saturates,
  and gradients vanish.
- `scores + attention_mask` is the masking. `attention_mask` arriving here is the
  *extended* mask from `get_extended_attention_mask`, shape `[bs, 1, 1, seq_len]`,
  holding `0.0` at real tokens and a large negative number at padding. It
  broadcasts across the head and query dimensions, so every query position gets
  the same penalty added to its key scores. After softmax, padding keys receive
  ~0 probability. Note the sign convention is the opposite of the raw
  `attention_mask` used for pooling, where 1 means "real" — a recurring source of
  confusion in this codebase.
- `attn_probs` dropout is unusual (it drops normalized attention weights, so rows
  no longer sum to 1) but is what the original transformer does, and is inactive
  under `eval()`.
- `context = matmul(attn_probs, value)` → `[bs, 12, seq_len, 64]`.
- `transpose(1, 2)` → `[bs, seq_len, 12, 64]`. `.contiguous()` is required because
  `view()` needs a contiguous memory layout and the transpose only changed strides.
- `view(bs, seq_len, 768)` concatenates the heads back together.

The one thing to notice for our purposes: **padding is masked in attention**, so
a real token's hidden state does not depend on how much padding follows it. This
is what makes the padding-invariance check in `sanity_check_meanpool.py` pass to
1.2e-06 rather than exactly 0 (the residual difference is float non-determinism
in the matmul, not leakage).

#### `pooler_output` vs `last_hidden_state`

```python
sequence_output = self.encode(embedding_output, attention_mask=attention_mask)
first_tk = sequence_output[:, 0]
first_tk = self.pooler_dense(first_tk)
first_tk = self.pooler_af(first_tk)
outputs = {"last_hidden_state": sequence_output, "pooler_output": first_tk}
```

- `last_hidden_state`: `[bs, seq_len, 768]`, the raw output of block 12.
- `pooler_output`: `[bs, 768]`, the `[CLS]` position of block 12 pushed through a
  learned dense layer and a **tanh**.

These are three different things and the project has used all three, which is a
frequent source of number mismatches:

| Readout | Where used | Dev Pearson |
|---|---|---|
| `pooler_output` (CLS → dense → tanh) | original `predict_similarity` | 0.4636 |
| raw `hidden_states[11][:, 0]` (CLS, no pooler) | `layer_analysis.py` L12 | 0.6177 |
| mean over `last_hidden_state` | new `predict_similarity` | 0.681 |

**The 0.4636 and 0.6177 are both "layer 12 CLS" and they differ by 0.15 purely
because of the pooler head.** Any statement of the form "CLS at layer 12 gets X"
must say which of the two it means. The `pooler_dense` weights come from
pretraining's next-sentence-prediction objective, and `tanh` saturates, compressing
whatever spread the raw CLS had.

### 1.2 `multitask_classifier.py` — the STS path

#### `masked_mean_pool`

```python
def masked_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)  # [batch, seq_len, 1]
    summed = (hidden_states * mask).sum(dim=1)                   # [batch, hidden_size]
    counts = mask.sum(dim=1).clamp(min=1e-9)                     # [batch, 1]
    return summed / counts
```

`unsqueeze(-1)` turns `[batch, seq_len]` into `[batch, seq_len, 1]` so it
broadcasts against `[batch, seq_len, 768]` — every one of the 768 channels at a
padded position is multiplied by 0. `.to(hidden_states.dtype)` matters under mixed
precision: an integer mask would silently upcast the product.

`sum(dim=1)` collapses the sequence axis. `counts` is the number of real tokens
per example, shape `[batch, 1]`, which broadcasts across the 768 channels in the
division.

The `clamp(min=1e-9)` guards the all-padding row. In this pipeline that row cannot
occur — every sequence has at least `[CLS]` and `[SEP]` — but without the clamp
the function would return NaN, and a single NaN propagates through the cosine, the
MSE, and the backward pass, silently destroying the whole training run. It is cheap
insurance against a class of bug that is very hard to diagnose after the fact.

**Design decision worth noting:** this averages over `[CLS]` and `[SEP]` as well as
content tokens. `pooling_geometry_analysis.py` also measures a `mean_no_special`
variant that excludes them, and on the finetuned checkpoint it is marginally better
(0.7020 vs 0.6954 at layer 11–12). The margin is 0.007 on 1,430 examples, which is
well inside noise; plain `mean` was chosen for simplicity.

#### `predict_similarity`

```python
out1 = self.bert(input_ids_1, attention_mask_1)
out2 = self.bert(input_ids_2, attention_mask_2)
pool1 = masked_mean_pool(out1["last_hidden_state"], attention_mask_1)
pool2 = masked_mean_pool(out2["last_hidden_state"], attention_mask_2)
cos_sim = F.cosine_similarity(pool1, pool2, dim=-1)
return (cos_sim + 1) * 2.5
```

Both sentences go through the encoder **independently** — this is a bi-encoder,
not a cross-encoder. The two sentences never attend to each other. That is a
significant architectural constraint: any interaction between them has to be
expressed as a geometric relationship between two fixed vectors. A cross-encoder
(concatenating the pair into one sequence) would almost certainly score higher but
would not produce reusable sentence embeddings.

`F.cosine_similarity(..., dim=-1)` gives `[batch]`, one scalar per pair. The affine
map `(cos + 1) * 2.5` sends `[-1, 1]` → `[0, 5]` to match the label range, because
the loss is `F.mse_loss` against raw gold scores.

**The range problem.** Pearson correlation is invariant to affine transformations,
so this scaling cannot by itself cap the metric. But it interacts badly with MSE.
From `results/pooling_geometry_finetuned.json`, mean-pooled cosines have
`cosine_mean` ≈ 0.84 and `cosine_std` ≈ 0.09, so predictions start life squeezed
into roughly `[4.1, 5.0]` while targets span `[0, 5]`. Early training is therefore
dominated by pushing the cosine distribution apart rather than by learning correct
ordering. Two alternatives, neither implemented: a learnable scale and shift on the
cosine, or normalizing the gold scores to `[-1, 1]` and regressing cosine directly.

---
### 1.3 `layer_analysis.py`

**Purpose.** For each of the 12 layers, take the `[CLS]` hidden state of each
sentence, cosine them, and correlate against gold. Inference only.

**`STSDataset` / `collate_fn`.** A minimal `Dataset` returning
`(sent1, sent2, gold)` triples. The collate function tokenizes the two sides
*separately*:

```python
encoding1 = tokenizer(sent1, return_tensors="pt", padding=True, truncation=True)
encoding2 = tokenizer(sent2, return_tensors="pt", padding=True, truncation=True)
```

Two separate encodings means the two sides are padded to *different* lengths — the
`sentence1` batch to the longest sentence1, `sentence2` to the longest sentence2.
This is fine because they are encoded in separate forward passes and pooling is
mask-aware. Labels become a `DoubleTensor`; scipy's `pearsonr` works on plain
lists anyway, so the dtype is cosmetic.

**`load_bert_model`.** The important part:

```python
bert_state_dict = {
    k[len("bert."):]: v for k, v in saved["model"].items() if k.startswith("bert.")
}
bert.load_state_dict(bert_state_dict)
```

The checkpoint stores a whole `MultitaskBERT`, whose keys look like
`bert.bert_layers.0.query.weight`, `sentiment_classifier.weight`, etc. We want a
bare `BertModel`, so we filter to keys beginning with `bert.` and strip that
prefix. Filtering rather than loading the whole thing is deliberate: the
task-specific heads are irrelevant to a representation analysis, and their names
have changed across versions of `MultitaskBERT`, so a strict `load_state_dict` on
the full object would break on old checkpoints.

Note this loads the checkpoint's BERT weights into a model constructed by
`BertModel.from_pretrained("bert-base-uncased")`. The `from_pretrained` call is
doing nothing except building the right architecture and config; every weight is
then overwritten. Slightly wasteful, harmless.

**`compute_layerwise_similarities`.**

```python
out1 = bert(token_ids_1, attention_mask_1, output_hidden_states=True)
for layer_idx in range(NUM_LAYERS):
    cls_1 = out1["hidden_states"][layer_idx][:, 0]   # [batch, 768]
    cls_2 = out2["hidden_states"][layer_idx][:, 0]
    cos_sim = F.cosine_similarity(cls_1, cls_2, dim=-1)   # [batch]
```

`hidden_states[layer_idx]` is `[batch, seq_len, 768]`; `[:, 0]` selects position 0,
`[CLS]`, giving `[batch, 768]`. One forward pass per sentence yields all 12 layers,
which is why this is cheap.

`.cpu().tolist()` moves off GPU and accumulates into Python lists. For 1,430 pairs
× 12 layers this is fine; for a larger set, accumulating tensors and concatenating
once would be better.

**`compute_pearson_per_layer` and the regime split.** The regime code recomputes
Pearson within gold-score bands:

```python
if high == max_score:
    indices = [i for i, s in enumerate(gold_scores) if low <= s <= high]
else:
    indices = [i for i, s in enumerate(gold_scores) if low <= s < high]
```

Half-open intervals so that a score of exactly 2.0 lands in exactly one bin, with
the top bin closed on the right so 5.0 is not dropped. Correct as written.

**Serious statistical caveat.** Correlations computed within a restricted range of
the outcome variable are *mechanically* attenuated — this is classic range
restriction, not necessarily a property of the model. Splitting 1,430 pairs into
bands of 462/651/317 both restricts the range of `y` and shrinks `n`. So the
finding that within-band Pearson collapses to 0.14–0.22 **cannot be read directly
as "the model cannot discriminate among similar pairs."** Some of that drop would
appear even for a very good model. The honest version of the claim requires a
comparison: the lexical baseline in the same bands scores 0.508 / 0.335 / 0.232
(ad hoc, §2.3), which *is* higher than the model's 0.246 / 0.143 / 0.137 under
identical restriction — so the relative statement survives even though the
absolute one does not. This comparison is not currently in any script.

**Design decision: Pearson here, Spearman elsewhere.** This script reports Pearson
only. `pooling_geometry_analysis.py` and `residualized_probe_analysis.py` report
both, and the latter declares Spearman primary. Pearson is what the course
leaderboard uses and is sensitive to getting the *shape* of the relationship right;
Spearman only cares about ordering and is robust to the fact that cosine is a
bounded, non-linear function of whatever the underlying semantic distance is. Both
are defensible; mixing them across scripts is not, and it means numbers from
different JSONs cannot be compared without checking which metric they are.

### 1.4 `pooling_geometry_analysis.py`

**Purpose.** A full 12 layers × 4 poolings × 2 representations = 96-cell grid,
asking whether weak deep-layer STS performance is a property of the layer or of
how we read it out.

**`pool_layer`.** Four strategies, all mask-aware:

```python
mask = attention_mask.unsqueeze(-1).float()   # [batch, seq_len, 1]
```

- `cls`: `hidden_states[:, 0]`. No masking needed — position 0 is always real.
- `mean`: identical arithmetic to `masked_mean_pool`.
- `mean_no_special`: excludes `[CLS]` and `[SEP]`:

```python
no_special_mask = mask.clone()
no_special_mask[:, 0, :] = 0.0
seq_lengths = attention_mask.sum(dim=1).long()
no_special_mask[torch.arange(hidden_states.size(0)), seq_lengths - 1, :] = 0.0
```

`.clone()` is essential — without it this would mutate the caller's mask, which is
reused for the other three pooling methods in the same loop. The `[SEP]` index is
computed as `attention_mask.sum(dim=1) - 1`, i.e. the last real position. The
advanced-indexing line uses `torch.arange(batch)` as the row index and
`seq_lengths - 1` as the per-row column index, zeroing one position per example.
This assumes `[SEP]` is genuinely last, which holds as long as truncation still
appends it.

- `max`: `hidden_states.masked_fill(mask == 0, float("-inf")).max(dim=1).values`.
  The `-inf` fill is the subtle part. BERT does **not** guarantee that padding
  positions have zero or small hidden states — LayerNorm alone can give padding
  positions large activations. Filling with `-inf` rather than 0 guarantees padding
  can never win the max. The residual risk: an all-padding row would return `-inf`,
  which is impossible here for the same reason the mean-pool clamp never fires.

**Mean-centering, and why it is leakage-free.**

```python
def compute_train_means(bert, train_rows, tokenizer, device, batch_size):
    all_sentences = [r[0] for r in train_rows] + [r[1] for r in train_rows]
    pooled = encode_all_layers_pooled(bert, all_sentences, tokenizer, device, batch_size)
    return {key: emb.mean(dim=0, keepdim=True) for key, emb in pooled.items()}
```

One mean vector per `(layer, pooling)`, shape `[1, 768]`, computed over all 11,438
train sentences (both sides pooled together), then broadcast-subtracted from dev
embeddings. Two properties make this clean:

1. **No labels are used.** The mean is an unsupervised property of the sentence
   distribution. Even computing it on dev would not leak *label* information.
2. **It is computed on train only anyway**, so dev is untouched even by the
   unsupervised statistics. This is stricter than necessary and is the right call.

What centering does: BERT embeddings are famously anisotropic — they occupy a
narrow cone, so any two sentences have high cosine regardless of meaning.
Subtracting the global mean removes the shared component. The effect is visible in
`pooling_geometry_pretrained.json`: `layer1_cls_raw` has `cosine_mean` 0.9928 with
`cosine_std` 0.0117 (every pair looks identical), while `layer1_cls_centered` has
`cosine_mean` 0.7056 with `cosine_std` 0.3351. The spread is restored and Pearson
rises 0.0986 → 0.1433.

This is a *mean shift only*, not full whitening — it does not rescale or decorrelate
dimensions. Full whitening (BERT-flow / BERT-whitening style) would likely gain more
and is untested here. See §5.

**`encode_all_layers_pooled`** returns `{(layer, method): [N, 768]}` for all 48
combinations from a single pass over the sentences, accumulating per-batch chunks
on CPU and concatenating at the end. This function is imported by both
`residualized_probe_analysis.py` and `linear_alignment_probe.py`, which is why they
share exact tokenization and pooling semantics with this script — a good property,
since it means numbers across the three JSONs are commensurable.

**Output keying.** `f"layer{layer+1}_{method}_{representation}"`, e.g.
`layer11_mean_no_special_centered`. Layer numbers are 1-indexed in output, 0-indexed
in the internal dict. Every cross-script lookup has to respect this.

### 1.5 `lexical_baseline_check.py`

**Purpose.** Establish how much of a layer's gold correlation could be obtained by
counting shared words, and — more pointedly — whether each layer's cosine is
*itself* mostly a word-overlap detector.

**The baseline.**

```python
def jaccard_overlap(sent1, sent2):
    words1, words2 = set(sent1.split()), set(sent2.split())
    if not words1 and not words2:
        return 1.0
    return len(words1 & words2) / len(words1 | words2)
```

Whitespace tokens, set semantics (so repeated words count once), Jaccard =
|intersection| / |union|. Because `preprocess_string` has already split punctuation
into separate tokens, `.` and `,` participate in both sets. Two sentences that both
end with a period get credit for it. This inflates the baseline slightly and
non-uniformly (longer sentences dilute it less). The content-word variant in
`residualized_probe_analysis.py` removes punctuation and stopwords and scores
*higher* (0.6619 vs 0.5550 Pearson), so the punctuation contamination is not
carrying the result — but the two numbers are not interchangeable and appear in
different JSONs under the same-sounding name.

**The two correlations per layer.** This is the script's real contribution:

```python
r_gold, _ = pearsonr(per_layer_cos[layer], gold)
r_lex,  _ = pearsonr(per_layer_cos[layer], lexical_overlap)
```

`r_gold` is the usual "how good is this layer." `r_lex` asks a different question:
how much does this layer's cosine behave like a word-counter? A layer with high
`r_lex` is, whatever else it is doing, largely reproducing surface overlap.

**Limitation.** This script uses `[CLS]` pooling only, hard-coded — there is no
pooling argument. Given that §2.2 shows CLS is the worst readout by a wide margin,
the layer-wise `r_gold` values here are a lower bound, and the `r_lex` values
describe the CLS readout specifically, not the representation in general. The
equivalent numbers for mean pooling exist inside
`results/residual_probe_*.json` (`cos_vs_lexical_pearson`), computed against the
*content-word* baseline, so they answer a slightly different question again.

### 1.6 `residualized_probe_analysis.py`

**Purpose.** Separate "how much can be linearly decoded from the representation"
from "how much of that is not just word overlap."

**Content-word Jaccard.**

```python
words1 = {w for w in sent1.split() if w not in PUNCT and w not in STOPWORDS}
```

Stopwords are a hardcoded NLTK-style list (avoiding an NLTK dependency, which the
project rules forbid). Note the two guard cases differ: if *both* sides are empty
after filtering it returns 1.0 (two contentless sentences are maximally similar);
if only one is empty it returns 0.0. Defensible, and rare enough not to matter.

**The random-init control.**

```python
config, _ = BertConfig.from_pretrained("bert-base-uncased", ..., return_unused_kwargs=True)
config.name_or_path = "bert-base-uncased-random-init"
bert = BertModel(config)   # __init__ already calls self.init_weights()
```

This builds the same architecture with no pretrained weights. The manual
`name_or_path` assignment is needed because we are bypassing `from_pretrained`,
which normally sets it, and `BertPreTrainedModel.__init__` reads it. This control
is what makes the probe numbers interpretable at all — see §2.6.

**Probe features.**

```python
def build_probe_features(u, v):
    diff = torch.abs(u - v)
    return torch.cat([u, v, diff], dim=-1).numpy()
```

`[u, v, |u−v|]` → `[N, 2304]`. This is the InferSent/SBERT-standard feature set.

**Two design issues here worth stating plainly.**

*First, asymmetry.* STS is a symmetric relation — `sim(a, b) = sim(b, a)` — but
`[u, v, |u−v|]` is not symmetric in its arguments. The probe can learn different
weights for the first and second sentence, and nothing in the data forces the
learned function to be symmetric. Since the dataset lists each pair in one fixed
order, the probe can in principle exploit ordering artifacts. A symmetric
alternative (`[u+v, |u−v|, u⊙v]`) would remove this. Not tested.

*Second, capacity.* 2,304 features against 5,719 training pairs. This is precisely
why `RidgeCV` rather than `LinearRegression`: ordinary least squares in this
regime would fit substantial noise. `RidgeCV(alphas=np.logspace(-2, 4, 13))`
selects the L2 penalty by efficient leave-one-out cross-validation *within the
training set*, so dev is never consulted for hyperparameter selection.
`StandardScaler().fit(X_train)` then `.transform()` on both splits keeps the same
discipline — the scaler's mean and variance come from train only.

**Residualization.**

```python
lex_regressor = LinearRegression().fit(lex_train.reshape(-1, 1), y_train)
residual_train = y_train - lex_regressor.predict(lex_train.reshape(-1, 1))
residual_dev   = y_dev   - lex_regressor.predict(lex_dev.reshape(-1, 1))
```

Fit `gold ~ lexical_overlap` on train by OLS, then subtract that *same fitted line*
from both splits. Using the train-fitted line on dev (rather than refitting on dev)
is the correct choice: refitting would guarantee the dev residual is exactly
orthogonal to dev lexical overlap, which flatters the residual probe by
construction.

`LinearRegression` rather than `RidgeCV` here is right — it is one feature and
5,719 points, so there is nothing to regularize.

**What the residual probe measures.** It is fit on train residuals and evaluated
against dev residuals. A high score means the representation contains information
about human similarity judgments that a linear function of word overlap cannot
supply. A low score means that after you know the word overlap, the representation
adds little.

**Limitation.** The residualization is against a *single, linear* function of *one*
overlap feature. A model could easily encode a non-linear function of overlap, or
a different overlap statistic (IDF-weighted, character n-gram, length ratio), and
that would show up as "residual signal" here despite still being lexical. The
residual probe is therefore an **upper bound** on non-lexical signal, not a
measurement of it. Residualizing against the richer 9-feature lexical model from
§2.3 would tighten this considerably and has not been done.

### 1.7 `linear_alignment_probe.py`

**Purpose.** The plain probe is not a fair test of the "it's just a bad readout"
hypothesis, because `[u, v, |u−v|]` lets it compute asymmetric pairwise
interactions that cosine structurally cannot. This script asks the narrower
question: can a single linear map `W`, applied to each embedding independently and
read out with plain cosine — `cos(Wu, Wv)`, the exact deployed functional form —
recover what full finetuning achieved?

**`LinearMap`.**

```python
if rank is None:
    self.net = nn.Linear(hidden_size, hidden_size, bias=True)
    if identity_init:
        with torch.no_grad():
            self.net.weight.copy_(torch.eye(hidden_size))
            self.net.bias.zero_()
else:
    self.net = nn.Sequential(
        nn.Linear(hidden_size, rank, bias=False),
        nn.Linear(rank, hidden_size, bias=True),
    )
```

Identity initialization is the clever part. At epoch 0, `W = I` means
`cos(Wu, Wv) = cos(u, v)` exactly. Combined with the epoch-0 evaluation in the
training loop, this anchors the experiment: the fitted result can never be selected
worse than raw cosine *on the model-selection split*. So if the dev number comes
out below raw cosine, that is unambiguously overfitting rather than an optimization
failure — a genuinely useful property, because it removes "maybe you just didn't
train it well" as an explanation.

`torch.no_grad()` around the initialization prevents the in-place `copy_` and
`zero_` from being recorded by autograd, which would error on a leaf tensor
requiring grad.

The low-rank branch factorizes `W = B·A` with `A: 768→rank` (no bias) and
`B: rank→768` (bias). Identity cannot be represented exactly when `rank < 768`,
hence the guard.

**Training loop.**

```python
with torch.no_grad():
    wu0, wv0 = model(u_val), model(v_val)
    pred0 = (F.cosine_similarity(wu0, wv0, dim=-1) + 1) * 2.5
    best_val_loss = F.mse_loss(pred0, y_val).item()
best_state = copy.deepcopy(model.state_dict())
```

Epoch 0 is scored *before* any gradient step and seeded as the incumbent best. This
is what makes the identity anchor actually bind.

```python
for epoch in range(epochs):
    optimizer.zero_grad()
    wu, wv = model(u_fit), model(v_fit)
    cos = F.cosine_similarity(wu, wv, dim=-1)
    pred = (cos + 1) * 2.5
    loss = F.mse_loss(pred, y_fit)
    loss.backward()
    optimizer.step()
```

**This is full-batch gradient descent** — the entire fit split in one tensor, one
Adam step per epoch. With `epochs=300` and `patience=20`, that is at most 300
parameter updates and early stopping after 20 non-improving *steps*. That is a very
different optimization regime from minibatch SGD and is a plausible source of
underfitting on the harder configurations. It is not obviously wrong — full-batch
Adam on a convex-ish 590k-parameter problem with 5,147 examples is reasonable — but
it should be stated, and a minibatch variant is worth checking.

`copy.deepcopy(model.state_dict())` on every improvement is correct (a bare
reference would alias the live, still-mutating tensors) though it copies 2.4MB each
time. `model.train()` / `model.eval()` are no-ops here since `LinearMap` has no
dropout or batchnorm.

The MSE-on-`(cos+1)*2.5` loss deliberately mirrors `predict_similarity` exactly, so
the comparison is like-for-like.

**Split discipline.** The internal val split for early stopping is carved out of
*train*, via `np.random.RandomState(SEED).permutation`. STS dev is touched only for
the final number. Correct.

**`attach_reference_numbers` — read this carefully.**

```python
cell = probe_data["grid"].get(cell_key)
if cell is not None:
    results["plain_probe_spearman"] = cell["plain_probe_spearman"]
    results["residual_probe_spearman"] = cell["residual_probe_spearman"]
results["lexical_floor_spearman"] = probe_data["lexical_overlap_spearman"]
```

`plain_probe_spearman`, `residual_probe_spearman`, and `lexical_floor_spearman` in
every `linear_alignment_*.json` are **copied verbatim from
`results/residual_probe_{tag}.json`**. They are not measured by this script. This
is convenient for building one table, but it means those three keys in an alignment
JSON are stale if the probe script is rerun, and it means comparing
`aligned_cosine_spearman` (measured here) against `plain_probe_spearman` (imported)
is comparing across two different fitting procedures.

**A real confound in the rank sweep.**

```python
if args.identity_init and args.rank is not None:
    args.identity_init = False  # silently disable rather than crash sweeps
```

`--identity_init` defaults to `True`. So the full-rank run uses **identity init**,
and every low-rank run is silently switched to **random init**. The saved filenames
reflect this (`..._rank64_randominit_W.json`) but the effect is that
**rank and initialization vary together**. The full-rank result (0.4610 Pearson,
`linear_alignment_pretrained.json`) and the rank-64 result (0.4142,
`linear_alignment_pretrained_rank64_randominit_W.json`) differ in two ways at once,
so the sweep does not cleanly isolate the effect of rank. To fix: run full-rank with
`--no-identity_init` to get the matching random-init full-rank point. That run does
not currently exist in `diag/`.

### 1.8 `preprocess_nli.py`

Turns the raw SNLI + MultiNLI jsonl files (`dataset_new/`, ~500MB each, never
committed — see `.gitignore`) into two compact CSVs: `data/nli-train.csv`
(SNLI train + MultiNLI train combined, 942,069 pairs) and `data/nli-dev.csv`
(SNLI dev + MultiNLI dev_matched combined). Rows with `gold_label: "-"`
(no annotator consensus) are dropped in `read_jsonl`, which is standard
practice for these datasets and is logged (`dropped_nolabel` count printed per
file).

`LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}` is defined
here and imported by `nli_pretrain.py` rather than duplicated, so the label
encoding cannot drift between the two scripts.

**The naming trap this script exists partly to prevent.** `data/nli-dev.csv`
sounds like it could be confused with STS dev, and every docstring in both
this file and `nli_pretrain.py` says explicitly that it is not: it is used
only to pick the best NLI-pretraining checkpoint by NLI accuracy, never touched
by any STS evaluation.

### 1.9 `nli_pretrain.py`

Trains the NLI stage as a **bi-encoder**: `NLIBiEncoder.encode()` runs each
sentence through `BertModel` independently and mean-pools it
(`masked_mean_pool`, imported from `multitask_classifier.py` rather than
reimplemented). `forward()` then classifies `[u, v, |u-v|]` — the same feature
form `residualized_probe_analysis.py`'s probes use, which is a convenient
coincidence, not a dependency between the two scripts.

A cross-encoder (join the pair into one sequence, classify off the joint
`[CLS]`) would score higher on NLI itself, but produces no reusable per-sentence
vector — and a reusable vector is the entire reason this stage exists, since
the STS pipeline needs to encode two sentences independently and take their
cosine.

**Checkpoint compatibility is deliberate.** `save_checkpoint` writes the exact
shape `multitask_classifier.py`'s `save_model` writes: `saved["model_config"]`
as a `SimpleNamespace` with the same fields `MultitaskBERT.__init__` reads
(`bert_dropout=None, freeze_bert_layers=0, readout_layer=None` — all defaults,
since this stage never uses them), and `saved["model"]` with `bert.*`-prefixed
keys among the others. This means `pooling_geometry_analysis.py`'s checkpoint
loader and `multitask_classifier.py --init_from_checkpoint` can both consume
this file unmodified — the second is exactly how `nli_pretrain.py`'s output
feeds into STS fine-tuning (§2.13).

One epoch over 942,069 pairs (~29k steps at batch size 32) reaches 79.31%
accuracy on the NLI-dev monitoring set. `--epochs` defaults to 1 on the theory
that a single pass is already plenty of steps for the encoder to move — the
docstring on the flag says to bump it only if epoch 1's accuracy still looks
like it's climbing steeply, which it did not.

### 1.10 `residual_bootstrap.py`

A general-purpose paired bootstrap CI tool: given a set of checkpoint tags and
a metric, it resamples dev *examples* (not checkpoints) with replacement,
10,000 times by default, recomputing every condition's score on the same
resampled index set per replicate. That sharing is the entire point — see the
module docstring's explanation of why treating two correlations as
independent samples systematically overstates the uncertainty on their
difference, and why that overstatement would have been enough to call the
tunedC-vs-pretrained gap in §2.5 "indistinguishable from zero" rather than
correctly finding it real.

Reads `diag/residual_probe_preds_<tag>.npz`, which
`residualized_probe_analysis.py --dump_predictions` writes (that flag is off
by default — the dumps are ~7.6MB each and gitignored, see `.gitignore`'s
`analysis/2_Semantic_Textual_Similarity/diag/*.npz` rule). `bootstrap_cells`
verifies the ground-truth vectors match byte-for-byte across every tag's dump
before pairing them (`np.allclose(..., atol=1e-10)`), since a silent mismatch
— dumps generated from different data or a different
`--residualize_against` — would invalidate the whole pairing without erroring.

Reports both a per-condition CI and, if `--baseline` is one of the tags, a
paired-difference CI per contrast: `"DISTINGUISHABLE"` if the interval excludes
zero, `"not distinguishable"` otherwise. This is the tool behind every
`[+x, +y]` confidence interval quoted in §2.5, §2.11 and §2.15, and it is what
resolved the walkthrough's original open question 1 (§5): the bag-of-words
comparison is no longer an unquantified 0.002 margin, it goes through this
exact mechanism whenever it is rerun with the right tags.

**Explicit scope limit, stated in its own docstring.** This bootstrap resamples
dev examples with the probe fits held fixed. It answers "would this difference
survive a different draw of evaluation data," not "would it survive a different
training seed" — training-seed variance is a separate, usually larger, source
of noise, which is exactly why §2.10 and §2.15 run seed replicates as a
complementary check rather than treating a tight bootstrap CI as settling
everything.

### 1.11 `compare_seeds.py`

Loads a checkpoint's **full** `MultitaskBERT` (not just `bert.*`, unlike
`apply_centering.py`) and calls its own `predict_similarity` on STS dev — this
reproduces exactly what evaluation during training computed, including
`readout_layer` if the checkpoint was trained with one (relevant for
`tunedC_L11`, §2.12). Seed is read from `saved["args"].seed`, not
`model_config`, because `train_multitask` never copies `args.seed` into
`model_config` — it is used once, for `seed_everything()` before training
starts, so `getattr(model_config, "seed", None)` would silently return `None`
for every checkpoint regardless of its real seed.

**A caveat introduced by a later change, documented in the script's own
module docstring.** `predict_similarity` used to have a branch for
`pooler_output`-based (CLS) scoring; that branch was removed once mean pooling
proved better everywhere, so `predict_similarity` is now unconditionally mean
pooling. A checkpoint registered in `pooling_geometry_analysis.py`'s
`CHECKPOINT_REGISTRY` with `native_pooling != "mean"` — currently only
`part1` — would therefore be silently re-scored under today's mean pooling
instead of the CLS readout it actually trained and was originally reported
with, if evaluated through this script. `warn_if_pre_meanpool()` catches this
by cross-referencing the registry and prints a warning rather than failing
silently; it does not attempt to reproduce the old CLS path, since nothing in
this project needs `part1` re-scored, only warned about.

This is the tool behind every seed-replicate table: §2.10's `tunedC` three-seed
table, the `tunedC_L11` readout comparison in §2.12, and §2.15's
`fromNLI-unfrozen-warmup` three-seed table.

### 1.12 `apply_centering.py`

Applies BERT's anisotropy fix (§2.2's finding that subtracting a global mean
vector from pooled embeddings improves cosine correlation in all 96 grid
cells) to a trained checkpoint, without retraining. `mu` is estimated on the
STS **train** sentences only, unsupervised — no labels, no dev data — then
subtracted from dev/test embeddings before the cosine. It loads only
`bert.*` weights (like `pooling_geometry_analysis.py`, unlike
`compare_seeds.py`) and reads the checkpoint's own `pooling` from
`model_config`, defaulting to `"mean"` for checkpoints written before
`--pooling` existed.

**It decides for itself whether centering helps, per checkpoint, and writes
whichever is better.** `use_centered = cen_p >= raw_p` on dev; if centering
does not help, it prints a warning and writes the **raw** predictions instead.
This is exactly what caught the two-stage model's reversal: centering helped
every single-stage checkpoint but *hurt* `fromNLI-unfrozen-warmup` by 0.009
Pearson (§2.13), and the script's own decision logic is what kept that
checkpoint's canonical predictions uncentered without anyone having to notice
and intervene by hand. `--results_out` writes a JSON recording exactly which
choice was made and why (`used_centered`, `raw_pearson`, `centered_pearson`,
`delta_pearson`) — this is `diag/final_submitted_model.json` for the
submitted checkpoint, and `diag/centering_<tag>.json` for every checkpoint
this project ever centered.

### 1.13 `export_hf.py`

Exports a checkpoint's `bert.*` weights (only — there is no separate STS head
to ship, since scoring is a parameter-free cosine, §1.2) to a Hugging
Face-ready folder: `model.safetensors`, `config.json` recording the full
training recipe read off `saved["args"]`, and a model card. Writes into
`hf_export/<repo_name>/`, gitignored on purpose — weights and cards are built
and published from outside the repo, mirroring the convention the QQP and
Bonus D.2 owners already used for their own submitted models. Nothing here
retrains or re-evaluates anything; it is packaging only, and the exported
weights were checked to reload byte-for-byte identical to the source
checkpoint before publishing (`torch.equal` on every tensor, zero
mismatches).

---
## Part 2 — Experiment by experiment

### 2.1 Layer-wise cosine similarity

**The question.** The baseline `predict_similarity` reads out the last layer. Is
that the right layer? Does finetuning change *where* the similarity information
lives, or only how much there is?

**The method.** `layer_analysis.py`, run twice — once with `--pretrained_only`
(raw `bert-base-uncased`), once with `--checkpoint models/finetune-10-1e-05-sts.pt`.
For all 1,430 dev pairs, `[CLS]` cosine at each of 12 layers, Pearson against gold.
Additionally, Pearson recomputed within three gold-score bands.

**Artifacts.**
- `results/layer_analysis_pretrained.json`, `results/layer_analysis.json`
- `results/layer_analysis_plot_pretrained.png`, `results/layer_analysis_plot.png`
- `results/layer_analysis_before_after.png` — the one to actually look at.
  X axis: layer 1–12. Y axis: Pearson with gold. Circles = pretrained, squares =
  finetuned. Read the *gap between the curves* on the right-hand side.

**The result** (`correlations_per_layer`):

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pretrained | .099 | .145 | .119 | **.349** | .332 | .265 | .221 | .189 | .200 | .193 | .215 | .201 |
| Finetuned | .106 | .169 | .155 | .496 | .469 | .396 | .375 | .359 | .433 | .480 | .542 | **.618** |

Regime split, finetuned: low band (n=462) best layer 12 at 0.494; medium (n=651)
layer 12 at 0.222; high (n=317) layer 12 at 0.218.

**The interpretation.** Two clean findings and one that needs care.

Clean: *pretrained BERT's CLS peaks in the middle of the network* (layer 4, 0.349)
and gets **worse** toward the top, ending at 0.201. The last layer is the worst
place to read a pretrained CLS for similarity. Clean: *finetuning reshapes this
entirely* — the curve becomes monotonically increasing after layer 8 and the
maximum moves to layer 12. Finetuning does not uniformly improve all layers; it
specifically builds a similarity signal in the upper layers, where the pretrained
model had none.

Needs care: the regime split. As set out in §1.3, within-band correlations are
mechanically attenuated by range restriction, so 0.218 in the high band is not
directly comparable to 0.618 overall and does not by itself demonstrate a model
deficiency.

**What it ruled out.** "Layer 12 is the natural readout site" — false for
pretrained BERT. Also "finetuning is a uniform improvement" — false; layers 1–3
barely move (.099→.106, .145→.169, .119→.155).

**What it opened up.** Layer 12 pretrained CLS scores 0.201, but the sentences
clearly contain more information than that. Is the information absent from layer
12, or present but unreadable by cosine on `[CLS]`? That is a question about the
*readout*, and it motivates 2.2.

### 2.2 The pooling grid

**The question.** Is weak deep-layer performance a property of the layer, or of
`[CLS]` and of the anisotropy of the embedding space?

**The method.** `pooling_geometry_analysis.py`. 12 layers × {cls, mean,
mean_no_special, max} × {raw, centered}. Centering subtracts a single global mean
vector per cell, estimated unsupervised on 11,438 train sentences (§1.4). Pearson
and Spearman on dev, plus cosine distribution statistics per cell.

**Artifacts.**
- `results/pooling_geometry_pretrained.json`, `results/pooling_geometry_finetuned.json`
- `results/pooling_geometry_{tag}_heatmap.png` — two side-by-side heatmaps (raw
  left, centered right). Rows = pooling method, columns = layer 1–12, cell value
  and colour = Pearson. **Look first at the `cls` row versus every other row.**
  The hypothesis "the layer lacks information" predicts a whole column being dark;
  what you actually see is a single dark *row*.

**The result.** Pretrained:

| Pooling | L1 | L4 | L12 |
|---|---|---|---|
| cls / raw | .099 | .349 | .201 |
| cls / centered | .143 | .455 | .304 |
| mean / raw | **.607** | .528 | .505 |
| mean_no_special / centered | **.664** | .609 | .569 |
| max / raw | .645 | .581 | .524 |

Finetuned, best cells: `layer11_mean_no_special_centered` = **0.7020**,
`layer12_mean_no_special_centered` = 0.7008, `layer12_mean_centered` = 0.6954.
Worst cell in both models: `layer1_cls_raw` (.099 pretrained, .106 finetuned).

Cosine distribution, `layer12_cls_raw`: pretrained `cosine_mean` 0.8902 / `std`
0.0740; finetuned 0.6129 / 0.1970.

**The interpretation.** This is the strongest result in the project and it is
unambiguous. **Mean pooling at layer 1 of a model that has never seen an STS label
(0.607) beats CLS at layer 12 of the same model (0.201) by a factor of three, and
beats the finetuned model's CLS at layer 12 in the original pooler form (0.464).**
The information was there the whole time; `[CLS]` could not express it.

Centering helps in essentially every cell, and the cosine statistics say why: in
the finetuned model `layer1_cls_raw` has mean cosine 0.9926 with standard deviation
0.0112 (pretrained: 0.9928 / 0.0117) — every pair of sentences looks nearly
identical, so there is almost no signal to correlate with anything. Removing the
global mean restores the spread (finetuned centered: 0.6606 / 0.3485).

**What it ruled out.** Decisively: "deep layers lack similarity information." The
`mean` and `max` rows are flat-to-mildly-declining across all 12 layers in the
pretrained model, not collapsing. The collapse is specific to `cls`. It also rules
out the implicit assumption behind the original `predict_similarity` that
`pooler_output` was a reasonable sentence embedding.

**What it opened up.** If a bag-of-vectors average at layer 1 of an untrained-for-
this-task model gets 0.607, how much of that is semantics and how much is just
"these two sentences share words"? Mean pooling is, after all, not far from a bag
of words. That motivates 2.3.

### 2.3 The lexical overlap baseline

**The question.** How much of any of these correlations is obtainable by counting
shared words?

**The method.** Three separate things have been computed under this heading, and
they are not the same:

1. `lexical_baseline_check.py`: plain whitespace Jaccard (punctuation included as
   tokens, §1.5), correlated with gold, plus per-layer `r(cos, gold)` and
   `r(cos, lexical)` at CLS pooling.
2. Inside `residualized_probe_analysis.py`: content-word Jaccard (stopwords and
   punctuation removed).
3. **Ad hoc, no script in repo:** a 9-feature ridge regressor — Jaccard, token-F1,
   IDF-weighted overlap, content-word Jaccard, length ratio, character-4-gram
   Jaccard, number-mismatch flag, intersection size, length difference — with IDF
   estimated on train sentences only, fit on train, evaluated on dev.

There is **no punctuation-stripped-but-stopwords-kept** variant anywhere.

**Artifacts.** `results/lexical_baseline_{pretrained,finetuned}.json` and
`results/lexical_baseline_{tag}_plot.png`. The plot has layers on X, Pearson on Y,
the per-layer CLS-cosine curve as circles, and a **red dashed horizontal line** at
the lexical baseline. The question the plot answers is simply: does the blue curve
get above the red line, and where?

**The result.**

| Baseline | Dev Pearson | Source |
|---|---|---|
| Plain Jaccard | 0.5550 | `lexical_baseline_finetuned.json: lexical_overlap_pearson` |
| Content-word Jaccard | 0.6619 | `residual_probe_finetuned.json: lexical_overlap_pearson` |
| 9-feature ridge | **0.6998** | ad hoc, not in repo |

Per-layer, finetuned CLS (`lexical_baseline_finetuned.json`):

| Layer | 1 | 4 | 8 | 11 | 12 |
|---|---|---|---|---|---|
| r(cos, gold) | .106 | .496 | .359 | .542 | .618 |
| r(cos, lexical) | .355 | .626 | .486 | .573 | .583 |

**The interpretation.** At **11 of 12 layers, the model's cosine correlates more
strongly with word overlap than with the gold score.** Only at layer 12 of the
finetuned model does `r(cos, gold)` = 0.618 finally exceed `r(cos, lexical)` = 0.583.
The most natural reading of the whole finetuning process is that it moves the
representation *off* the lexical-overlap attractor, and it only just manages it at
the very last layer.

And the headline comparison: the best BERT readout measured anywhere in this project
is 0.7020 (`layer11_mean_no_special_centered`, finetuned). A bag-of-words ridge
model with no neural network at all reaches 0.6998. **The margin is 0.002 on 1,430
examples**, which is far inside sampling noise.

**Stated carefully:** this does not show BERT is useless for STS. It shows that
*this* pipeline — bi-encoder, cosine readout, 5,719 training pairs, this
checkpoint — does not measurably outperform a well-constructed surface baseline on
*this* dev set. Those are different claims and only the second is supported.

**What it ruled out.** "The finetuned model has learned substantial semantics
beyond surface form" — not supported by any measurement here. Also ruled out is any
report of the raw Pearson as evidence of semantic ability without the baseline
alongside it.

**What it opened up.** Correlation with a baseline is not the same as being unable
to go beyond it. Maybe the representation *contains* non-lexical information that
cosine simply is not extracting. That requires a probe — 2.4 and 2.5.

### 2.4 The plain linear probe

**The question.** How much information about gold similarity is linearly decodable
from the representation, regardless of whether cosine can reach it?

**The method.** `residualized_probe_analysis.py`. `RidgeCV` on `[u, v, |u−v|]`
(2,304 features), fit on 5,719 train pairs, evaluated on 1,430 dev pairs.
`StandardScaler` fit on train. Full 12 × 4 grid.

**The result** (`plain_probe_pearson`, best cells):

| Checkpoint | Best cell | Plain probe | Raw cosine, same cell |
|---|---|---|---|
| Pretrained | `layer1_mean` | 0.7284 | 0.6071 |
| Finetuned | `layer11_mean_no_special` | 0.7323 | 0.6870 |
| Random-init | `layer1_mean` | 0.6213 | 0.4475 |

**The interpretation.** The probe beats cosine at every site — 0.728 vs 0.607 on
pretrained layer 1 mean. So yes, there is linearly decodable information that plain
cosine does not reach. But note the ceiling: 0.732 for the finetuned model against
a 0.6998 lexical baseline. Even with a 2,304-feature supervised readout, the margin
over bag-of-words is about 0.03.

Note also that finetuning barely moves the probe: 0.7284 → 0.7323. Whatever
finetuning did, it did not add much linearly-decodable information; it rearranged
the space so that *cosine* could see more of what was already there (raw cosine at
the best site went 0.607 → 0.687).

**What it ruled out.** "Cosine is already extracting everything available" — false.

**What it opened up.** The probe number is not interpretable on its own for two
reasons: the features let it compute things cosine cannot, and a 2,304-dimensional
ridge fit might be exploiting its own capacity. Both need controls — 2.5, 2.6, 2.7.

### 2.5 The residualized probe

**The question.** Of the linearly-decodable signal, how much survives after you
remove what word overlap already explains?

**The method.** Fit `gold ~ content_word_jaccard` by OLS on train; subtract that
fitted line from both train and dev gold. Refit the same ridge probe against the
train residual; evaluate on the dev residual (§1.6).

**Artifacts.** `results/residual_probe_{pretrained,finetuned,random_init}.json`;
`results/residual_probe_{tag}_cls_plot.png` (four lines: plain probe, residual
probe, raw cosine, and a red dashed lexical floor);
`results/residual_probe_comparison_cls.png` (residual-probe curves for all three
checkpoints overlaid). In the comparison plot, look at the **vertical gap between
the pretrained/finetuned curves and the random-init curve** — that gap, not the
absolute height, is the evidence.

**The result** (`residual_probe_pearson`, at the best plain-probe cell):

| Checkpoint | Plain probe | Residual probe |
|---|---|---|
| Pretrained | 0.7284 | 0.3320 |
| Finetuned | 0.7323 | 0.3772 |
| Random-init | 0.6213 | 0.2594 |

**The interpretation.** Removing a *single linear function of one overlap feature*
cuts the probe's performance roughly in half. About two thirds of what the plain
probe was doing was recoverable from word overlap.

Something does survive — 0.377 for the finetuned model versus 0.259 for random
init — so the representation is not purely a word counter. And finetuning does
increase the residual (0.332 → 0.377), which is the one direct piece of evidence
that finetuning taught the model something non-lexical. It is a small effect.

**Important limitation, restated.** The residual is defined against one linear
function of one feature. The 9-feature model of §2.3 reaches 0.6998 on its own,
which is far above the 0.6619 that the content-word Jaccard achieves — meaning
there is a great deal of lexical signal that this residualization does *not*
remove. So 0.377 is an **upper bound** on non-lexical signal and the true figure is
lower, possibly much lower. Residualizing against the full 9-feature model is the
single most valuable follow-up in this document.

**What it ruled out.** "There is nothing beyond lexical overlap in the
representation" — the gap over random-init argues against it.
Also: "the plain probe's 0.73 is mostly semantics" — false, most of it is overlap.

**What it opened up.** How much of the residual-probe score is the probe's own
capacity rather than the representation's content? That is 2.6.

### 2.6 The random-init control and the bag-of-words check

**The question.** Is a 2,304-feature ridge probe measuring the representation, or
measuring itself?

**The method.** Run the entire probe pipeline on a randomly initialized
`BertModel` — same architecture, no training whatsoever (§1.6). Any score it
achieves is a floor that owes nothing to the representation being informative.

**The result and an anomaly.** At the site the linear alignment experiment uses
(layer 12, CLS):

| Checkpoint | `plain_probe_spearman` | `residual_probe_spearman` |
|---|---|---|
| Pretrained | 0.5317 | 0.2882 |
| Random-init | **0.5804** | 0.2012 |
| Finetuned | 0.6261 | 0.2965 |

The random-init plain probe **beats the pretrained one**. Taken at face value that
suggests the probe is exploiting its own capacity rather than reading the
representation.

**That reading is wrong, and the check that settles it is not in the repo.** Two
ad hoc probes, using the identical feature construction, scaler, and `RidgeCV`
settings, with no BERT involved at all:

| Probe features | Dev Spearman |
|---|---|
| Length features only (token count, char count) | **0.159** |
| Random-projected bag-of-words (each token → a fixed random 768-d vector, averaged) | **0.593** |
| Random-init BERT, layer 12 CLS | 0.580 |

A random projection of a bag of words reproduces the random-init number to within
0.013. And it does so at *every* layer — the random-init CLS curve is flat from
0.596 at layer 1 to 0.580 at layer 12, because an untrained transformer is not
learning or destroying anything layer to layer; it is passing the same random
projection through. Length artifacts explain only 0.159, so the "structural
artifact" explanation does not hold.

**The correct interpretation.** The 0.580 is real lexical-overlap signal. An
untrained transformer with random attention still mixes tokens into `[CLS]`, which
makes it approximately a random projection of a bag of words — and bag-of-words is
a genuinely strong STS feature (content-word overlap alone is 0.670 Spearman).

**The real anomaly is the opposite of the apparent one.** With mean pooling,
pretrained beats random-init at all 12 layers (0.719 vs 0.620 at layer 1, 0.687 vs
0.588 at layer 12). The inversion happens only with CLS, and only above layer 6:

```
pretrained  CLS  L1→L12: .532 .564 .585 .675 .651 .606 .514 .505 .510 .514 .488 .532
random-init CLS  L1→L12: .596 .608 .609 .606 .590 .597 .594 .592 .587 .580 .587 .580
```

Pretrained CLS peaks at layer 4 (0.675), then falls **below the random-projection
floor** from layer 7 onward, bottoming at 0.488. So pretrained BERT's upper-layer
CLS has not merely failed to acquire useful structure — it has *discarded* lexical
information that a random projection retains. This is consistent with the cosine
statistics in §2.2 (`layer12_cls_raw` pretrained: mean 0.890, and `layer1_cls_raw`:
mean 0.993 with std 0.011): twelve layers of NSP-shaped training collapse CLS into
a near-degenerate cone.

**What it ruled out.** "The probe is just fitting noise" — no, the floor is
interpretable lexical signal, and the pretrained/finetuned residual probes do
exceed it. Also: "pretrained BERT representations are strictly better than random"
— false for CLS above layer 6.

**What it opened up.** All of these probes have features cosine cannot use. The
honest version of the readout question needs a probe with cosine's exact functional
form — 2.7.

### 2.7 The linear alignment probe

**The question.** Can a single linear map `W`, applied independently to each frozen
embedding and read out with plain cosine — `cos(Wu, Wv)`, exactly the deployed
form — recover what full finetuning achieved at the same site?

**The method.** `linear_alignment_probe.py` at layer 12, CLS. `W` fit on a 90%
slice of train with MSE on `(cos + 1) * 2.5` (the same loss `predict_similarity`
uses), early-stopped on the held-out 10% of train (571 pairs), evaluated once on dev. Identity
init anchors the result (§1.7). Rank sweep at 64 / 128 / 256 / full.

**Artifacts.** `results/linear_alignment_{pretrained,random_init}.json` and the
`_rank*_randominit_W.json` variants;
`results/linear_alignment_comparison_layer12_cls.png` — a bar chart of raw versus
aligned cosine for both checkpoints, plus the finetuned model's raw cosine as the
green "target" bar and the lexical floor as a red dashed line. **The question the
chart answers: does the blue "pretrained aligned" bar reach the green "finetuned
raw" bar?**

**The result.**

| Run | Raw cos (Spearman) | Aligned cos | Train-fit | Overfit gap |
|---|---|---|---|---|
| Pretrained, full rank, identity init | 0.2175 | **0.4549** | 0.7397 | **0.2848** |
| Pretrained, rank 256 | 0.2175 | 0.2808 | 0.6000 | 0.3192 |
| Pretrained, rank 128 | 0.2175 | 0.3648 | 0.6760 | 0.3113 |
| Pretrained, rank 64 | 0.2175 | 0.3997 | 0.6742 | 0.2746 |
| Random-init, full rank, identity init | 0.4122 | **0.4122** | 0.4487 | 0.0365 |

Target (finetuned raw cosine at the same site): 0.6004. Lexical floor: 0.6703.

**The interpretation.** A linear realignment of frozen pretrained features lifts
layer-12 CLS from 0.218 to 0.455 — a large gain, confirming that much of what
finetuning achieves at this site is a readout fix. But it lands well short of the
finetuned model's 0.600, and both fall short of the 0.670 lexical floor. So
finetuning is doing something a single linear map cannot: **the "it's only a bad
readout" hypothesis is partly true and definitely not wholly true.**

The 0.285 overfitting gap says the dev number is capacity-limited rather than a
ceiling on what linear readouts could do — 590,592 parameters fit on 5,148 pairs. The
rank sweep was meant to test this and cannot, because of the confound below.

**Note on the random-init row.** `aligned_cosine_spearman` equals
`raw_cosine_spearman` to 16 decimal places (0.41224316349329887 in both fields).
That is not a coincidence — it means early stopping selected **epoch 0**, i.e.
training never improved validation loss even once, so the returned `W` is still the
identity. The correct statement is not "alignment did not help random features" but
"the optimizer could not improve on the identity for random features under this
setup." Given the full-batch regime (§1.7), those are not quite the same claim.

**The rank/init confound.** As set out in §1.7, `main()` silently disables identity
init whenever `--rank` is set. So the full-rank row used identity init and all three
low-rank rows used random init. The apparent non-monotonicity (rank 64 = 0.400,
rank 128 = 0.365, rank 256 = 0.281, full = 0.455) mixes two variables and **should
not be read as an effect of rank**. The missing run is full rank with
`--no-identity_init`.

**What it ruled out.** "Finetuning's gain is entirely a linear readout fix" —
false, 0.455 < 0.600. And "a linear readout fix is worthless" — also false, 0.218 →
0.455 is substantial.

**What it opened up.** If the readout is a large part of the problem, the obvious
practical move is to fix the readout in the model itself rather than post hoc —
which is 2.8.

### 2.8 Mean-pooling retrain

**The question.** Does training *with* the better readout beat merely reading out
better after the fact?

**The method.** `run_sts_meanpool.sh`, 10 epochs, lr 1e-5, batch 32, seed 11711,
`--run_name meanpool`. `predict_similarity` pools `last_hidden_state` with
`masked_mean_pool` instead of using `pooler_output`. Job 15499183.

**The result.** Dev Pearson by epoch (train in parentheses):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Dev | .669 | **.681** | .659 | .659 | .623 | .596 | .572 | .557 | .523 | .540 |
| Train | (.758) | (.813) | (.850) | (.879) | (.894) | (.910) | (.920) | (.926) | (.931) | (.943) |

Dev peaks at **epoch 2 (0.681)** and declines monotonically thereafter while train
climbs to 0.943. `models/finetune-10-1e-05-sts-meanpool.pt` holds the epoch-2
weights, because `train_multitask` only saves on dev improvement — the
best-checkpoint logic caught this automatically.

**The interpretation, in context:**

| System | Dev Pearson | Source |
|---|---|---|
| Baseline, `pooler_output`, 1 epoch | 0.4636 | `predictions/bert/sts-similarity-dev-output.csv` |
| **Mean pooling, trained, best epoch** | **0.681** | this run |
| Post hoc: old checkpoint, L12 `mean`, raw | 0.683 | `pooling_geometry_finetuned.json` |
| Post hoc: old checkpoint, L12 `mean`, centered | 0.695 | same |
| Post hoc: old checkpoint, L11 `mean_no_special`, centered | 0.702 | same |
| 9-feature lexical baseline | 0.6998 | ad hoc (§2.3) |

**Training with mean pooling gained essentially nothing over simply changing the
readout at inference time: 0.681 trained versus 0.683 obtained by re-pooling the
old, pooler-trained checkpoint.** The two are within 0.002 of each other. This is
the cleanest confirmation yet of Link 2 (§4): the information was already in the
representation, the readout was the entire problem, and gradients flowing through
the better readout added nothing on top of just using it.

It also lands *below* the 0.6998 lexical baseline, so the §2.3 comparison is
unaffected by this run.

**Why it overfits — three concrete causes, all verified in the code.**

1. **`--hidden_dropout_prob` never reaches BERT.** `bert.py` reads
   `config.hidden_dropout_prob` from the `BertConfig` created by
   `BertModel.from_pretrained("bert-base-uncased")`, which carries the pretrained
   default of **0.1** (`config.py:201`). The `args.hidden_dropout_prob` value goes
   into `MultitaskBERT`'s separate `SimpleNamespace` config and is used only for
   `self.dropout` (`multitask_classifier.py:91`) — which `predict_similarity` never
   calls. So `--hidden_dropout_prob 0.3` is a **no-op for STS training**.
2. **Weight decay is zero.** `AdamW(model.parameters(), lr=lr)`
   (`multitask_classifier.py:283`) passes no `weight_decay`, and `optimizer.py`
   defaults it to `0.0`. The optimizer is effectively plain Adam.
3. **110M trainable parameters against 5,719 pairs**, all layers unfrozen, for 10
   epochs — when §2.2 shows that pretrained mean pooling already reaches 0.607 with
   *zero* training. Finetuning only needs to supply about +0.08, and full-parameter
   updates for 10 epochs is wildly disproportionate to that.

**What it ruled out.** "Training with mean pooling will beat post hoc re-pooling" —
false, they are equal. Also "the run needs more epochs" — false, it needs fewer.

**What it opened up.** Since the readout question is now closed and the ceiling sits
at the lexical baseline, the remaining headroom is entirely in the lexical
dependence (§5, items 1–2), not in pooling, optimization, or regularization.
Regularization fixes would recover the epochs 3–10 losses but there is no evidence
they would push past 0.70.

### 2.9 The `bert_dropout` bug and the `tunedC` regularization sweep

**The bug.** `--hidden_dropout_prob` was only ever reaching a dropout layer
sitting on top of BERT for the classifier heads (`self.dropout` in
`MultitaskBERT`). It never reached BERT's own internal transformer blocks,
which silently read their dropout rate from the pretrained `BertConfig`
(default 0.1) regardless of what the command line said. For STS specifically
this was worse than it sounds: `predict_similarity` goes straight from
pooling to cosine, with no dropout layer anywhere in that path — so the
mean-pooling retrain in §2.8 was training essentially unregularized no matter
what `--hidden_dropout_prob` was set to, which is why it overfit exactly as
predicted there.

**The fix.** A new `--bert_dropout` argument, passed into
`BertModel.from_pretrained(..., hidden_dropout_prob=bert_dropout)` so it
actually reaches the encoder. Left at its default (`None`) it changes nothing
— every checkpoint trained before this flag existed reads the pretrained
config's 0.1 exactly as before, so this is additive, not a silent behavior
change for old runs.

**The sweep, once dropout and weight decay both actually worked:**

| Config | `bert_dropout` | `weight_decay` | frozen layers | Dev Pearson | Dev Spearman |
|---|---:|---:|---:|---:|---:|
| `part1` (baseline, `pooler_output`) | none | none | 0 | 0.4636 | not recorded |
| `meanpool` (unregularized, §2.8) | none | none | 0 | 0.681 | not recorded |
| `tunedA` | 0.15 | 0.01 | 0 | 0.6956 | 0.6876 |
| `tunedB` | 0.10 | 0.01 | 6 | 0.6722 | 0.6634 |
| **`tunedC`** | **0.20** | **0.05** | **3** | **0.7356** | **0.7201** |

`tunedB` freezes half the network and lands *below* `tunedA`, which freezes
nothing — aggressive freezing costs more than it saves here. `tunedC` combines
stronger dropout, stronger weight decay, and a light three-layer freeze
justified by §2.11's finding that the bottom layers barely move under STS
fine-tuning anyway (that finding technically comes after this sweep in the
project's own history — the freeze choice was validated post hoc, not
derived from it). `tunedC` at Spearman 0.7201 is the first configuration in
the project to clear the word-overlap floor of 0.670 (§2.3) by a real margin.
Post-hoc mean-centering (`apply_centering.py`, §1.12) adds a further 0.0035
Pearson, to 0.7391.

### 2.10 `tunedC` seed replicates — how much of 0.7356 is luck?

`compare_seeds.py` (§1.11) against two more seeds of `tunedC`, changing
nothing else:

| Seed | Dev Pearson | Dev Spearman |
|---|---:|---:|
| 11711 (the number quoted everywhere above) | 0.7356 | 0.7201 |
| 2026 | 0.7339 | 0.7217 |
| 42 | 0.7121 | 0.7014 |
| **mean** | **0.7272** | **0.7144** |
| spread (max − min) | 0.0235 | 0.0203 |

0.7356 is the best of three seeds; the honest mean for this configuration is
0.7272. A spread of 0.024 Pearson across seeds is wider than several
differences elsewhere in this document that get treated as findings — it does
not threaten the large gaps (baseline 0.4636, or `tunedA`'s 0.6956), but it
does mean the `tunedA` vs `tunedB` ordering (they differ by 0.023) sits
inside the noise and should not be read as settled without its own
replicates.

### 2.11 Re-lexicalization: what does fine-tuning actually change?

§1.6's residualized-probe machinery already has a `cos_vs_lexical` column —
how well each layer's cosine tracks *content-word overlap* rather than gold.
Reading it layer by layer, across checkpoints, surfaces something the earlier
sections never isolated directly.

| Layer | `pretrained` | `part1` | `meanpool` | `tunedC` |
|---:|---:|---:|---:|---:|
| 1 | 0.798 | 0.799 | 0.799 | 0.798 |
| 4 | 0.711 | 0.725 | 0.723 | 0.713 |
| 8 | 0.680 | 0.742 | 0.755 | 0.734 |
| 10 | 0.659 | 0.734 | 0.732 | 0.738 |
| 11 | 0.653 | 0.724 | 0.727 | 0.724 |
| 12 | 0.650 | 0.713 | 0.713 | 0.705 |

Pretrained BERT sheds word overlap with depth — 0.798 at layer 1 down to
0.650 at layer 12, the textbook picture of a network getting more abstract.
Fine-tuning on STS-B **reverses this in the upper half of the network, in
every fine-tuned checkpoint measured**: all three sit 0.06–0.08 above
pretrained at layers 8–12, and agree with each other closely despite
differing in pooling strategy, epoch count, and regularization. Three
independently trained models pushing the same layers back toward word
matching is a property of what the STS-B objective rewards, not one
hyperparameter accident.

Run through `residual_bootstrap.py` (§1.10) with `--metric cos_lexical`:
`tunedC` minus `pretrained` at layer 12 is +0.055, 95% CI [+0.026, +0.085];
`part1` is +0.063 [+0.038, +0.088]; `meanpool` is +0.063 [+0.034, +0.092].
None come near zero — unlike the residual-probe gap in §2.5, this one is
statistically solid on the first pass.

**This retroactively explains two earlier sections.** §2.3's word-overlap
floor was hard to beat because the benchmark rewards word overlap and
fine-tuning obliges by leaning further into it — the floor is high because
the task substantially *is* a word-overlap task, and training makes the model
more of a word-overlap detector, not less. And §2.2's finding that the
readout choice mattered enormously follows the same logic: if the useful
signal in the upper layers is largely lexical and spread across every word
vector, a pooling strategy reading all of them (mean) finds it and one
reading a single summary token (CLS) does not. CLS was not merely a
suboptimal choice — it was structurally the wrong place to look for what
these layers actually carry.

### 2.12 The layer-11 readout experiment

§2.5's grid shows layer 11 carries slightly *more* non-lexical signal than
layer 12 for `tunedC` (residual-probe Spearman 0.405 vs 0.384). The obvious
question: if layer 11 is the better representation, does reading the model's
answer from there produce a better model? `--readout_layer 11`,
`multitask_classifier.py:167-183` (§1.2), same config and seed as `tunedC`,
trained end-to-end rather than just probed.

| Readout | Dev Pearson | Dev Spearman |
|---|---:|---:|
| Layer 12 (`tunedC`) | 0.7356 | 0.7201 |
| Layer 11 (`tunedC_L11`) | 0.7104 | 0.6966 |

No — reading from layer 11 costs 0.025 Pearson at a matched seed, roughly
twice the seed-to-seed spread from §2.10, so probably a real regression
rather than noise, though a single seed each does not push that further. The
lesson: a probe measuring what a *frozen* representation contains does not
predict what a *trained* readout can use. Layer 12 is directly optimized by
the loss; layer 11 is only shaped indirectly, and whatever extra signal a
probe finds there apparently is not in a form the cosine readout can exploit.

### 2.13 Two-stage training: NLI pretraining

Every finding so far says the same thing from different angles: 5,719 STS-B
pairs is not much to learn semantics from, and the model responds by leaning
on word overlap (§2.11) instead of whatever non-lexical signal it can find
(§2.5). The obvious response is more data — not more STS data, which does not
exist, but data for a related task where lexical shortcuts do not work.

**Natural language inference** is that task: given two sentences, decide
whether the first implies, contradicts, or is neutral toward the second.
"A man is playing guitar" and "a man is not playing guitar" share almost
every word and are direct contradictions, so word overlap alone cannot solve
NLI. `preprocess_nli.py` (§1.8) combines SNLI + MultiNLI into 942,069 training
pairs, about 165× STS-B's size. `nli_pretrain.py` (§1.9) trains a bi-encoder
on it — one epoch reaches 79.31% NLI-dev accuracy — then the inference
classifier is discarded and only `bert.*` is kept, to be fine-tuned on STS-B
via `--init_from_checkpoint`.

**First attempt: reuse `tunedC`'s recipe unchanged. It lost.**

| Run | Starting point | Recipe | Dev Pearson | Dev Spearman |
|---|---|---|---:|---:|
| `tunedC` | plain BERT | lr 1e-5, 6 epochs, freeze 3 | 0.7356 | 0.7201 |
| `fromNLI-tunedC` | NLI encoder | same as `tunedC` | 0.7144 | 0.7198 |

A better starting encoder made the result *worse*. Worth understanding rather
than abandoning: `tunedC`'s recipe was tuned for a cold-start encoder, and
three of its choices actively fight a warm start. Freezing the bottom three
layers (§2.9) was justified by them barely moving under STS fine-tuning
*from plain BERT* — not necessarily true of an encoder that already moved
once, toward NLI. lr 1e-5 over 6 epochs is a large step budget applied to
weights meant to be preserved, and the very first optimizer step lands at
full learning rate on a representation trained for a different objective
entirely.

**The fix: four changes at once.** Drop the freezing. Halve the learning rate
to 5e-6. Cut to 4 epochs with tighter early-stopping patience (matching the
2–4 epochs Reimers and Gurevych use for the STS regression stage in
Sentence-BERT). Add 100 steps of linear **warmup** — the learning rate ramps
from zero over roughly the first half epoch rather than starting at full
size, a new `--warmup_steps` flag defaulting to 0 (no-op for every earlier
run) wired through `torch.optim.lr_scheduler.LambdaLR` in the training loop.

| Run | Dev Pearson | Dev Spearman |
|---|---:|---:|
| `tunedC` (best single-stage, mean-centered) | 0.7391 | 0.7238 |
| `fromNLI-tunedC` (NLI + unchanged recipe) | 0.7144 | 0.7198 |
| **`fromNLI-unfrozen-warmup`** | **0.7432** | **0.7457** |

The project's best model: +0.004 Pearson and +0.022 Spearman over `tunedC`,
and Spearman is the metric §2.1's rationale weights more heavily. Notably,
mean-centering — which helped *every* single-stage model unconditionally —
*hurts* this one by 0.009 Pearson (`apply_centering.py`, §1.12, decided this
automatically and kept the raw predictions). An encoder pretrained on a
million sentence pairs apparently does not carry the same geometric
anisotropy (§2.2) that centering exists to correct.

### 2.14 Seed replicates and residual bootstrap for the two-stage model

Two more seeds of `fromNLI-unfrozen-warmup`, via `compare_seeds.py` (§1.11).
Both peaked at epoch 1 and early-stopped by epoch 3 — the model is
essentially finished after a single pass over STS-B, consistent with an
encoder that arrives most of the way there already.

| Seed | Dev Pearson | Dev Spearman |
|---|---:|---:|
| 11711 | 0.7432 | 0.7457 |
| 2026 | 0.7436 | 0.7460 |
| 42 | 0.7388 | 0.7411 |
| **mean** | **0.7419** | **0.7443** |
| spread (max − min) | 0.0048 | 0.0049 |

Set beside §2.10's `tunedC` table, a second finding falls out unlooked-for:
the two-stage model is **about five times more stable across seeds** —
std 0.0027 against `tunedC`'s 0.0131, spread 0.005 against 0.024. It also
changes the *size* of the improvement: comparing best seeds flatters `tunedC`
(0.7356 was its luckiest draw); comparing means, the fairer test, widens the
Spearman gap to +0.0299 (0.7443 vs 0.7144).

**And this is the run where the residual probe (§2.5) finally moves.**
Everything through §2.5 found fine-tuning from plain BERT adds no detectable
non-lexical signal. Run the identical residual probe and the identical paired
bootstrap (`residual_bootstrap.py`, §1.10) with `tunedC` as baseline instead
of `pretrained`:

| Measurement at layer 12 | `tunedC` | `fromNLI` | Difference | 95% CI | Verdict |
|---|---:|---:|---:|---|---|
| Non-lexical signal (residual probe) | 0.384 | **0.463** | +0.078 | [+0.038, +0.119] | **real** |
| Reliance on word overlap (§2.11's metric) | 0.705 | 0.687 | −0.018 | [−0.044, +0.010] | not distinguishable |

The first intervention in the project that adds non-lexical signal
detectably. For scale: six epochs of STS-B fine-tuning on plain BERT bought
+0.023 non-lexical signal and could not clear zero (§2.5). NLI pretraining
buys +0.078 over the *fine-tuned* model, more than three times as much, with
an interval nowhere near zero — and does it without leaning harder on word
matching (row two drifts in the good direction, though not by enough to
claim). The gap holds across the upper network rather than only at the
readout layer: at layers 10/11/12 the residual probe reads 0.433/0.466/0.463
for `fromNLI` against 0.395/0.405/0.384 for `tunedC`.

So the question §2.5 left open — can anything add real understanding rather
than just re-weighting word overlap — has an answer: yes, and the thing that
does it is more data from a task where word overlap does not work.

### 2.15 The control run

Four things changed at once between `tunedC` and the two-stage model: the
starting checkpoint, the freezing, the learning rate, and the warmup. The
obvious objection is that the gentler recipe alone did the work and the NLI
data was incidental. Tested directly: the new recipe, no
`--init_from_checkpoint`, starting from vanilla BERT — everything else held
fixed.

| Run | Starting point | Recipe | Dev Pearson | Dev Spearman |
|---|---|---|---:|---:|
| `tunedC` (mean-centered) | plain BERT | old, lr 1e-5, 6 epochs, freeze 3 | 0.7391 | 0.7238 |
| **`control-newrecipe`** (mean-centered) | **plain BERT** | **new, lr 5e-6, 4 epochs, warmup** | **0.7070** | **0.6861** |
| `fromNLI-unfrozen-warmup` | NLI encoder | new | **0.7432** | **0.7457** |

The objection does not survive. The new recipe on plain BERT scores 0.7070 —
not only far below the two-stage model's 0.7432, but 0.032 *below* `tunedC`,
the model it was meant to improve on. The gentler recipe alone makes things
worse, which is sensible: fewer epochs at half the learning rate undertrains
a network that has never seen a sentence-level task, whereas that same
restraint is exactly right for one that already has. Recipe and checkpoint
are not two independent contributions — they only work together. What
remains open: neither recipe was swept for its own starting point, so
neither is necessarily the best available for it.

### 2.16 Final model selection and the Hugging Face release

`apply_centering.py` (§1.12) is the mechanism that actually selects and
writes the submitted predictions: run against every serious candidate, it
picks whichever of raw/centered wins on dev and writes
`predictions/bert/sts-similarity-{dev,test}-output.csv` from that choice.
`diag/final_submitted_model.json` is that decision's audit trail for the
final choice:

```json
{
  "checkpoint": "models/finetune-4-5e-06-sts-fromNLI-unfrozen-warmup.pt",
  "pooling": "mean",
  "raw_pearson": 0.7431696114507588,
  "raw_spearman": 0.7456680284081181,
  "centered_pearson": 0.734435777066284,
  "used_centered": false
}
```

`fromNLI-unfrozen-warmup` (seed 11711) beats every other checkpoint ever
measured in this project on dev Pearson — `part1` 0.4636, `meanpool` 0.681,
`tunedC` 0.7356, `fromNLI-tunedC` 0.7144 (worse than `tunedC`, the recipe
mismatch of §2.13), its own centered variant 0.7344. This is the checkpoint
whose `bert.*` weights are published at
[`minbert-sts-nli-meanpool`](https://huggingface.co/ajaysdhillon14/minbert-sts-nli-meanpool)
via `export_hf.py` (§1.13), matching the convention the QQP and Bonus D.2
owners set for their own submitted models. The model card reports the
three-seed mean from §2.14 (0.7419 / 0.7443) as the number the method should
be judged on, not the single-seed 0.7432/0.7457 — the same distinction §2.10
and §2.14 make throughout this document.

---

## Part 3 — How to read the artifacts

### 3.1 JSON schemas

#### `layer_analysis.json` / `layer_analysis_pretrained.json`

| Key | Type | Meaning |
|---|---|---|
| `checkpoint` | string | Path to the checkpoint, or `"pretrained_only"` |
| `num_examples` | int | Dev pairs used (1430) |
| `correlations_per_layer` | list[12] float | Pearson of CLS-cosine vs gold. Index 0 = layer 1. Range [-1, 1]; higher is better |
| `regimes` | dict | Keyed `"low (0-2)"`, `"medium (2-4)"`, `"high (4-5)"` |
| `regimes.*.num_examples` | int | Pairs in this gold band |
| `regimes.*.correlations_per_layer` | list[12] float | Same metric, restricted to band. **Attenuated by range restriction — not comparable to the overall figure** |
| `regimes.*.best_layer` | int | 1-indexed argmax |
| `regimes.*.best_layer_correlation` | float | Value at that layer |

Feeds `layer_analysis_plot*.png` and `layer_analysis_before_after.png`.

#### `pooling_geometry_{pretrained,finetuned}.json`

Flat dict, 96 entries keyed `layer{N}_{pooling}_{representation}`, e.g.
`layer11_mean_no_special_centered`.

| Key | Meaning |
|---|---|
| `layer` | 1-indexed layer |
| `pooling` | `cls` / `mean` / `mean_no_special` / `max` |
| `representation` | `raw` or `centered` (global train mean subtracted) |
| `pearson`, `spearman` | Correlation of cosine with gold. Higher better |
| `cosine_mean` | Mean cosine across dev pairs. **A value near 1.0 is a red flag** — the space is anisotropic and there is no spread to correlate |
| `cosine_std` | Spread of cosines. **Near 0 means no discriminative power regardless of Pearson** |
| `cosine_min`, `cosine_max` | Range. Negative min after centering is expected and healthy |

Feeds `pooling_geometry_{tag}_heatmap.png`.

Read `cosine_mean` and `cosine_std` together with `pearson`. `layer1_cls_raw` has
`pearson` 0.106 and `cosine_std` 0.0112 — the low correlation and the collapsed
spread are the same fact stated twice.

#### `lexical_baseline_{pretrained,finetuned}.json`

| Key | Meaning |
|---|---|
| `lexical_overlap_pearson` / `_spearman` | Plain whitespace Jaccard vs gold. **Punctuation counts as tokens** (§1.5) |
| `per_layer[i].layer` | 1-indexed |
| `per_layer[i].cos_vs_gold_pearson` | CLS-cosine vs gold |
| `per_layer[i].cos_vs_lexical_pearson` | CLS-cosine vs the Jaccard baseline. **High = this layer is largely recomputing word overlap** |

The diagnostic comparison is `cos_vs_gold` versus `cos_vs_lexical` *within a row*.
`cos_vs_lexical > cos_vs_gold` means the layer resembles a word counter more than
it resembles human judgment.

Feeds `lexical_baseline_{tag}_plot.png`.

#### `residual_probe_{pretrained,finetuned,random_init}.json`

| Key | Meaning |
|---|---|
| `lexical_overlap_pearson` / `_spearman` | **Content-word** Jaccard vs gold (0.6619 / 0.6703). Not the same statistic as in `lexical_baseline_*.json` |
| `grid.layer{N}_{pooling}.cos_vs_gold_*` | Raw cosine vs gold at that site |
| `grid.*.cos_vs_lexical_*` | Raw cosine vs the content-word baseline |
| `grid.*.plain_probe_*` | Ridge on `[u,v,\|u−v\|]` predicting gold, fit train → eval dev. Total linearly decodable signal |
| `grid.*.residual_probe_*` | Same probe predicting gold minus the train-fitted lexical line. **Upper bound on non-lexical signal** (§2.5) |

Feeds `residual_probe_{tag}_cls_plot.png` and `residual_probe_comparison_cls.png`.
Note both plots use **CLS pooling only**, which §2.2 shows is the worst readout —
the mean-pooling rows in the same JSON tell a different and more favourable story
and are not plotted.

#### `linear_alignment_{tag}[_rank{N}][_randominit_W].json`

| Key | Meaning |
|---|---|
| `layer`, `pooling` | Site (always 12 / cls in current results) |
| `rank` | `null` for full rank, else the bottleneck width |
| `identity_init` | Whether `W` started at `I`. **Forced to `false` whenever `rank` is set** (§1.7) |
| `raw_cosine_*` | Cosine before alignment, at this site |
| `aligned_cosine_*` | `cos(Wu, Wv)` on dev after fitting. The headline |
| `aligned_cosine_train_fit_spearman` | Same on the split `W` was fit on |
| `overfitting_gap` | train-fit minus dev. **Large positive = the dev number is capacity-limited, not a ceiling** |
| `plain_probe_spearman` | **Copied from `residual_probe_{tag}.json`, not measured here** |
| `residual_probe_spearman` | **Copied, not measured here** |
| `lexical_floor_spearman` | **Copied, not measured here** |

Feeds `linear_alignment_comparison_layer12_cls.png`.

#### `residual_bootstrap.json` / `residual_bootstrap_fromNLI_vs_tunedC.json`

Written by `residual_bootstrap.py` (§1.10).

| Key | Meaning |
|---|---|
| `<metric>.cell` | Which `layer{N}_{pooling}` slice this metric was computed at |
| `<metric>.conditions.<tag>.estimate` | Point estimate (Spearman) for that tag |
| `<metric>.conditions.<tag>.ci_low` / `ci_high` | 95% paired-bootstrap CI on the estimate |
| `<metric>.paired_differences.<tag>_minus_<baseline>.delta` | Point estimate of the difference |
| `<metric>.paired_differences.*.ci_low` / `ci_high` | 95% CI on the **difference**, not the two marginals separately |
| `<metric>.paired_differences.*.excludes_zero` | The actual significance call — `true` means distinguishable |
| `_meta.scope` | Restates the resampling scope in the JSON itself: dev-example variance only, not seed or probe-refit variance |

`residual_bootstrap.json` is the `tunedC`-vs-`pretrained` comparison (§2.5).
`residual_bootstrap_fromNLI_vs_tunedC.json` is the two-stage-model comparison
(§2.14), with `tunedC` as `--baseline` instead of `pretrained`.

#### `centering_<tag>.json` / `final_submitted_model.json`

Written by `apply_centering.py` (§1.12). `final_submitted_model.json` is the
same schema, for whichever checkpoint was actually submitted.

| Key | Meaning |
|---|---|
| `checkpoint` | Path to the `.pt` file this was run against |
| `pooling` | Read from the checkpoint's own `model_config`, not assumed |
| `raw_pearson` / `raw_spearman` | Dev correlation without centering |
| `centered_pearson` / `centered_spearman` | Dev correlation with the train-estimated mean subtracted |
| `delta_pearson` | `centered_pearson - raw_pearson`. **Negative for `fromNLI-unfrozen-warmup`** — the one case centering hurts (§2.13) |
| `used_centered` | Which set of predictions actually got written to `predictions/bert/sts-similarity-*-output.csv` |
| `num_train_sentences`, `num_dev_pairs` | Sanity counts — `num_dev_pairs` should always be 1430 |

#### `compare_seeds_tunedC.txt` / `compare_seeds_fromNLI.txt`

Raw stdout of `compare_seeds.py` (§1.11), teed rather than parsed into JSON —
this is deliberate (§1.11's docstring): the project has no training logs, so
these files, plus each checkpoint's own saved `args`, are the only guaranteed
source for "what seed produced this number." The per-seed Pearson/Spearman
lines and the mean/std summary at the bottom are what §2.10 and §2.14's
tables come from directly.

### 3.2 The PNGs

**`layer_analysis_before_after.png`** — Look at the right-hand half. Pretrained
(circles) declines after layer 4; finetuned (squares) climbs to a maximum at 12.
*Supports* "finetuning builds similarity structure in the upper layers."
*Would falsify it:* the two curves running parallel, i.e. a uniform vertical shift.

**`pooling_geometry_{tag}_heatmap.png`** — Two panels, raw and centered. Look for
whether the dark region is a *row* or a *column*. A dark column would mean "that
layer lacks information." What is actually there is a dark `cls` row across all
layers. *Supports* "the deficit is in the readout, not the layer." *Would falsify
it:* dark columns on the right-hand side across all four pooling rows.

**`lexical_baseline_{tag}_plot.png`** — One curve, one red dashed line. The only
question is whether and where the curve crosses the line. In the finetuned plot it
crosses only at layer 12 and only just. *Supports* "BERT is barely beating word
overlap." *Would falsify it:* the curve sitting clearly above the line across many
layers.

**`residual_probe_{tag}_cls_plot.png`** — Four series. The gap between the plain
probe (circles) and the residual probe (squares) *is* the lexical contribution —
read the vertical distance, not the individual heights. *Supports* "most decodable
signal is lexical." *Would falsify it:* the two curves close together.

**`residual_probe_comparison_cls.png`** — Three residual-probe curves plus the
floor. Read the vertical gap between pretrained/finetuned and random-init. That gap
is the only evidence that pretraining contributes non-lexical signal. *Would
falsify it:* the three curves overlapping.

**`linear_alignment_comparison_layer12_cls.png`** — Six bars. The comparison that
matters is "pretrained aligned" (blue) versus "finetuned raw cosine" (green). Blue
reaching green would mean finetuning is entirely a readout fix. It does not — 0.455
versus 0.600. *Would falsify the partial-readout story:* blue failing to exceed
"pretrained raw cosine" (grey) at all.

**`relexicalization.png`** (§2.11) — Two panels, same models and pooling. Left:
word-overlap correlation per layer; the pretrained line slopes down from layer
4 while all three fine-tuned lines stay flat and high, the gap widening from
layer 8 to 12. A grey untrained-network line at the bottom shows about 0.60 of
the correlation is free/structural, so the real range in play is only 0.60–0.80
and the opened gap is a large fraction of it. Right: the non-lexical signal
from §2.5 at the same layers, where all four lines stay tangled together
everywhere. *Supports* "fine-tuning moves the left panel and leaves the right
panel alone." *Would falsify it:* the right panel showing the same kind of
separation as the left.

**`residual_bootstrap_ci.png`** (§2.5) / **`residual_bootstrap_ci_fromNLI_vs_tunedC.png`**
(§2.14) — Point estimate + 95% CI per condition, one panel per metric, baseline
drawn as a diamond. Read this alongside the paired-differences table in the
JSON/terminal output, not instead of it: two marginal error bars can visually
overlap even when the paired difference clears zero, and vice versa (the plot
does not encode the pairing). In the `fromNLI_vs_tunedC` version, the two
non-lexical-signal error bars barely overlap with `fromNLI` clearly above —
that gap not overlapping *is* §2.14's finding. *Would falsify it:* the two
intervals overlapping substantially.

---

## Part 4 — The connected argument

The chain, with each link's status stated explicitly.

**Link 1 — The last layer is not special, and pretrained CLS gets worse with
depth.** (§2.1) Pretrained CLS peaks at layer 4 (0.349) and falls to 0.201 at layer
12; finetuning inverts this into a monotone climb to 0.618. **Strongly supported** —
two independent runs, consistent with the pooling grid.

**Link 2 — The deficit is in the readout, not the representation.** (§2.2) Mean
pooling at layer 1 of a model with no STS training scores 0.607 versus 0.201 for
CLS at layer 12 of the same model. Centering helps in every one of 96 cells.
**Strongly supported** — this is the largest and most consistent effect measured.

**Link 3 — But the readout is not the whole story.** (§2.7) A linear map fit
specifically to repair the readout at layer 12 CLS reaches 0.455, well short of
finetuning's 0.600. **Supported, with a caveat**: the 0.285 overfitting gap means
0.455 is capacity-limited, so the true ceiling of a linear readout fix is unknown
and could be higher. The rank sweep that was meant to probe this is confounded with
initialization (§1.7).

**Link 4 — Most of what any of these readouts achieve is word overlap.** (§2.3,
§2.5) Cosine correlates more with lexical overlap than with gold at 11 of 12 layers.
Residualizing a single linear overlap feature halves the probe. **Strongly
supported** for the direction; the *magnitude* is uncertain because residualization
used only one weak overlap feature, so 0.377 is an upper bound.

**Link 5 — A bag of words matches the best BERT readout.** (§2.3) 0.6998 versus
0.7020, on 1,430 examples. **Suggestive, not established.** The margin is far inside
noise, and — importantly — the 0.6998 comes from an ad hoc script that is not in the
repository and has no significance testing behind it. As stated it supports "BERT
does not measurably beat a surface baseline here," not "BERT is no better than a
surface baseline."

**Link 6 — Random-init BERT is a random projection of a bag of words.** (§2.6) A
no-BERT random-projection BoW probe reproduces random-init BERT's score to within
0.013 at every layer; length features alone reach only 0.159. **Supported**, but
again from an ad hoc script not in the repo. The corollary — that pretrained CLS
*falls below* this floor above layer 6 — is directly readable from
`residual_probe_*.json` and is **supported**.

**Link 7 — Fine-tuning on STS-B alone does not just fail to add non-lexical
signal, it re-lexicalizes the upper layers.** (§2.11) All three fine-tuned
checkpoints measured push layers 8–12 *back toward* word-overlap correlation
relative to pretrained BERT, by a paired-bootstrap-confirmed +0.055 to +0.063
Pearson at layer 12, none of the intervals near zero. **Strongly supported**
— three independently trained checkpoints agree, and the bootstrap CIs are
tight. This is the mechanism behind Link 5's floor: the benchmark rewards
word overlap and training obliges.

**Link 8 — Pretraining on a task that punishes lexical shortcuts adds
non-lexical signal that STS-B fine-tuning alone cannot.** (§2.13, §2.14) An
encoder pretrained on 942k NLI pairs, then fine-tuned on STS-B with a recipe
adjusted for a warm start, reaches a residual-probe score of 0.463 at layer
12 against `tunedC`'s 0.384 — a paired-bootstrap difference of +0.078, 95% CI
[+0.038, +0.119], excluding zero. A dedicated control run (§2.15: the new
recipe applied to plain BERT, no NLI checkpoint) rules out the recipe change
alone as the cause — it scores 0.7070, *below* `tunedC`. **Strongly
supported**: the gap clears its own confidence interval, replicates across
three seeds with five times tighter spread than the single-stage model
(§2.14), and survives the recipe-vs-checkpoint control specifically designed
to rule out the obvious confound.

**What the chain jointly supports.** The deployed STS pipeline underperforms
for two compounding reasons: its original readout (Link 2) and the fact that
STS-B fine-tuning alone re-lexicalizes rather than teaches non-lexical
similarity (Link 7). Fixing the readout is worth roughly +0.24 Pearson and is
nearly free. Getting past that ceiling turned out not to require an
architectural change — it required more data, specifically data for a task
lexical shortcuts cannot solve. NLI pretraining is the one intervention in
this project that measurably moves the non-lexical-signal needle (Link 8),
and it does so without buying that gain back with heavier word-overlap
reliance.

**What the chain does not support.** Any claim that BERT representations lack
semantic content — the residual probe's gap over random init argues the opposite,
weakly. Any claim about the *absolute* size of the non-lexical component (Link 8
establishes a bootstrapped, replicated *difference* between two checkpoints,
which is a narrower claim than "the model understands X amount of meaning").
Any claim about low-rank structure in `W`. Any claim about the test set, which
has never been evaluated — every number anywhere in this document, including
Link 8's, is a dev-set number.

**Two threats to the whole chain, updated.** First, the blanket "no confidence
intervals anywhere" caveat from earlier no longer holds project-wide:
`residual_bootstrap.py` (§1.10) now provides paired bootstrap CIs for any two
checkpoints on the residual-probe and word-overlap metrics, and it is what
underwrites Links 7 and 8 specifically. It does **not** cover Links 1–6,
which still rest on point estimates with no interval — the original caveat
("differences below roughly 0.03 should not be interpreted") still applies
there unmodified. Nor does it cover *training-seed* variance (§2.10, §2.14
handle that separately, via replicate seeds rather than bootstrap resampling)
or probe-refit variance — see `residual_bootstrap.py`'s own scope note
(`_meta.scope` in its JSON output). Second, several load-bearing numbers for
Links 4–6 (0.6998, 0.593, 0.159) are still not reproducible from the
repository as it stands — that part of the caveat is unchanged.

---

## Part 5 — Open questions and what would resolve each

**1. Is the bag-of-words result real, or noise?** **Half-answered.** The
bootstrap-CI *mechanism* this question called for now exists and is used
throughout §2 (`residual_bootstrap.py`, §1.10) — every difference in Links 7
and 8 (§Part 4) goes through it. But the specific 0.002 margin this question
was about (0.6998 vs 0.7020, the 9-feature lexical regressor against the best
BERT readout) was never rerun through it, because the 9-feature regressor
itself is still not a committed script (§0.2). *Remaining resolution:* commit
that script and its dump-predictions path so `residual_bootstrap.py` can
consume it directly, no new bootstrap machinery needed.

**2. How much non-lexical signal is really there?** **Narrowed, not closed.**
§2.14 gives a bootstrapped answer to a *related* but different question: how
much non-lexical signal does NLI pretraining add on top of STS-B fine-tuning
alone (+0.078, CI excludes zero), residualized against **content-word
Jaccard**, same as before. The original ask — residualize against the full
9-feature lexical model instead — is still open, for the same reason as
question 1: that model is not a committed script. If it were, rerunning
§2.14's exact comparison against a stronger lexical baseline would tell us
whether the +0.078 survives a harder bar.

**3. What is the true ceiling of a linear readout fix?** 0.455 is capacity-limited
(gap 0.285). *Resolution:* rerun with stronger regularization and minibatch
optimization rather than 300 full-batch steps; run full-rank with
`--no-identity_init` to break the rank/init confound; sweep `weight_decay`.

**4. Does whitening beat mean-centering?** Only the mean is removed currently.
*Resolution:* add a `whitened` representation to `pooling_geometry_analysis.py` —
estimate mean and covariance on train, apply `Σ^(-1/2)(x − μ)`. Known to help
substantially in the BERT-whitening literature; two evenings of work, and it uses
machinery already present.

**5. Is the high-band collapse real or range restriction?** *Resolution:* report
within-band correlations for the lexical baseline alongside the model's, in the same
script, so the comparison is like-for-like. The ad hoc numbers (§2.1) suggest the
relative claim survives; it needs to be in a committed script.

**6. Does mean pooling help more when trained than when applied post hoc?**
**Answered (§2.8): no.** Trained 0.681 versus post hoc 0.683 — identical. The
10-epoch `pooler` control is still missing, but it no longer matters for this
question, since the comparison that settles it is against the post hoc re-pooling
of the existing checkpoint rather than against the original baseline.

**7. Would a cross-encoder change the picture?** Everything here is bi-encoder.
*Resolution:* concatenate the pair into one sequence and regress from the pooled
output. It would sacrifice reusable embeddings but would establish how much of the
~0.70 ceiling is the bi-encoder architecture rather than the data.

**8. What does the embedding layer alone score?** `hidden_states` excludes it
(§0.3), so the natural "layer 0 = bag of subword vectors" baseline is missing.
*Resolution:* append `embedding_output` to `all_hidden_states` in `bert.py:encode`.
If layer 0 mean pooling scores near layer 1's 0.607, that sharpens the
bag-of-words argument considerably.

**9. Is the probe's asymmetry doing anything?** `[u, v, |u−v|]` is asymmetric for a
symmetric task (§1.6). *Resolution:* rerun with `[u+v, |u−v|, u⊙v]`. If scores are
unchanged, the concern is dismissed cheaply.

**10. Does any of this transfer to the test set?** No test-set evaluation
exists, and this is still true — test labels are never available to us, so
`predictions/bert/sts-similarity-test-output.csv` (written by the final
`apply_centering.py` run against `fromNLI-unfrozen-warmup`, §2.16) is the
final chosen configuration's one and only shot at it, evaluated externally
rather than in this repository.

**11. Is the recipe-vs-checkpoint confound in the two-stage model resolved?**
**Answered (§2.15): yes.** The dedicated control run (new recipe, no NLI
checkpoint) scores 0.7070, *below* `tunedC`, ruling out the gentler recipe as
the source of the two-stage model's gain on its own.

**12. Would a contrastive objective for the NLI stage beat the classifier
setup used here?** `nli_pretrain.py` (§1.9) trains a 3-way entailment
classifier on `[u, v, |u-v|]`. The sentence-embedding literature has largely
moved to a contrastive objective for this exact stage — pull entailment pairs
together, push everything else in the batch apart — and reports it produces
better sentence vectors than the classifier setup. *Resolution:* add a
contrastive loss variant to `nli_pretrain.py` (e.g. in-batch negatives with a
temperature-scaled cosine loss) and rerun §2.13–§2.16's whole pipeline
against it.

**13. Is any of this specific to BERT?** Every experiment in this document
uses `bert-base-uncased`. *Resolution:* rerun the pipeline — pooling grid,
residual probe, NLI pretraining, the works — on a differently-pretrained
encoder (RoBERTa is the obvious choice) to tell whether re-lexicalization
(Link 7) and the NLI-pretraining gain (Link 8) are facts about fine-tuning on
STS-B, or facts about BERT specifically.

**14. Does fine-tuning change what the model attends to, not just what its
output representations look like?** Everything measured here is about output
embeddings. *Resolution:* extract attention weights before/after fine-tuning
and compare which tokens receive mass — a more direct account of
re-lexicalization than an output-side correlation.

**15. Would an adversarial evaluation set change the picture?** Every number
in this document is measured on a benchmark where word overlap alone reaches
0.670 (§2.3). *Resolution:* build a set with deliberately mismatched overlap
and gold similarity — high overlap paired with low similarity, and the
reverse — the same way this project's QQP section used PAWS to defeat lexical
shortcuts there, which changed that picture substantially. Since Link 7
establishes that STS-B fine-tuning specifically *increases* lexical reliance,
this is the most direct test of whether the two-stage model's gain (Link 8)
survives when that shortcut stops working.

**16. Do the seed-stability and bootstrap results generalize past `tunedC`
and the two-stage model?** `tunedA`, `tunedB`, `meanpool` and
`control-newrecipe` are all still single-seed (§2.9's sweep, §2.15's control),
and the residual probe / re-lexicalization grids (§2.5, §2.11) were run
against seed-11711 checkpoints only, which for `tunedC` happened to be its
best of three (§2.10). *Resolution:* `compare_seeds.py` (§1.11) and
`residual_bootstrap.py` (§1.10) both already support this — it is a matter of
running them against more checkpoints, not building anything new.

**17. Does whitening beat mean-centering for the NLI-pretrained encoder
specifically?** Question 4 above predates the two-stage model, and centering
turned out to *hurt* it (§2.13) rather than help, unlike every single-stage
checkpoint. *Resolution:* same as question 4 — extend
`pooling_geometry_analysis.py` with a whitened representation — but now there
is a second, more interesting question to ask alongside the original one:
does whitening recover what mean-centering lost specifically for the
NLI-pretrained encoder, or does that encoder's geometry no longer benefit
from either correction?
