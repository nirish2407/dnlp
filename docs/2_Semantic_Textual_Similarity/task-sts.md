# Semantic Textual Similarity (STS-B)

Given two sentences, predict how similar they are on a 0–5 scale, where the
gold label is the mean of several human ratings. The model has no learned
similarity head at all: each sentence is encoded separately by BERT, pooled
into one vector, and scored by cosine similarity rescaled to [0, 5]. That
constraint turns out to matter more than it looks — nearly every experiment
below is really a question about what a fixed cosine can and cannot be made
to see. The final model is a BERT encoder pretrained on 942k natural-language-
inference pairs before ever seeing STS-B, fine-tuned on STS-B for a handful of
epochs with a gentle recipe built for a warm start.

## Contents

- [Outcome](#outcome) — the headline  numbers
- [Architecture](#architecture) — what the baseline computes and what Part 2 changes
- [Experimental protocol](#experimental-protocol)
- [Experiments](#experiments) — one question per subsection, in the order they were actually asked
- [Results](#results) — every run, including the ones that didn't work
- [Diagnostics](#diagnostics) — the seven instruments behind the numbers above
- [Reproduction](#reproduction) · [Limitations](#limitations) · [References](#references)

## Outcome

| Model | Dev Spearman (primary) | Dev Pearson |
|---|---:|---:|
| Word overlap, no model at all | 0.670 | 0.662 |
| Baseline Part 01 (`pooler_output` → dense → tanh) | not recorded | 0.4636 |
| Best single-stage (`tunedC`, mean-centered) | 0.7238 | 0.7391 |
| Best single-stage, 3-seed mean | 0.7144 | 0.7272 |
| **Best overall — NLI-pretrained, adjusted recipe (submitted)** | **0.7457** | **0.7432** |
| Best overall, 3-seed mean | **0.7443** | **0.7419** |

Spearman is treated as primary throughout — see [2.1 of the README](../../README.md#21-task-description)
for why a rescaled cosine makes rank agreement the fairer comparison than raw
value agreement. The word-overlap row is not a model. It is the bar every
readout below is measured against, and the first four rows of the results
table do not clear it.

## Architecture

There is no learned similarity head to describe. `predict_similarity` takes
two pooled sentence vectors and computes `(cos_sim(u, v) + 1) * 2.5`, and
every parameter in that computation belongs to the encoder, not to a
task-specific layer. That is unusual next to the other four tasks in this
project, which each add a classifier on top of BERT, and it is the reason the
work here is about *representation extraction and pretraining* rather than
architecture design: there is nothing to add on top, so the entire question
is what the encoder itself produces.

```mermaid
flowchart LR
    S1[Sentence 1] --> B1[BERT encoder]
    S2[Sentence 2] --> B2[BERT encoder]
    B1 --> P1[Pool tokens to one vector]
    B2 --> P2[Pool tokens to one vector]
    P1 --> C["cos(u, v)"]
    P2 --> C
    C --> R["(cos + 1) x 2.5"]
    R --> Y[Predicted similarity]
```

Three things changed inside that same fixed pipeline over the course of Part
2, in the order the experiments below found them necessary:

1. **Pooling.** The baseline reads `pooler_output`, BERT's `[CLS]` → dense →
   tanh head, trained during pretraining for next-sentence prediction, not
   similarity. Replacing it with the mean of the real token vectors (special
   tokens excluded) is a zero-parameter change to `P1`/`P2` above, and it is
   worth close to a third of a Spearman point on its own — see
   [Experiment 1](#1-which-vectors-should-cosine-actually-compare).
2. **Regularization reaching the encoder.** A bug meant `--hidden_dropout_prob`
   never reached BERT's internal transformer blocks, so every fine-tuning run
   before the fix was effectively unregularized. Fixing it, plus adding weight
   decay that was also silently absent, is what makes the single-stage model
   trainable without overfitting — see
   [Experiment 6](#6-fixing-regularization-and-picking-a-final-single-stage-recipe).
3. **What the encoder in `B1`/`B2` starts from.** The final model does not
   start from `bert-base-uncased`. It starts from an encoder pretrained on
   942k SNLI + MultiNLI pairs with a bi-encoder objective — same architecture,
   same pooling, but already shaped by a task where lexical overlap actively
   misleads. STS-B fine-tuning is then a short correction on top rather than
   where the learning happens — see
   [Experiment 7](#7-pretraining-the-encoder-on-natural-language-inference).

```mermaid
flowchart LR
    NLI["SNLI + MultiNLI\n942,069 pairs"] --> PT["nli_pretrain.py\nbi-encoder, 1 epoch"]
    PT --> ENC["models/nli-biencoder.pt\n79.31% held-out NLI accuracy"]
    ENC --> FT["STS-B fine-tune\nlr 5e-6, 4 epochs, warmup, no freezing"]
    FT --> FINAL["fromNLI-unfrozen-warmup\ndev Spearman 0.7457"]
```

## Experimental protocol

Unless an experiment says otherwise, single-stage runs use `--engine legacy`
(the loop shared with SST and ETPC) with:

| Setting | Baseline (Part 1) | `tunedC` (best single-stage) | `fromNLI-unfrozen-warmup` (submitted) |
|---|---:|---:|---:|
| Learning rate | 1e-5 | 1e-5 | 5e-6 |
| Epochs | 10 | 6 (patience 3) | 4 (patience 2) |
| Batch size | 32 | 32 | 32 |
| `bert_dropout` | n/a (bug, effectively 0.1 default, unregularized) | 0.20 | 0.20 |
| Weight decay | 0 | 0.05 | 0.05 |
| Frozen layers | 0 | 3 (bottom) | 0 |
| Warmup steps | 0 | 0 | 100 |
| Seed | 11711 | 11711 (+2026, +42) | 11711 (+2026, +42) |

Every checkpoint is scored on the full 1,430-example STS-B development split
by both Pearson and Spearman. Official test labels are never read — the
project's official test-student split has no gold column at all, and every
number in this report comes from the development split or from held-out data
carved out of *train*. Model selection (which pooling, which regularization,
which recipe) happens entirely on development scores; the test predictions in
`predictions/bert/sts-similarity-test-output.csv` are generated once, from the
selected checkpoint, and never looked at during development.

## Experiments

### 1. Which vectors should cosine actually compare?

- **Question.** BERT emits one vector per token. Cosine similarity needs one
  vector per sentence. Four pooling strategies are candidates — `[CLS]`, mean
  over all tokens, mean over real tokens only, and max — and the baseline
  picked `[CLS]` by inheritance from the starter code, without testing the
  others.
- **Expectation.** Some difference between pooling strategies, but nothing
  that should dominate later, more deliberate interventions.
- **Change.** `pooling_geometry_analysis.py` sweeps all 12 layers, all four
  poolings, and both raw and mean-centered cosine, for five model conditions.
- **Result.** Averaging beats `[CLS]` at every layer for the pretrained model
  and for `tunedC`, and at all but one layer for the other two trained
  checkpoints. At layer 12 on pretrained BERT, `[CLS]` reaches Spearman 0.217
  against gold; averaging the real words reaches 0.503. For `tunedC` at layer
  12, the four poolings score:

  | Pooling | Spearman | Pearson | mean cosine | cosine std |
  |---|---:|---:|---:|---:|
  | `[CLS]` | 0.572 | 0.584 | 0.551 | 0.214 |
  | mean (all tokens) | 0.720 | 0.736 | 0.466 | 0.266 |
  | mean (real tokens only) | **0.723** | **0.739** | 0.471 | 0.263 |
  | max | 0.630 | 0.647 | 0.745 | 0.143 |

  `tunedC` was trained with plain mean pooling, not mean-over-real-tokens, so
  the fact that excluding special tokens does slightly better even here
  (0.723 vs 0.720) is a small extra finding rather than the headline one.

- **Discussion.** The mechanism is visible directly in the cosine statistics,
  not just the correlations. `[CLS]`-to-`[CLS]` cosine on pretrained BERT at
  layer 12 has mean 0.890 and standard deviation only 0.074 across the whole
  dev set — nearly every sentence pair looks similar to nearly every other
  pair, regardless of content. The untrained network is worse still: mean
  0.984, standard deviation 0.008. This is the anisotropy problem documented
  by Ethayarajh (2019): contextual embeddings live in a narrow cone of the
  embedding space, and a single heavily-shared special token sits deepest
  inside that cone. Averaging many varied word vectors spreads the resulting
  point out; one token cannot. Mean-centering — subtracting one global average
  vector estimated on training data before taking cosine — helps in most
  cells but not all: at the exact cell the final single-stage model reads
  from, Pearson goes from 0.7356 to 0.7391, but across all 48 layer-by-pooling
  cells for `tunedC`, centering makes Pearson *worse* in 9 of them.
  `apply_centering.py`'s own docstring claims centering helped in every cell
  it measured; that was true against an earlier checkpoint and is not true
  against this one, and is flagged here rather than silently left stale.

  ![Pooling strategy by layer for tunedC](../../analysis/2_Semantic_Textual_Similarity/plots/pooling_geometry_tunedC_heatmap.png)

  *Each cell is Spearman correlation with human scores. The top row is
  `[CLS]`, the two middle rows are the two averaging strategies, the bottom
  row is max. `[CLS]` is the darkest band in the picture at essentially every
  layer. The right panel is the same thing after mean-centering, which lifts
  `[CLS]` noticeably but never enough to catch the averaging rows.*

  0.29 Spearman just from switching which vectors get averaged, at layer 12
  alone, is larger than most of what the rest of this report finds. That is
  the uncomfortable question the remaining six experiments try to answer: if
  a purely mechanical choice moves the score this much, how much of *any*
  readout's apparent success is real understanding of the sentence, and how
  much is it finding a cleverer way to read out something much simpler
  underneath?

### 2. How much of this task is just counting shared words?

- **Question.** Before trusting a 110-million-parameter model, what can a
  method with zero parameters and zero training do?
- **Expectation.** Some non-trivial score, since paraphrase pairs do tend to
  share vocabulary, but not enough to threaten the value of the model.
- **Change.** `lexical_baseline_check.py` throws away grammar, word order and
  meaning entirely and computes Jaccard overlap — shared words divided by
  total distinct words — between the two sentences, in three variants
  differing in what gets stripped first. No BERT is involved anywhere.
- **Result.**

  | Overlap variant | Pearson | Spearman |
  |---|---:|---:|
  | Plain whitespace tokens | 0.555 | 0.552 |
  | Punctuation stripped | 0.576 | 0.576 |
  | **Punctuation and stopwords stripped (content words)** | **0.662** | **0.670** |

  This 0.670 Spearman is the **lexical floor** used for the rest of this
  report: any BERT readout that does not clear it is doing nothing a word
  counter could not do for free. Checking every layer of every checkpoint
  under `[CLS]`, trained and untrained, across 5 conditions × 12 layers = 120
  measured cells, `[CLS]` never clears it. Not once. Its best result anywhere
  is 0.625, on `tunedC` at layer 12 after mean-centering.

  | Layer | `random_init` | `pretrained` | `part1` | `meanpool` | `tunedC` |
  |---:|---:|---:|---:|---:|---:|
  | 1 | 0.428 | 0.223 | 0.224 | 0.227 | 0.223 |
  | 2 | 0.433 | 0.278 | 0.277 | 0.278 | 0.278 |
  | 3 | 0.426 | 0.284 | 0.309 | 0.281 | 0.284 |
  | 4 | 0.427 | 0.492 | 0.560 | 0.545 | 0.506 |
  | 5 | 0.427 | 0.408 | 0.499 | 0.520 | 0.426 |
  | 6 | 0.431 | 0.298 | 0.412 | 0.397 | 0.328 |
  | 7 | 0.431 | 0.221 | 0.386 | 0.354 | 0.267 |
  | 8 | 0.433 | 0.200 | 0.379 | 0.352 | 0.271 |
  | 9 | 0.432 | 0.203 | 0.419 | 0.404 | 0.308 |
  | 10 | 0.431 | 0.190 | 0.467 | 0.383 | 0.378 |
  | 11 | 0.429 | 0.211 | 0.527 | 0.466 | 0.537 |
  | 12 | 0.426 | 0.217 | **0.600** | 0.489 | 0.572 |

  (`[CLS]` cosine vs. gold Spearman, all 12 layers, all 5 tracked
  conditions — this is the full table behind the plot below, none of it
  clears 0.670.)

  ![Layer-wise CLS performance across checkpoints](../../analysis/2_Semantic_Textual_Similarity/plots/layer_analysis_comparison.png)

  *The flat line near 0.43 is a completely untrained network, included as a
  floor. Every trained model dips in the middle layers and only climbs back
  at layers 11 and 12, and even the highest point on the chart sits below
  0.670.*

- **Discussion.** Averaging eventually clears the floor — `tunedC` at layer 12
  with mean pooling reaches Spearman 0.723 — but that reframes the whole
  section rather than settling it: the improvement the project is proudest of
  is measured against a bar a word counter already passes for free, and the
  `[CLS]` baseline never passed it at all. Word overlap explains a large share
  of this benchmark. What is left to find out is whether the model knows
  anything *beyond* that, and how you would even tell real understanding apart
  from a probe that is simply good at faking it — which is exactly
  [Experiment 3](#3-does-the-model-know-anything-beyond-word-overlap).

### 3. Does the model know anything beyond word overlap?

- **Question.** Strip out whatever a word-overlap statistic already explains.
  Is there real, non-lexical signal left in BERT's representation, and does
  fine-tuning add to it?
- **Expectation.** Some non-lexical signal from pretraining alone (BERT was
  not trained on word counting), and a further, if smaller, increase from
  STS-B fine-tuning.
- **Change.** Two safeguards are needed before the question is even
  answerable. First, a **`random_init`** condition — a BERT with completely
  random weights, never pretrained or fine-tuned — sets a floor for what a
  probe can manufacture from pure capacity rather than real signal. Second,
  **residualization**: a word-overlap model is fit on training data, used to
  predict gold scores, and its predictions are subtracted from gold. A linear
  probe is then trained to predict what is left over, which is the part of
  human judgment that word counting cannot explain.
  `residualized_probe_analysis.py` runs this for every layer, pooling and
  checkpoint. A stated caveat before the numbers: this is an **upper bound**
  on non-lexical signal, not a direct measurement — the overlap model
  subtracted out is a single weak feature, so any lexical pattern it misses
  survives into the "residual" and gets counted as non-lexical when it isn't.
- **Result.** At layer 12, averaging over content words:

  | Condition | Residual probe Spearman | What it represents |
  |---|---:|---|
  | `random_init` | 0.200 | probe capacity, no real signal |
  | `pretrained` | 0.361 | what BERT's pretraining bought |
  | `part1` | 0.364 | baseline after STS-B fine-tuning |
  | `meanpool` | 0.305 | unregularized mean-pooling run |
  | `tunedC` | 0.384 | best single-stage model |

  Full 12-layer table, including the two-stage `fromNLI` model that
  [Experiment 7](#7-pretraining-the-encoder-on-natural-language-inference)
  produces, for direct comparison:

  | Layer | `random_init` | `pretrained` | `part1` | `meanpool` | `tunedC` | `fromNLI` |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 0.231 | 0.340 | 0.342 | 0.342 | 0.340 | 0.350 |
  | 2 | 0.228 | 0.330 | 0.321 | 0.326 | 0.330 | 0.349 |
  | 3 | 0.224 | 0.333 | 0.328 | 0.332 | 0.333 | 0.348 |
  | 4 | 0.208 | 0.331 | 0.331 | 0.325 | 0.331 | 0.341 |
  | 5 | 0.217 | 0.334 | 0.352 | 0.343 | 0.340 | 0.380 |
  | 6 | 0.200 | 0.357 | 0.357 | 0.347 | 0.353 | 0.400 |
  | 7 | 0.216 | 0.354 | 0.343 | 0.325 | 0.343 | 0.412 |
  | 8 | 0.213 | 0.353 | 0.350 | 0.351 | 0.351 | 0.383 |
  | 9 | 0.208 | 0.354 | 0.349 | 0.316 | 0.352 | 0.397 |
  | 10 | 0.222 | 0.385 | 0.386 | 0.348 | 0.395 | **0.433** |
  | 11 | 0.218 | 0.376 | 0.381 | 0.346 | 0.405 | **0.466** |
  | 12 | 0.200 | 0.361 | 0.364 | 0.305 | 0.384 | **0.463** |

  `residual_bootstrap.py` resamples the dev set 10,000 times, holding probe
  fits fixed and recomputing every condition on the same resampled indices
  each time so paired differences stay valid, and reports a 95% confidence
  interval:

  | Contrast | Difference | 95% CI | Verdict |
  |---|---:|---|---|
  | `tunedC` − `pretrained` | +0.023 | [−0.022, +0.068] | not distinguishable |
  | `part1` − `pretrained` | +0.003 | [−0.035, +0.040] | not distinguishable |
  | `meanpool` − `pretrained` | −0.056 | [−0.099, −0.013] | **real** (a decrease) |
  | `random_init` − `pretrained` | −0.161 | [−0.216, −0.108] | **real** |

- **Discussion.** Going from random weights to pretrained BERT is +0.161 —
  pretraining accounts for roughly 87% of everything above the floor. Going
  from pretrained BERT to six epochs of STS-B fine-tuning is +0.023, and the
  bootstrap cannot distinguish that from zero. The honest sentence is "at this
  sample size, we cannot detect that fine-tuning adds any non-lexical
  understanding," not "fine-tuning adds a small amount." `meanpool`, the
  unregularized run, is the one condition that got measurably *worse* than
  the pretrained model it started from — a real, statistically supported
  regression, not fine-tuning failing to help but fine-tuning actively
  hurting.

  ![Residual probe across checkpoints](../../analysis/2_Semantic_Textual_Similarity/plots/residual_probe_comparison_mean_no_special.png)

  *`pretrained`, `part1` and `tunedC` sit almost on top of each other at
  nearly every layer — fine-tuning does not separate itself from the
  pretrained model it started from. `meanpool` is the exception, visibly
  lower from layer 6 on.*

  ![Paired bootstrap confidence intervals](../../analysis/2_Semantic_Textual_Similarity/plots/residual_bootstrap_ci.png)

  *Left panel is the residual probe, right panel is how strongly each model's
  cosine tracks word overlap (Experiment 5). In the left panel the error bars
  for `pretrained`, `part1` and `tunedC` overlap heavily. In the right panel
  the `pretrained` point sits clearly below all three fine-tuned points with
  visible daylight between them. Same models, same dev set, same bootstrap.
  One effect is there and one is not — which is the asymmetry that motivated
  Experiments 4 and 5.*

  If fine-tuning is not adding detectable understanding, but the score jumps
  from 0.464 (baseline) to 0.736 (`tunedC` on the same pooled representation),
  something else is producing that gain. The cheapest possible explanation is
  tested next.

### 4. Could a simple mathematical fix have replaced training?

- **Question.** If fine-tuning is not teaching the model anything the residual
  probe can detect, could the entire gain be obtained without training at all,
  by a single linear correction on top of frozen pretrained features?
- **Expectation.** Some recovery, since a linear map has real capacity, but
  falling well short of full fine-tuning.
- **Change.** `linear_alignment_probe.py` fits one matrix `W`, applied to each
  sentence vector on its way out, then scores `cos(Wu, Wv)` — the exact
  functional form the real model uses. `W` is initialized to the identity (the
  "change nothing" setting), so the fit can never do worse than plain cosine
  on the data it is fit on, and the run tracks whether `W` ever moves away
  from that starting point.
- **Result.**

  | Checkpoint | Plain cosine | After fitting `W` | Fit-set score |
  |---|---:|---:|---:|
  | `random_init` | 0.430 / 0.418 | 0.430 / 0.418 (`W` never moved) | 0.464 / 0.453 |
  | `pretrained` | 0.484 / 0.505 | 0.484 / 0.505 (`W` never moved) | 0.529 / 0.544 |
  | `part1` | 0.600 / 0.618 | 0.488 / 0.491 | 0.945 / 0.950 |
  | `meanpool` | 0.668 / 0.681 | 0.647 / 0.646 | 0.946 / 0.952 |
  | `tunedC` | 0.720 / 0.736 | 0.669 / 0.663 | 0.968 / 0.973 |

  (Each cell is Spearman / Pearson.)

  A follow-up variant tests whether the identity start was hiding a smaller,
  well-behaved `W`: starting from a **random** initialization at reduced rank
  (64, 128, 256, instead of the full 768×768) on the pretrained checkpoint's
  layer-12 `[CLS]` representation.

  | Rank | Raw cosine Spearman | Aligned Spearman | Fit-set Spearman | Overfitting gap |
  |---:|---:|---:|---:|---:|
  | 64 | 0.217 | 0.400 | 0.674 | 0.275 |
  | 128 | 0.217 | 0.365 | 0.676 | 0.311 |
  | 256 | 0.217 | 0.281 | 0.600 | 0.319 |

- **Discussion.** The answer is no, in two different ways depending on the
  starting point. On the pretrained model, identity-initialized `W` never
  moves at all: given 300 epochs at a generous learning rate, the optimizer
  finds no linear adjustment on frozen `[CLS]` features that beats doing
  nothing, and aligned cosine stays at 0.484 Pearson — nowhere near
  `tunedC`'s 0.736. Whatever fine-tuning does is not a linear transformation
  of the frozen pretrained features. On the already fine-tuned checkpoints,
  `W` does move, and it moves in the wrong direction: every fine-tuned
  checkpoint scores *worse* after fitting `W` than before, because a
  768-by-768 matrix (590,000 parameters) fit on roughly 5,150 training pairs
  memorizes that split — `tunedC` scores 0.968 Pearson on the data `W` was
  fit on and 0.669 on held-out data.

  The rank-reduced, random-init variant is the fairer test of "does *any*
  linear map help," since it does not require the optimizer to escape the
  identity basin, and it does recover something — Spearman rises from the raw
  0.217 to as much as 0.400 at rank 64. But three things keep this from being
  a real fix: it is still far below both the lexical floor (0.670) and
  fine-tuned performance (0.723), the overfitting gap grows with rank exactly
  as the identity-init result predicts, and — counter to the usual intuition
  that more capacity should only help — the *smallest* rank tested does best,
  which is a capacity-vs-overfitting story on a training set of about 5,150
  pairs, not evidence that a bigger linear map was hiding a better answer.

  Not a readout problem, and not a geometry problem post-processing can fix.
  Fine-tuning is doing something to the inside of the network that a linear
  correction on frozen features cannot reproduce in either direction.

### 5. So what does fine-tuning actually change?

- **Question.** If fine-tuning is not adding detectable non-lexical
  understanding (Experiment 3) and is not a linear fix on frozen features
  (Experiment 4), what *is* it doing to make the score go up so much?
- **Expectation.** No specific prediction going in — this experiment reuses
  the instrument from Experiment 2 in a new way rather than testing a
  hypothesis stated in advance.
- **Change.** Instead of asking how well each layer's cosine tracks *human
  scores*, ask how well it tracks *word overlap*, layer by layer, and compare
  the pretrained model against the fine-tuned ones.
- **Result.** Pretrained BERT sheds word overlap as you go up: correlation
  with content-word overlap falls from 0.798 at layer 1 to 0.650 at layer 12,
  the textbook picture of a network getting more abstract with depth. Every
  fine-tuned checkpoint reverses that in the upper half of the network:

  | Layer | `pretrained` | `part1` | `meanpool` | `tunedC` |
  |---:|---:|---:|---:|---:|
  | 1 | 0.798 | 0.799 | 0.799 | 0.798 |
  | 2 | 0.774 | 0.775 | 0.777 | 0.774 |
  | 3 | 0.749 | 0.750 | 0.747 | 0.749 |
  | 4 | 0.711 | 0.725 | 0.723 | 0.713 |
  | 5 | 0.712 | 0.731 | 0.741 | 0.720 |
  | 6 | 0.701 | 0.731 | 0.739 | 0.712 |
  | 7 | 0.696 | 0.739 | 0.745 | 0.724 |
  | 8 | 0.679 | 0.742 | 0.755 | 0.734 |
  | 9 | 0.652 | 0.730 | 0.730 | 0.719 |
  | 10 | 0.658 | 0.734 | 0.732 | 0.738 |
  | 11 | 0.653 | 0.724 | 0.727 | 0.724 |
  | 12 | 0.650 | 0.713 | 0.713 | 0.705 |

  (Cosine-vs-content-word-overlap Spearman, mean pooling over real tokens,
  all 12 layers.) The same paired bootstrap gives `tunedC` minus `pretrained`
  as +0.055 [+0.026, +0.085] at layer 12, `part1` at +0.063 [+0.038, +0.088],
  and `meanpool` at +0.063 [+0.034, +0.092] — none of those intervals come
  near zero, unlike the residual-probe gap in Experiment 3.

- **Discussion.** Three independently trained models — differing in pooling,
  epoch count and regularization — all push layers 8 through 12 back toward
  word matching, which is a property of what the STS-B objective rewards, not
  an accident of one hyperparameter choice.

  ![Fine-tuning re-lexicalizes the upper layers](../../analysis/2_Semantic_Textual_Similarity/plots/relexicalization.png)

  *The dashed pretrained line slopes downward from layer 4 onward while all
  three fine-tuned lines stay flat and high, with the gap opening steadily
  from layer 8 to layer 12. The grey line is an untrained network, showing
  that about 0.60 of the overlap correlation is free and structural, so the
  real range in play is only 0.60 to 0.80 — the gap that opens is a large
  fraction of that range.*

  This ties Experiments 1 and 2 together. Experiment 2's stubborn word-overlap
  floor makes sense now: the benchmark rewards word overlap, so fine-tuning
  leans harder into it, because that is what the loss is pushing it to do.
  Experiment 1's pooling result also falls out of the same fact — if the
  signal in the upper layers is mostly lexical and spread thin across every
  word vector, a pooling strategy that reads all of them finds it, and one
  that reads a single summary token does not. `[CLS]` was not a slightly
  worse choice; it was looking in the wrong place entirely for what those
  layers actually hold after fine-tuning.

### 6. Fixing regularization and picking a final single-stage recipe

- **Question.** Given the pooling result, can a properly regularized,
  mean-pooling single-stage model clear the lexical floor by a real margin,
  and which regularization configuration does it best?
- **Expectation.** Some configuration should clear 0.670 comfortably, since
  averaging alone already gets `tunedC` to 0.720 uncontrolled.
- **Change.** A real bug was found and fixed first: `--hidden_dropout_prob`
  only reached a dropout layer added on top of BERT for the classifier heads.
  It never reached BERT's own internal transformer blocks, which read their
  dropout rate from the pretrained config and silently default to 0.1
  regardless of the command line. For STS this mattered more than it sounds,
  because `predict_similarity` goes straight from pooling to cosine with no
  dropout layer in between at all — the model was training essentially
  unregularized no matter what was passed. A separate `--bert_dropout`
  argument was added, threaded into `BertModel.from_pretrained` so it
  actually takes effect. Weight decay was also silently absent in the
  unregularized run (AdamW behaving as plain Adam). With both fixed, plus
  early stopping, three configurations were swept.
- **Result.**

  | Config | `bert_dropout` | `weight_decay` | frozen layers | Dev Pearson | Dev Spearman |
  |---|---:|---:|---:|---:|---:|
  | `part1` (baseline, `pooler_output`) | none | none | 0 | 0.4636 | not recorded |
  | `meanpool` (unregularized) | none | none | 0 | 0.681 | not recorded |
  | `tunedA` | 0.15 | 0.01 | 0 | 0.6956 | 0.6876 |
  | `tunedB` | 0.10 | 0.01 | 6 | 0.6722 | 0.6634 |
  | **`tunedC`** | **0.20** | **0.05** | **3** | **0.7356** | **0.7201** |

  The unregularized run overfit badly: dev Pearson peaked at 0.681 on epoch 2
  and fell to 0.540 by epoch 10, while training correlation climbed to 0.943.
  `tunedB` freezes half the network and lands below `tunedA`, which freezes
  nothing — aggressive freezing costs more than it saves. `tunedC` uses
  stronger dropout, stronger weight decay, and a light three-layer freeze
  chosen from Experiment 5's finding that the bottom layers barely move under
  STS fine-tuning. Post-hoc mean-centering adds 0.0035 Pearson on top, to
  0.7391.

  **Seed replicates**, `compare_seeds.py`, two additional seeds with nothing
  else changed:

  | Seed | Dev Pearson | Dev Spearman |
  |---|---:|---:|
  | 11711 (the number quoted above) | 0.7356 | 0.7201 |
  | 2026 | 0.7339 | 0.7217 |
  | 42 | 0.7121 | 0.7014 |
  | **mean** | **0.7272** | **0.7144** |
  | spread (max − min) | 0.0235 | 0.0203 |

  **Layer-11 readout**, `--readout_layer 11`, same config and seed as
  `tunedC` — Experiment 3's residual probe found layer 11 carries *more*
  non-lexical signal than layer 12 (0.405 vs 0.384), which raises the obvious
  question of whether the trained readout should move there too:

  | Readout | Dev Pearson | Dev Spearman |
  |---|---:|---:|
  | Layer 12 (`tunedC`) | 0.7356 | 0.7201 |
  | Layer 11 (`tunedC_L11`) | 0.7104 | 0.6966 |

- **Discussion.** `tunedC` at Spearman 0.7201 is the first configuration in
  this project to clear the word-overlap floor by a real margin — neither the
  baseline nor the unregularized run managed it. On the seed question: the
  0.7356 quoted as "the" `tunedC` number is the best of three seeds, and the
  honest average for this configuration is 0.7272. The 0.024-Pearson spread
  is wider than several differences this report treats as findings elsewhere.
  It does not threaten the large gaps (baseline's 0.4636, or `tunedA`'s
  0.6956 are far outside seed noise), but it does mean `tunedA` vs `tunedB`,
  which differ by only 0.023, should be read as unresolved rather than
  settled — see [Limitations](#limitations).

  On layer 11: reading from it costs 0.025 Pearson at a matched seed, twice
  the seed-to-seed spread, so probably a real regression rather than noise,
  though with one seed each this should not be pushed further. The useful
  lesson generalizes beyond this one ablation: a probe measuring what a
  *frozen* representation contains does not predict what a *trained* readout
  can use. Layer 12 gets directly optimized by the loss; layer 11 is only
  shaped indirectly, and whatever extra signal a probe finds there is
  apparently not in a form the cosine readout can exploit. This distinction
  matters again in Experiment 3's full-layer table for the two-stage model —
  elevated probe signal at layers 10–12 there is not a claim about what a
  trained readout at those layers would score, for the same reason.

### 7. Pretraining the encoder on natural language inference

- **Question.** Every experiment so far says the same thing from a different
  angle: 5,719 STS-B pairs is not much to learn semantics from, and the model
  responds by leaning on word overlap instead. If the fix is more data, can
  data from a *different* task — one where word overlap does not work — teach
  the encoder something STS-B alone cannot?
- **Expectation.** An improvement over `tunedC`, though the size and mechanism
  were open questions going in.
- **Change.** **Natural language inference** — given two sentences, decide
  whether the first implies, contradicts, or is neutral to the second —
  cannot be solved by word overlap: "a man is playing guitar" and "a man is
  not playing guitar" share almost every word and are direct contradictions.
  SNLI and MultiNLI are combined into 942,069 training pairs, about 165 times
  the size of STS-B. `nli_pretrain.py` trains a **bi-encoder** on this — each
  sentence encoded separately, exactly as the STS model does it, rather than
  joined into one sequence, because a joined model would score higher on
  inference itself but produce no reusable sentence vector, and the sentence
  vector is the entire point. One epoch reaches 79.31% accuracy on held-out
  inference data; the inference classifier is then discarded and only the
  encoder kept, fine-tuned on STS-B.
- **Result.** The first attempt reused `tunedC`'s recipe unchanged, and lost:

  | Run | Starting point | Recipe | Dev Pearson | Dev Spearman |
  |---|---|---|---:|---:|
  | `tunedC` | plain BERT | lr 1e-5, 6 epochs, freeze 3 | 0.7356 | 0.7201 |
  | `fromNLI-tunedC` | NLI encoder | same as `tunedC` | 0.7144 | 0.7198 |

  Four things were changed at once for the second attempt: dropped the
  bottom-layer freezing, halved the learning rate to 5e-6, cut to 4 epochs
  with tighter early stopping (matching the 2–4 epoch STS regression stage in
  Reimers and Gurevych, 2019), and added 100 steps of linear warmup (required
  a new `--warmup_steps` flag, defaulting to 0 so every earlier run is
  unaffected):

  | Run | Dev Pearson | Dev Spearman |
  |---|---:|---:|
  | `tunedC` (best single-stage, mean-centered) | 0.7391 | 0.7238 |
  | `fromNLI-tunedC` (NLI + unchanged recipe) | 0.7144 | 0.7198 |
  | **`fromNLI-unfrozen-warmup`** | **0.7432** | **0.7457** |

  **Seed replicates**, same procedure as Experiment 6:

  | Seed | Dev Pearson | Dev Spearman |
  |---|---:|---:|
  | 11711 | 0.7432 | 0.7457 |
  | 2026 | 0.7436 | 0.7460 |
  | 42 | 0.7388 | 0.7411 |
  | **mean** | **0.7419** | **0.7443** |
  | spread (max − min) | 0.0048 | 0.0049 |

  **Non-lexical signal, same probe and bootstrap as Experiment 3**, this time
  with `tunedC` as the baseline instead of `pretrained`:

  | Measurement at layer 12 | `tunedC` | `fromNLI` | Difference | 95% CI | Verdict |
  |---|---:|---:|---:|---|---|
  | Non-lexical signal (residual probe) | 0.384 | **0.463** | +0.078 | [+0.038, +0.119] | **real** |
  | Reliance on word overlap | 0.705 | 0.687 | −0.018 | [−0.044, +0.010] | not distinguishable |

  **The control run.** Four things changed between `tunedC` and the two-stage
  model at once — starting checkpoint, freezing, learning rate, warmup — so
  the obvious objection is that the gentler recipe alone did the work and the
  NLI data was incidental. Tested directly, with the NLI checkpoint removed
  and nothing else altered:

  | Run | Starting point | Recipe | Dev Pearson | Dev Spearman |
  |---|---|---|---:|---:|
  | `tunedC` (mean-centered) | plain BERT | old recipe | 0.7391 | 0.7238 |
  | **`control-newrecipe`** (mean-centered) | **plain BERT** | **new recipe** | **0.7070** | **0.6861** |
  | `fromNLI-unfrozen-warmup` | NLI encoder | new recipe | **0.7432** | **0.7457** |

- **Discussion.** This is our best model, and the one whose weights are
  published (see [Reproduction](#reproduction)). It beats `tunedC` by 0.004
  Pearson and 0.022 Spearman on the single-seed comparison — modest — but two
  further findings change how that number should be read. First, mean-
  centering, which helped every single-stage model, *hurts* this one by 0.009
  Pearson: an encoder trained on a million sentence pairs apparently does not
  have the same geometric distortion centering was correcting for, so the
  pipeline correctly keeps the uncentered predictions here specifically.
  Second, comparing 3-seed means rather than single best-of-three seeds
  widens the gap considerably, since `tunedC`'s 0.7356 was its luckiest of
  three draws:

  | | `tunedC` | `fromNLI` | Gap |
  |---|---:|---:|---:|
  | Mean dev Pearson over 3 seeds | 0.7272 | 0.7419 | +0.0147 |
  | Mean dev Spearman over 3 seeds | 0.7144 | 0.7443 | **+0.0299** |

  The two-stage model is also **about five times more stable across seeds**:
  standard deviation 0.0027 against `tunedC`'s 0.0131, spread 0.005 against
  0.024. Starting from an encoder that already knows something about sentence
  meaning makes the outcome much less dependent on which random draw you got
  — for a 5,719-pair training set, arguably the more practically useful of
  the two benefits.

  This is the first intervention in the whole report that adds non-lexical
  signal that can actually be detected: +0.078 over `tunedC`, more than three
  times what six epochs of STS-B fine-tuning bought on plain BERT (+0.023,
  which could not clear zero), with a confidence interval nowhere near zero.
  It does this without pushing the model further toward word matching — the
  reliance-on-overlap row drifts slightly in the good direction, though not
  by enough to claim on its own. The gap holds across the upper half of the
  network rather than appearing only at the readout layer (layers 10, 11, 12:
  `fromNLI` 0.433 / 0.466 / 0.463 against `tunedC` 0.395 / 0.405 / 0.384 —
  full table in [Experiment 3](#3-does-the-model-know-anything-beyond-word-overlap)).
  This is the same probe-vs-trained-readout distinction as Experiment 6's
  layer-11 result: what's elevated here is signal present in a *frozen*
  layer, not what a *trained* cosine head extracts from it, so it does not
  reopen that earlier finding.

  ![Paired bootstrap, two-stage model against tunedC](../../analysis/2_Semantic_Textual_Similarity/plots/residual_bootstrap_ci_fromNLI_vs_tunedC.png)

  *Left panel non-lexical signal, right panel reliance on word overlap, both
  at layer 12. On the left the error bars barely overlap and `fromNLI` sits
  clearly above — the whole finding. On the right they overlap almost
  completely, meaning the extra signal did not come at the cost of leaning
  harder on shared words.*

  The control run is what licenses saying "NLI pretraining did this" instead
  of "something in that run did this." The new recipe applied to plain BERT
  scores 0.7070 — not only far below the two-stage model's 0.7432 but 0.032
  *below* `tunedC`, the model it was meant to improve on. The gentler recipe
  alone makes things worse: fewer epochs at half the learning rate undertrains
  a network that has never seen a sentence-level task, while the same
  restraint is exactly right for one that has already moved once. Recipe and
  checkpoint are not two independent contributions; they only work together.
  What remains open: the recipe was never swept for either starting point, so
  neither is necessarily the best available for its own checkpoint — the
  control rules the recipe out as the *source* of the gain, not as a claim
  that this exact recipe is optimal.

## Results

| Run | Starting point | Dev Pearson | Dev Spearman | Notes |
|---|---|---:|---:|---|
| Word overlap (no model) | — | 0.662 | 0.670 | lexical floor |
| Baseline Part 01 | plain BERT, `pooler_output` | 0.4636 | not recorded | — |
| `meanpool` | plain BERT, unregularized | 0.681 | not recorded | overfit, dropout bug |
| `tunedA` | plain BERT | 0.6956 | 0.6876 | dropout 0.15, wd 0.01, no freeze |
| `tunedB` | plain BERT | 0.6722 | 0.6634 | dropout 0.10, wd 0.01, freeze 6 |
| `tunedC` (seed 11711) | plain BERT | 0.7356 | 0.7201 | dropout 0.20, wd 0.05, freeze 3 |
| `tunedC` (seed 2026) | plain BERT | 0.7339 | 0.7217 | replicate |
| `tunedC` (seed 42) | plain BERT | 0.7121 | 0.7014 | replicate |
| `tunedC`, mean-centered | plain BERT | 0.7391 | 0.7238 | post-hoc |
| `tunedC_L11` | plain BERT | 0.7104 | 0.6966 | readout at layer 11 instead of 12 |
| `fromNLI-tunedC` | NLI encoder | 0.7144 | 0.7198 | `tunedC` recipe, unmodified |
| `control-newrecipe`, mean-centered | plain BERT | 0.7070 | 0.6861 | new recipe, no NLI checkpoint |
| `fromNLI-unfrozen-warmup` (seed 11711, **submitted**) | NLI encoder | **0.7432** | **0.7457** | new recipe |
| `fromNLI-unfrozen-warmup` (seed 2026) | NLI encoder | 0.7436 | 0.7460 | replicate |
| `fromNLI-unfrozen-warmup` (seed 42) | NLI encoder | 0.7388 | 0.7411 | replicate |

| Configuration | Mean Pearson (3 seeds) | Mean Spearman (3 seeds) | Seed spread (Pearson) |
|---|---:|---:|---:|
| `tunedC` | 0.7272 | 0.7144 | 0.0235 |
| **`fromNLI-unfrozen-warmup`** | **0.7419** | **0.7443** | **0.0048** |

| | Non-lexical signal, layer 12 | Distinguishable from its own starting point? |
|---|---:|---|
| `pretrained` | 0.361 | n/a |
| `tunedC` | 0.384 | no, CI [−0.022, +0.068] |
| **`fromNLI`** | **0.463** | yes, CI [+0.038, +0.119] |

The submitted test predictions in `predictions/bert/sts-similarity-test-output.csv`
and the dev predictions in
`analysis/2_Semantic_Textual_Similarity/sts-similarity-dev-output.csv` (moved
out of `predictions/` per the tutor's instruction that only the test file
belongs there) come from `fromNLI-unfrozen-warmup`, seed 11711, uncentered
(centering hurts this checkpoint by 0.009 Pearson). Dev predictions score Pearson 0.7432,
Spearman 0.7457 against gold, with full 1,430/1,430 id coverage on both dev
and test files. Report the 3-seed mean (0.7419 / 0.7443) rather than the
single-seed number as the figure the method should be judged on.

## Diagnostics

Eight scripts, each isolating a different question, all under
`analysis/2_Semantic_Textual_Similarity/`, writing tracked JSON under `diag/`
and figures under `plots/`:

- **`lexical_baseline_check.py`** — the zero-parameter word-overlap baseline
  (Experiment 2). Establishes the lexical floor everything else is measured
  against.
- **`pooling_geometry_analysis.py`** — sweeps 12 layers × 4 poolings × raw/
  centered cosine for five checkpoints (Experiment 1). Also the source of the
  anisotropy statistics (cosine mean/std per cell) used to explain why `[CLS]`
  underperforms.
- **`layer_analysis.py`** — `[CLS]`-only, layer by layer, deliberately
  narrower than `pooling_geometry_analysis.py` so the two do not duplicate
  each other (Experiment 2's full-layer table).
- **`residualized_probe_analysis.py`** + **`residual_bootstrap.py`** — the
  residualized non-lexical probe and its paired-bootstrap significance test
  (Experiments 3 and 7). The bootstrap resamples dev examples with probe fits
  held fixed; it does not capture probe-refit or training-seed variance —
  see [Limitations](#limitations).
- **`linear_alignment_probe.py`** — the frozen-feature linear-correction
  ablation, both identity-init and reduced-rank random-init variants
  (Experiment 4).
- **`relexicalization_plot.py`** — builds the Experiment 5 figure directly
  from `residualized_probe_analysis.py`'s tracked JSON, no forward passes of
  its own. Run last in `run_all_analysis.py`, and only when all five of
  `random_init`/`pretrained`/`part1`/`meanpool`/`tunedC` were requested,
  since it reads that fixed comparison set rather than an arbitrary subset.
- **`compare_seeds.py`** — reloads full checkpoints (not just `bert.*`
  weights) and calls each one's own `predict_similarity`, so it reproduces
  each checkpoint's training-time pooling and readout layer rather than
  imposing one convention. This is what makes it valid to put `tunedC_L11` in
  the same table as the seed replicates (Experiments 6 and 7).
- **`apply_centering.py`** — decides raw vs. mean-centered predictions per
  checkpoint on dev and applies the same choice to test, with the centering
  vector estimated on train sentences only. Also the script that regenerates
  the canonical submission files from an existing checkpoint directly,
  without retraining, since `multitask_classifier.py`'s `__main__` always
  trains before predicting.

## Reproduction

```bash
# Part 1 baseline
python multitask_classifier.py \
    --task sts --option finetune \
    --epochs 10 --lr 1e-5 --batch_size 32 \
    --use_gpu --seed 11711

# Best single-stage model, tunedC
python multitask_classifier.py \
    --task sts --option finetune \
    --epochs 6 --patience 3 --lr 1e-5 --batch_size 32 \
    --bert_dropout 0.20 --weight_decay 0.05 --freeze_bert_layers 3 \
    --use_gpu --seed 11711 --run_name tunedC

# Best overall model, two stages
python analysis/2_Semantic_Textual_Similarity/preprocess_nli.py
python analysis/2_Semantic_Textual_Similarity/nli_pretrain.py \
    --nli_train data/nli-train.csv --nli_dev data/nli-dev.csv \
    --filepath models/nli-biencoder.pt \
    --batch_size 32 --lr 2e-5 --epochs 1 --use_gpu

python multitask_classifier.py \
    --task sts --option finetune \
    --epochs 4 --patience 2 --lr 5e-6 --batch_size 32 \
    --bert_dropout 0.20 --weight_decay 0.05 --warmup_steps 100 \
    --init_from_checkpoint models/nli-biencoder.pt \
    --use_gpu --seed 11711 --run_name fromNLI-unfrozen-warmup

# The full analysis suite behind Experiments 1-5
python analysis/2_Semantic_Textual_Similarity/run_all_analysis.py \
    --checkpoints random_init pretrained part1 meanpool tunedC --use_gpu

# The rank-reduced, random-init variant of Experiment 4's linear alignment
# (rank 64/128/256 plus the completing full-rank point, all on the pretrained
# checkpoint's layer-12 CLS representation)
for RANK in 64 128 256; do
    python analysis/2_Semantic_Textual_Similarity/linear_alignment_probe.py \
        --checkpoints pretrained --layer 12 --pooling cls \
        --rank $RANK --no-identity_init --use_gpu
done
python analysis/2_Semantic_Textual_Similarity/linear_alignment_probe.py \
    --checkpoints pretrained --layer 12 --pooling cls \
    --no-identity_init --use_gpu

# Seed replicates and the layer-11 ablation (Experiments 6 and 7)
sbatch scripts/2_Semantic_Textual_Similarity/run_eval_checkpoints.sh

# The control run (Experiment 7)
sbatch scripts/2_Semantic_Textual_Similarity/run_sts_control.sh

# Canonical submission files, regenerated directly from the best checkpoint
sbatch scripts/2_Semantic_Textual_Similarity/run_final_predictions.sh
```

**Released weights.** The submitted model — the NLI-pretrained encoder,
fine-tuned with the adjusted recipe, seed 11711, dev Pearson 0.7432 — is
published at
[`minbert-sts-nli-meanpool`](https://huggingface.co/ajaysdhillon14/minbert-sts-nli-meanpool).
It stores only the BERT encoder weights: there is no separate similarity head
to load, since scoring is a parameter-free cosine over masked mean-pooled
sentence vectors.

Tracked evidence:

- `analysis/2_Semantic_Textual_Similarity/diag/*.json` — one report per
  script per checkpoint; every table in this document traces back to one of
  these files.
- `predictions/bert/sts-similarity-test-output.csv` — canonical submitted
  test prediction.
- `analysis/2_Semantic_Textual_Similarity/sts-similarity-dev-output.csv` —
  canonical dev prediction; moved out of `predictions/` since only the test
  file belongs there.
- `analysis/2_Semantic_Textual_Similarity/plots/*.png` — every figure
  referenced above.

## Limitations

- **The residualization is an upper bound, not a measurement.** "No detectable
  extra signal" from STS-B fine-tuning alone means "not more than a small
  amount, and not even that much could be confirmed at this sample size," not
  "provably zero." Symmetrically, the two-stage model's +0.078 gain is an
  upper bound on what NLI pretraining added, not an exact figure.
- **Seed coverage is uneven.** `tunedC` and the two-stage model are now
  three-seed results, but `tunedA`, `tunedB`, `meanpool` and the control run
  are each single runs. `tunedC`'s own spread (0.024 Pearson) is wider than
  the 0.023 gap between `tunedA` and `tunedB`, so that particular ordering
  should be read as unresolved rather than as a finding.
- **The probe and bootstrap analyses in Experiments 3–5 all ran against the
  seed-11711 checkpoints only**, and seed 11711 turned out to be `tunedC`'s
  luckiest of three. The effects found there are much larger than the seed
  spread, so the conclusions are unlikely to flip, but they currently
  describe one draw rather than the configuration in general.
- **Every bootstrap here resamples dev examples with probe fits held fixed**,
  so none of them capture variance from refitting a probe or retraining a
  model from scratch. The seed tables are the closest this report gets to
  that second kind of variance, and they cover two configurations out of the
  seven trained.
- **No recipe sweep for either starting point.** The control run establishes
  that the recipe alone cannot explain the two-stage gain, but neither the
  old nor the new recipe was swept for its own starting point, so neither is
  necessarily the best available for it.
- **No external data beyond SNLI/MultiNLI**, both public and disclosed here
  and in `preprocess_nli.py`. No official STS-B test labels were read at any
  point; every reported number is a development-split or held-out-train
  score.
- **Not yet tested:** whether re-lexicalization is specific to BERT (a
  RoBERTa run would help distinguish that), whether it shows up in attention
  patterns rather than just output representations, and whether these
  improvements survive an adversarial evaluation set built to defeat word
  overlap the way PAWS does for the QQP task in this project. Also
  unreplicated: `tunedA`, `tunedB`, `meanpool`, `control-newrecipe`, and the
  full ablation table in Experiment 6, which currently carries no confidence
  intervals at all.

## References

- Reimers, N. and Gurevych, I. (2019). [Sentence-BERT: Sentence Embeddings
  using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). *EMNLP
  2019*.
- Huang, J., Tang, D., Zhong, W., Lu, S., Shou, L., Gong, M., Jiang, D., and
  Duan, N. (2021). [WhiteningBERT: An Easy Unsupervised Sentence Embedding
  Approach](https://aclanthology.org/2021.findings-emnlp.23/). *Findings of
  EMNLP 2021*.
- Mosbach, M., Khokhlova, A., Hedderich, M. A., and Klakow, D. (2020). [On the
  Interplay Between Fine-tuning and Sentence-Level Probing for Linguistic
  Knowledge in Pre-Trained Transformers](https://aclanthology.org/2020.blackboxnlp-1.7/).
  *BlackboxNLP 2020*, pages 68-82.
- Hewitt, J. and Liang, P. (2019). [Designing and Interpreting Probes with
  Control Tasks](https://aclanthology.org/D19-1275/). *EMNLP 2019*.
- Ethayarajh, K. (2019). [How Contextual are Contextualized Word
  Representations? Comparing the Geometry of BERT, ELMo, and GPT-2
  Embeddings](https://aclanthology.org/D19-1006/). *EMNLP 2019*.
- He, R., Zha, S., and Wang, M. (2019). [Reducing BERT Pre-Training Time from 3
  Days to 76 Minutes](https://arxiv.org/abs/1904.00962). (Warmup and
  large-batch fine-tuning stability.)
- Bowman, S. R., Angeli, G., Potts, C., and Manning, C. D. (2015). [A Large
  Annotated Corpus for Learning Natural Language Inference](https://aclanthology.org/D15-1075/).
  *EMNLP 2015*. (SNLI.)
- Williams, A., Nangia, N., and Bowman, S. R. (2018). [A Broad-Coverage
  Challenge Corpus for Sentence Understanding through
  Inference](https://aclanthology.org/N18-1101/). *NAACL 2018*. (MultiNLI.)
- Young, P., Lai, A., Hodosh, M., and Hockenmaier, J. (2014). [From Image
  Descriptions to Visual Denotations: New Similarity Metrics for Semantic
  Inference over Event Descriptions](https://aclanthology.org/Q14-1006/).
  *Transactions of the Association for Computational Linguistics* 2: 67-78.
  (Flickr30k, CC BY-SA — source of SNLI's premise sentences, cited separately
  per SNLI's own attribution requirement.)
