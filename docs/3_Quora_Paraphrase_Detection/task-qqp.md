# Quora Question Pairs (QQP)

Binary paraphrase detection over 135,134 training and 33,783 development
question pairs. The metric is development accuracy at a 0.5 decision threshold.
The final individual model combines joint cross-encoding, swap augmentation and
R-Drop; the submitted prediction rule is a five-checkpoint equal-weight
probability ensemble with one tuned threshold.

## Contents

- [Outcome](#outcome) — the headline numbers
- [Architecture](#architecture) — what Part 2 changed and why
- [Experimental protocol](#experimental-protocol)
- [Experiments](#experiments) — one question per subsection
- [Results](#results) — full tables including the negative results
- [Diagnostics](#diagnostics) — the four measurements behind every row
- [Reproduction](#reproduction) · [Limitations](#limitations) · [References](#references)

## Outcome

| Model | Dev accuracy | PAWS accuracy | Swap flip rate |
|---|---:|---:|---:|
| Part 1 baseline (additive bi-encoder) | 0.779 | 0.555 | 0.092 |
| Best individual Part 2 model (swap + R-Drop) | 0.895 | 0.477 | **0.022** |
| Most robust Part 2 model (swap + 20% PAWS replay) | 0.893 | **0.918** | 0.028 |
| Final ensemble, cross-fitted estimate | 0.898 | — | — |
| Final ensemble, development refit¹ | **0.901** | — | — |

¹ The refit reuses development examples for both selection and evaluation. It
is reported for transparency; **0.898** is the less biased estimate of the
selection procedure, and it is the number that should be compared against a
single model.

## Architecture

Part 1 encoded each question independently, concatenated the two pooled
vectors, and applied one linear classifier. That logit is *additive* in the two
questions: it can measure how paraphrase-like each question looks on its own,
but it cannot express which word in `q1` corresponds to which word in `q2`.

Part 2 encodes one joint sequence, `[CLS] q1 [SEP] q2 [SEP]`, and passes the
segment IDs into minBERT so that BERT's pretrained segment-B embedding is
active. Every layer of self-attention can then attend across the pair.

```mermaid
flowchart LR
    P[Question pair] --> S{Training source}
    S -->|QQP| A[Optional swap augmentation]
    S -->|PAWS train| A
    A --> T["[CLS] q1 [SEP] q2 [SEP]<br/>segment IDs 0 and 1"]
    T --> B[Shared minBERT cross-encoder]
    B --> D1[Dropout pass 1]
    B --> D2[Dropout pass 2]
    D1 --> Z1[Binary logit z1]
    D2 --> Z2[Binary logit z2]
    Z1 --> C[Average BCE + symmetric KL]
    Z2 --> C
    C --> U[Parameter update]
```

At inference time each selected checkpoint produces a paraphrase probability,
the five probabilities are averaged, and one fixed threshold is applied:

```mermaid
flowchart LR
    X[Question pair] --> M1[R-Drop, seed 11711]
    X --> M2[Base, seed 1234]
    X --> M3[Closure + swap, seed 42]
    X --> M4[PAWS 10%, seed 11711]
    X --> M5[Closure, seed 42]
    M1 --> AVG[Equal probability mean]
    M2 --> AVG
    M3 --> AVG
    M4 --> AVG
    M5 --> AVG
    AVG --> TH[Threshold 0.598]
    TH --> Y[Paraphrase prediction]
```

## Experimental protocol

Unless an ablation says otherwise:

| Setting | Value |
|---|---:|
| Learning rate | `2e-5` |
| Batch size | 32 |
| Epochs | 4 |
| Dropout | 0.1 |
| Weight decay | 0.01 |
| Warmup ratio | 0.06, then linear decay |
| Gradient clipping | 1.0 |
| Early-stopping patience | 2 |
| Early-stopping minimum delta | 0.0005 |
| Main screen seed | 11711 |

Every checkpoint is scored on the full 33,783-example development split with
five diagnostics: accuracy at threshold 0.5, tuned-threshold accuracy, the swap
flip rate, accuracy per lexical-overlap × label cell, and zero-shot PAWS-Wiki
validation accuracy. Official test labels are never read.

## Experiments

### 1. Cross-encoding versus the additive baseline

- **Question.** Does the Part 1 result reflect a weak encoder, or a head that
  structurally cannot represent pair interaction?
- **Expectation.** A large gain, because paraphrase detection depends on
  alignment between the two questions.
- **Change.** The joint sequence and segment IDs replace two independent passes;
  `e1a` keeps the Part 1 optimizer recipe, `e1b` uses the standard one.
- **Result.** 0.779 → 0.889 (`e1a`) and 0.890 (`e1b`).
- **Discussion.** This is by far the largest single improvement in the task, and
  it is architectural rather than a matter of tuning: `e1a` gets almost all of
  it while still using the old recipe. Note that PAWS accuracy *drops* from
  0.555 to 0.472 — the cross-encoder becomes better at QQP partly by exploiting
  lexical overlap, which PAWS is built to punish.

### 2. Re-initialising the top layers

- **Question.** Does the ICLR 2021 recipe of Zhang et al. — re-initialising
  BERT's most pretraining-specialised top layers — help here?
- **Expectation.** Little or nothing: that result is reported for *small* data,
  and QQP has 135k training pairs.
- **Change.** `e2` re-initialises the top two encoder layers and the pooler.
- **Result.** 0.884, i.e. 0.007 *below* the matched cross-encoder.
- **Discussion.** As expected, and kept as a negative result. Re-initialisation
  is a variance-reduction technique for the small-data regime; with this much
  supervision, discarding pretrained top layers only costs information.

### 3. Swap augmentation

- **Question.** The QQP relation is symmetric — is the model's prediction?
- **Expectation.** Little accuracy change, a large flip-rate reduction.
- **Change.** `e3` adds `(q2, q1, y)` for every training pair.
- **Result.** Accuracy 0.892 (+0.001), flip rate 0.046 → **0.026**.
- **Discussion.** Confirmed. Order invariance is not learned for free by a
  cross-encoder, and it is cheap to impose. Across three seeds `e3` also has the
  best mean accuracy of the augmentation family (0.892 ± 0.001).

### 4. Transitive-closure augmentation (negative result)

- **Question.** Paraphrase is transitive, so `(a,b)` and `(b,c)` positives imply
  `(a,c)`. Does mining the training graph for these implied pairs add
  information the model cannot see from surface form?
- **Expectation.** A gain concentrated on *low-overlap positives*, which are the
  pairs surface similarity cannot solve.
- **Change.** Six variants: the full closure (`e4`, 99.86% precise when checked
  against development labels), 25% and 50% doses (`e5b`, `e5c`), derived pairs
  down-weighted to 0.5 (`e6`), a size-matched control that *replaces* labelled
  positives instead of adding them (`e5`), and closure combined with swap
  (`e43`). A seventh run (`e7`) also added derived negatives, which are only
  77.4% precise.
- **Result.** Low-overlap-positive accuracy rose monotonically with dose,
  0.842 → 0.861, exactly as predicted. Aggregate accuracy did not improve at any
  dose (best 0.891, against 0.892 for swap augmentation alone), the size-matched
  replacement control dropped to 0.880, and derived negatives hurt (0.887).
- **Discussion.** This is the most instructive negative result in the task. The
  augmentation does precisely what it was designed to do on the subgroup it
  targets, and still does not help overall. The dose–response and the
  replacement control together show why: it shifts the decision boundary towards
  predicting *paraphrase* rather than adding usable information, so the subgroup
  gain is paid for elsewhere. Reporting only the subgroup number would have been
  misleading, which is why all seven closure runs stay in the results table.

### 5. R-Drop

- **Question.** Can consistency regularisation improve generalisation without
  changing the architecture or the inference cost?
- **Expectation.** A small, reliable in-domain gain; no reason to expect
  robustness to lexical shortcuts.
- **Change.** `rd05` passes every batch twice with independent dropout masks and
  adds the symmetric Bernoulli KL between the two logits with `α = 0.5`.
- **Result.** **0.895** (+0.003 over the seed-matched `e3`), flip rate
  **0.022** — the best value of both in the whole study. PAWS accuracy is
  unchanged at 0.477.
- **Discussion.** Matches the expectation. Interestingly it also reduces the
  flip rate below swap augmentation alone: forcing the model to be invariant to
  its own dropout noise apparently also makes it less sensitive to the
  presentation order.

### 6. PAWS-Wiki replay

- **Question.** The cross-encoder relies partly on lexical overlap. Can that
  shortcut be removed by training on adversarial high-overlap pairs?
- **Expectation.** A large PAWS gain and a small in-domain cost, since 10–20%
  of the update budget is spent on a different distribution.
- **Change.** `paws10`/`paws20` replace 10%/20% of QQP updates with PAWS-Wiki
  *training* batches; the total update budget is held fixed. PAWS validation is
  diagnostic only and is refused by the loader as a training source.
- **Result.** PAWS accuracy 0.477 → 0.902 (10%) and **0.918** (20%), with QQP
  accuracy essentially unchanged at 0.892 and 0.893.
- **Discussion.** The gain is much larger than expected and the in-domain cost
  much smaller. The shortcut is therefore not load-bearing for QQP itself: the
  model was using overlap because it was sufficient, not because it was
  necessary. Note what this means for reporting — R-Drop and PAWS replay each
  win on a different axis, and a single accuracy column would hide that
  entirely.

### 7. Ensemble selection

- **Question.** Fifteen checkpoints already exist. How much does combining them
  add, and how much of that is selection bias?
- **Expectation.** A modest gain, and a visible gap between a naively refit
  score and an honest one.
- **Change.** Within each of five stratified folds, greedy member selection and
  exact threshold fitting use four folds and predict the held-out fold, so each
  development example is predicted exactly once by a rule that never saw it.
  The rule is then refit once on all development data and applied unchanged.
- **Result.** Cross-fitted 0.898; refit 0.901; the refit gain over R-Drop is
  0.006 with a paired-bootstrap 95% interval `[0.004, 0.008]` and corrected
  Monte-Carlo `p < 0.001` over 2,000 resamples.
- **Discussion.** The 0.003 gap between refit and cross-fitted score is exactly
  the optimism that reporting only the refit number would hide. The ensemble is
  a real but small improvement, and it is reported with both numbers.

## Results

### Architecture and augmentation study

| Run | Change | Dev accuracy | Low-overlap positives | PAWS | Flip rate |
|---|---|---:|---:|---:|---:|
| Part 1 | additive bi-encoder | 0.779 | 0.780 | 0.555 | 0.092 |
| `e1a` | cross-encoder, Part 1 recipe | 0.889 | 0.850 | 0.485 | 0.055 |
| `e1b` | cross-encoder, standard recipe | 0.890 | 0.842 | 0.472 | 0.046 |
| `e2` | re-initialise top two layers | 0.884 | 0.834 | 0.485 | 0.046 |
| `e3` | swap augmentation | 0.892 | 0.852 | 0.479 | 0.026 |
| `e4` | full transitive closure | 0.891 | 0.861 | 0.464 | 0.047 |
| `e5b` | 25% closure dose | 0.890 | 0.849 | 0.474 | 0.053 |
| `e5c` | 50% closure dose | 0.889 | 0.853 | 0.478 | 0.049 |
| `e6` | closure weight 0.5 | 0.889 | 0.848 | 0.456 | 0.047 |
| `e5` | fixed-size replacement control | 0.880 | 0.820 | 0.476 | 0.057 |
| `e7` | closure + derived negatives | 0.887 | 0.834 | 0.489 | 0.056 |
| `e43` | closure + swap | 0.888 | 0.857 | 0.478 | 0.025 |

### Seed variation

These runs already existed and are retained only to quantify the noise floor
against which the improvements above must be read.

| Run | Seed 11711 | Seed 42 | Seed 1234 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| `base` | 0.891 | 0.891 | 0.890 | 0.891 ± 0.001 |
| `e3` | 0.892 | 0.892 | 0.893 | **0.892 ± 0.001** |
| `e4` | 0.891 | 0.889 | 0.888 | 0.889 ± 0.002 |
| `e43` | 0.888 | 0.890 | 0.890 | 0.889 ± 0.001 |

Each cell is the best-epoch development accuracy of that run. Only the seed
11711 column has a tracked diagnostic report under
`analysis/3_Quora_Paraphrase_Detection/diag/`; the seed 42 and 1234 runs exist
as checkpoints and training logs, and were scored for the ensemble rather than
diagnosed individually, so their values come from the training logs. They are
quoted here only to establish the noise floor, and no claim in this report
rests on them alone.

The seed spread is roughly ±0.001–0.002, so the +0.003 R-Drop gain is at the
edge of what a single seed can establish, and the +0.111 cross-encoder gain is
far beyond it.

### Regulariser and robustness screens

| Run | Change from seed-matched `e3` | Dev accuracy | Delta | PAWS | Flip rate |
|---|---|---:|---:|---:|---:|
| `rd05` | R-Drop `α = 0.5` | **0.895** | **+0.003** | 0.477 | **0.022** |
| `paws10` | 10% PAWS replay | 0.892 | +0.001 | 0.902 | 0.026 |
| `paws20` | 20% PAWS replay | 0.893 | +0.001 | **0.918** | 0.028 |

### Final ensemble

| Estimate | Dev accuracy |
|---|---:|
| R-Drop reference at threshold 0.5 | 0.895 |
| Five-fold cross-fitted selection | **0.898** |
| Final five-member mean at threshold 0.5 | 0.899 |
| Final five-member mean at threshold 0.598 | **0.901** |

The selected probabilities have Brier score 0.081, 15-bin expected calibration
error 0.057, and negative log-likelihood 0.317.

## Diagnostics

Four diagnostics run for every checkpoint and are stored as JSON under
`analysis/3_Quora_Paraphrase_Detection/diag/`:

- **D1 — thresholds.** Accuracy at 0.5, the best threshold, and accuracy under
  symmetric averaging over the two question orders.
- **D2 — subgroups.** Accuracy per (lexical-overlap quartile × label) cell,
  which is what exposed the closure result.
- **D3 — out-of-distribution.** Zero-shot PAWS-Wiki validation accuracy.
- **D4 — order sensitivity.** Flip rate and mean probability change when the
  two questions are exchanged.

## Reproduction

```bash
# External data
bash scripts/3_Quora_Paraphrase_Detection/download_paws_wiki.sh

# Architecture controls
sbatch scripts/3_Quora_Paraphrase_Detection/train_architecture.sh e1b

# Matched training experiments
sbatch scripts/3_Quora_Paraphrase_Detection/train_experiments.sh base 11711
sbatch scripts/3_Quora_Paraphrase_Detection/train_experiments.sh e3 11711
sbatch scripts/3_Quora_Paraphrase_Detection/train_experiments.sh rd05 11711
sbatch scripts/3_Quora_Paraphrase_Detection/train_experiments.sh paws10 11711
sbatch scripts/3_Quora_Paraphrase_Detection/train_experiments.sh paws20 11711

# Diagnostics and final outputs
sbatch scripts/3_Quora_Paraphrase_Detection/run_diagnostics.sh rd05 paws10 paws20
sbatch scripts/3_Quora_Paraphrase_Detection/run_final_inference.sh plain
```

Every training launcher above passes `--engine v2`. The default engine is the
original loop shared with the SST, STS and ETPC tasks, which reads none of the
augmentation, regularisation or scheduling flags used here; running these
configurations by hand needs `--engine v2` too. The Part 1 baseline is the
exception, since it *was* produced by that original loop.

**Released weights.** The `rd05` checkpoint above is published at
[`minbert-qqp-crossencoder-rdrop`](https://huggingface.co/MahmoudMohamed/minbert-qqp-crossencoder-rdrop), as safetensors with a `config.json`
recording the architecture and the training recipe. It is the best *single*
model, not the submitted ensemble.

Tracked evidence:

- `analysis/3_Quora_Paraphrase_Detection/diag/*.json` — per-model diagnostics and the ensemble report
- `predictions/bert/quora-paraphrase-test-output.csv` — the submitted test
  predictions
- `analysis/3_Quora_Paraphrase_Detection/predictions/quora-paraphrase-{train,dev}-output.csv`
  — the matching final train and development predictions
- `tests/3_Quora_Paraphrase_Detection/test_qqp_part2.py` — loss, ensemble-selection and data-safety
  tests
- `tests/3_Quora_Paraphrase_Detection/test_reported_numbers.py` — recomputes every
  value in the tables above from the JSON reports and fails if the report and
  its source disagree

## Limitations

- The R-Drop and PAWS screens are single-seed. The seed table above puts the
  noise floor at roughly ±0.001–0.002, so +0.003 is a suggestive rather than a
  settled result.
- The ensemble is cross-fitted, but all fifteen candidate checkpoints were
  produced during development on this same development split. Cross-fitting
  removes the *selection* optimism, not the accumulated exposure of the split.
- PAWS replay uses external training data. This is disclosed here, in the
  README, and in the download script.
- Robustness claims are specific to PAWS-Wiki and to the measured swap
  transformation; they do not generalise to arbitrary adversarial inputs.

## References

- Liang et al. (2021), [R-Drop](https://proceedings.neurips.cc/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html).
- Zhang et al. (2019), [PAWS](https://aclanthology.org/N19-1131/).
- Zhang et al. (2021), [Revisiting Few-sample BERT Fine-tuning](https://openreview.net/forum?id=cO1IH43yUF).
- Xu et al. (2020), [self-ensemble and self-distillation](https://aclanthology.org/2020.acl-main.489/).
- Dror et al. (2018), [NLP significance testing](https://aclanthology.org/P18-1128/).
