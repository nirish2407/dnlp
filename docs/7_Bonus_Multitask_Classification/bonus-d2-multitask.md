# BONUS Task D.2 — one minBERT for SST, QQP, and STS

Appendix D.2 asks for a single model trained on Quora Question Pairs, the
Stanford Sentiment Treebank and Semantic Textual Similarity; a comparison
against models trained on each task alone; and at least one improvement to the
multitask average.

The baseline is a shared minBERT encoder with three task heads and proportional
task sampling. Two improvements are studied on top of it:

1. **Square-root task sampling**, which stops the 135k-example QQP split from
   consuming nine training steps in ten. This is the intervention that
   improves the average on every seed.
2. **A task-gated Mixture-of-Experts adapter** (MMoE, Ma et al., 2018), which
   is the submitted architecture. Four shared experts sit above the pooled
   representation and each task has its own gate.

A sparse, token-routed Mixture-of-Experts encoder in the style of Mixtral 8x7B
was also implemented and studied; it is reported at the end as a controlled
negative result, because it did not improve the average and the reasons why are
informative.

## Contents

- [Outcome](#outcome) — the headline comparison
- [Architecture](#architecture) — baseline, MMoE, and the controls
- [Task scheduling](#task-scheduling) — how each batch's task is chosen
- [Experimental protocol](#experimental-protocol)
- [Experiments](#experiments) — one question per subsection
- [Results](#results) — full tables, three seeds
- [Routing diagnostics](#routing-diagnostics) — what the gates learned
- [Sparse Mixture-of-Experts: a negative result](#sparse-mixture-of-experts-a-negative-result)
- [Reproduction](#reproduction) · [Limitations](#limitations) · [References](#references)

## Outcome

Development scores, mean ± sample standard deviation over seeds 11711, 42 and
1234. The selection metric is the equally weighted mean of SST accuracy, QQP
accuracy and STS Pearson correlation.

| Model | Parameters | SST | QQP | STS | Mean |
|---|---:|---:|---:|---:|---:|
| Three single-task models | 3 × 109.5M | **0.532** | **0.892** | 0.869 | **0.764** |
| Baseline — shared encoder, proportional sampling | 109.5M | 0.525 | 0.891 | 0.867 | 0.761 |
| Improvement 1 — square-root sampling | 109.5M | 0.514 | 0.889 | **0.883** | 0.762 |
| **Improvement 2 — task-gated MMoE (submitted)** | 110.7M | 0.520 | 0.883 | 0.882 | **0.762** |

Three findings, stated up front:

1. **Multitask training redistributes rather than improves.** STS gains 0.014
   Pearson, SST loses 0.018 accuracy, and the equally weighted mean barely
   moves. The case for the multitask model is that it reaches the single-task
   mean with **one encoder instead of three**.
2. **The task-sampling schedule is the improvement that replicates.**
   Square-root sampling beat proportional sampling on every seed, with
   non-overlapping distributions.
3. **The metric cannot separate the architectures.** The standard error of the
   reported mean is about 0.004 — larger than any architectural difference
   measured here. Claims below are restricted to effects outside that band.

## Architecture

### Multitask baseline

One encoder, three heads, one loss per batch. SST uses cross-entropy over five
classes. QQP and STS both use the Part 2 cross-encoding
`[CLS] a [SEP] b [SEP]` with segment IDs: QQP with binary cross-entropy, STS
with mean squared error on standardised targets that are transformed back and
clipped to `[0, 5]` only when predictions are written.

```mermaid
flowchart LR
    SST[SST sentence] --> B[Shared minBERT encoder]
    QQP[QQP sentence pair] --> B
    STS[STS sentence pair] --> B
    B --> P["Pooled [CLS] representation"]
    P --> HS[SST 5-class head]
    P --> HQ[QQP binary head]
    P --> HT[STS regression head]
```

### Task-gated Mixture-of-Experts (submitted architecture)

The submitted model adds the Multi-gate Mixture-of-Experts of Ma et al. (2018)
above the pooled representation. Four shared `768 → 192 → 768` GELU experts
transform the pooled vector, and **each task has its own gate** that decides how
to mix them:

```text
g_t(h) = softmax(W_t h + b_t)                 one gate per task t
z_t    = h + s · Σ_e g_t,e(h) · Expert_e(h)   learned residual scale s
y_t    = Head_t(z_t)
```

The learned residual scale starts at 0.1 and converges to 0.108, so the adapter
is a controlled perturbation of the shared representation rather than a
replacement for it. Routing is per *example* and the mixture is dense — every
expert runs for every input — which is what distinguishes this family from the
sparse encoder discussed later.

```mermaid
flowchart TB
    X[Task input] --> B[Shared minBERT]
    B --> H[Pooled representation h]
    H --> E1[Expert 1<br/>768-192-768]
    H --> E2[Expert 2]
    H --> E3[Expert 3]
    H --> E4[Expert 4]
    H --> GS[SST gate]
    H --> GQ[QQP gate]
    H --> GT[STS gate]
    E1 --> MS[SST mixture]
    E2 --> MS
    E3 --> MS
    E4 --> MS
    E1 --> MQ[QQP mixture]
    E2 --> MQ
    E3 --> MQ
    E4 --> MQ
    E1 --> MT[STS mixture]
    E2 --> MT
    E3 --> MT
    E4 --> MT
    GS --> MS
    GQ --> MQ
    GT --> MT
    MS --> RS[Residual + scale] --> HS[SST head]
    MQ --> RQ[Residual + scale] --> HQ[QQP head]
    MT --> RT[Residual + scale] --> HT[STS head]
```

Three controls isolate what the gating actually buys, all at matched training
settings: a **single residual expert** (extra depth, no routing), a **dense
residual MLP** whose matrix-weight count matches four experts (extra
parameters, no routing), and **OMoE**, four experts behind one *shared* gate
(input-dependent routing, but not task-specific).

```mermaid
flowchart LR
    H[Pooled minBERT h] --> SH[Shared<br/>no adapter]
    H --> E1[One residual expert]
    H --> DN[Dense residual MLP]
    H --> OM[Four experts<br/>one shared gate]
    H --> MM[Four experts<br/>one gate per task]
    SH --> HEAD[Task head]
    E1 --> HEAD
    DN --> HEAD
    OM --> HEAD
    MM --> HEAD
```

## Task scheduling

A natural epoch contains the sum of the three task dataloader lengths. Every
sampling strategy uses that same number of optimizer updates, so the schedules
differ only in the task mixture and never in the compute budget.

| Schedule | Sampling probability | Purpose |
|---|---|---|
| Proportional | `p(t) ∝ n_t` | valid shared-model baseline |
| Square root | `p(t) ∝ sqrt(n_t)` | reduce QQP dominance moderately |
| Uniform | `p(t) ∝ 1` | maximum small-task exposure |

When a sampled loader is exhausted it cycles with a freshly shuffled iterator.
Every update uses one task-homogeneous batch, one loss, gradient clipping,
AdamW, and the same warmup and decay schedule.

## Experimental protocol

| Setting | Value |
|---|---:|
| Optimizer | AdamW, learning rate `2e-5` |
| Batch size | 32 |
| Epochs | 4 |
| Dropout | 0.1 |
| Weight decay | 0.01 (not on biases or LayerNorm) |
| Warmup ratio | 0.06, then linear decay |
| Gradient clipping | 1.0 |
| Precision | bf16 autocast on A100 |
| Early stopping | patience 2, minimum delta 0.0005 |
| Selection metric | mean of SST accuracy, QQP accuracy, STS Pearson |
| Architecture screen seed | 11711 |
| Replication seeds | 42, 1234 (baseline, MMoE, and sparse MoE) |

Checkpoint selection uses the development mean. Official test labels are never
read; the test split is only used to write predictions.

## Experiments

Every configuration changes exactly one thing against a seed-matched
control. All numbers are development scores; official test labels are never
read.

### 1. Does multitask training help at all?

- **Question.** The task asks how one model trained on all three datasets
  compares with three models trained separately, and how each dataset
  influences the others.
- **Expectation.** A gain for the two small tasks (SST 7,898 and STS 5,719
  training examples) from QQP's 135,134, and a small cost on QQP itself.
- **Change.** One shared encoder with three heads, one task-homogeneous batch
  per update, against three independently fine-tuned models.
- **Result.** Half the expectation held, and the half that failed is the
  interesting one:

  | Task | Single-task | Multitask (`mt-sqrt`) | Transfer |
  |---|---:|---:|---:|
  | SST accuracy | 0.532 | 0.514 | **−0.018** |
  | QQP accuracy | 0.892 | 0.889 | −0.003¹ |
  | STS Pearson | 0.869 | 0.883 | **+0.014** |
  | Mean | 0.764 | 0.762 | −0.002 |

  ¹ **The QQP row is not recipe-matched, and its transfer is overstated.** The
  `st-qqp` control is trained with swap augmentation (`--aug_swap` in
  `scripts/7_Bonus_Multitask_Classification/train.sh`); no multitask run uses
  it, and `multitask_training.py` only augments when the flag is passed. The
  QQP study measures swap augmentation on its own at **+0.0013** (`e1b` 0.8904
  → `e3` 0.8916), so against a control without it the transfer would be about
  **−0.0017** rather than −0.0030 — roughly half. Both values sit far inside
  the ±0.004 resolution of this metric and neither changes a conclusion, but
  the comparison is confounded and the corrected estimate is the one to quote.
  The SST and STS controls carry no such flag and are matched; they are also
  where the finding actually is.

- **Discussion.** STS gains and SST loses, by roughly equal and opposite
  amounts. The pattern follows input format rather than dataset size: STS is a
  sentence-pair regression task encoded exactly like QQP, so 135k pairs of
  related supervision transfer directly to it; SST is single-sentence
  sentiment, shares no format with the other two, and is simply crowded out.
  QQP is large enough not to need help and pays a small price for sharing.
  On the aggregate the two effects cancel, so the multitask mean is
  indistinguishable from the single-task mean — but the multitask model
  reaches it with **one 109.5M-parameter encoder instead of three**, which is
  the real argument for it here.

### 2. How much should the largest task dominate?

- **Question.** QQP is 17x larger than STS. Does proportional sampling waste
  the small tasks?
- **Expectation.** Down-weighting QQP should trade QQP accuracy for STS.
- **Change.** `p(t) ∝ n_t^α` with α = 1.0, 0.5 and 0.0, at an identical
  optimizer-update budget.
- **Result.** Square-root sampling scored above proportional sampling on
  **every** seed (0.7618/0.7619/0.7622 against 0.7599/0.7616/0.7611), and
  uniform sampling bought STS (+0.023 against proportional) at a clear QQP
  cost (−0.010 against proportional).
- **Discussion.** The expected trade appears exactly as predicted, and the
  square root is the best point on it. The two distributions do not overlap
  across three seeds, which makes this the most defensible improvement in the
  study, even though its size (+0.001) is below the measurement resolution
  discussed under Limitations.

### 3. Do dense example-level experts help? (Ma et al., 2018)

- **Question.** Does adding expert capacity and task-specific gating above the
  pooled vector improve the aggregate?
- **Expectation.** MMoE should beat both a single expert and a
  parameter-matched dense MLP if *task-specific routing*, rather than
  parameters, is what matters.
- **Change.** Four `768 → 192 → 768` experts with one gate per task, against a
  single residual expert, a width-matched dense MLP, and a shared-gate OMoE.
- **Result.** At seed 11711, MMoE reached 0.7634 and looked like the winner.
  Across three seeds it is 0.7617 ± 0.0039 — indistinguishable from the plain
  shared encoder at 0.7620 ± 0.0002, and four times noisier. The dense
  capacity control was the worst adapter (0.7589), so the ranking is not
  explained by parameter count.
- **Discussion.** The expectation was half right. MMoE does beat the two
  controls that hold parameters roughly fixed — it is above the dense capacity
  control by 0.005 and above shared-gate OMoE — so *task-specific* gating is
  worth more than the same parameters spent densely, which is the claim
  Ma et al. make. But it does not beat the plain shared encoder, and its
  single-seed advantage did not survive replication: this is the first of three
  conclusions in this study that a single seed would have gotten wrong.

  **Why it is nonetheless the submitted architecture.** Every multitask
  configuration here is statistically tied on the development mean, so the
  choice cannot be made on score. MMoE is chosen because it is the task's
  architectural contribution, it costs only 1.2M parameters over the shared
  encoder, and its gates are interpretable — the routing diagnostics below show
  the three tasks learning distinguishable expert preferences. The number this
  report quotes for it is its three-seed mean, 0.762, not its best seed.

## Results

Every value is recomputed from the saved checkpoints by
`analysis/7_Bonus_Multitask_Classification/bonus_d2_summary.py` into
`analysis/7_Bonus_Multitask_Classification/diag/architecture_screen.json`, so no number in this report
is scraped from a SLURM log. `±` is the sample standard deviation over seeds
11711, 42 and 1234.

### Replicated configurations (three seeds)

| Run | Architecture / schedule | Parameters | SST | QQP | STS | Mean |
|---|---|---:|---:|---:|---:|---:|
| `st-sst` | single task | 109,486,854 | **0.532** ± 0.005 | — | — | — |
| `st-qqp` | single task, swap | 109,483,009 | — | **0.892** ± 0.001 | — | — |
| `st-sts` | single task | 109,483,778 | — | — | 0.869 ± 0.007 | — |
| — | *mean of the three single-task models* | 3 × 109.5M | 0.532 | 0.892 | 0.869 | **0.764** |
| `mt-prop` | proportional, shared | 109,487,623 | 0.525 ± 0.004 | 0.891 ± 0.000 | 0.867 ± 0.003 | 0.761 ± 0.001 |
| `mt-sqrt` | square root, shared | 109,487,623 | 0.514 ± 0.002 | 0.889 ± 0.001 | **0.883** ± 0.002 | **0.762** ± 0.000 |
| **`mt-mmoe`** | **four experts, task gates (submitted)** | 110,680,340 | 0.520 ± 0.003 | 0.883 ± 0.008¹ | 0.882 ± 0.005 | **0.762** ± 0.004 |

¹ Inflated by seed 42, where early stopping (patience 2, minimum delta 0.0005)
halted training after epoch 3 following a dip at epoch 2, giving QQP 0.874
against 0.887 and 0.889 on the other two seeds. The rule is applied identically
to every run.

### Single-seed controls (seed 11711)

Each isolates one design decision. None was replicated, so none is treated as a
finding on its own; they are reported because the course asks for every
experiment run, including the ones that did not help.

| Run | Change | Parameters | SST | QQP | STS | Mean |
|---|---|---:|---:|---:|---:|---:|
| `mt-unif` | uniform sampling | 109,487,623 | 0.519 | 0.881 | **0.890** | 0.763 |
| `mt-e1` | one residual expert | 109,783,496 | 0.514 | 0.889 | 0.886 | 0.763 |
| `mt-omoe` | four experts, one shared gate | 110,674,188 | 0.517 | 0.887 | 0.882 | 0.762 |
| `mt-dense` | dense capacity control | 110,668,808 | 0.507 | 0.888 | 0.882 | **0.759** |

The dense capacity control is the weakest adapter despite having essentially
the same parameter count as MMoE, so the ordering inside this family is not
explained by parameters alone. Everything else in the table is inside the noise.

### Transfer between tasks

| Task | Single-task | `mt-sqrt` | Δ | Submitted MMoE | Δ |
|---|---:|---:|---:|---:|---:|
| SST accuracy | 0.532 | 0.514 | **−0.018** | 0.520 | **−0.012** |
| QQP accuracy | 0.892 | 0.889 | −0.003 | 0.883 | −0.009 |
| STS Pearson | 0.869 | 0.883 | **+0.014** | 0.882 | **+0.013** |
| Mean | 0.764 | 0.762 | −0.002 | 0.762 | −0.002 |

The QQP row overstates the cost: its single-task control uses swap
augmentation and the multitask runs do not, which accounts for about 0.0013 of
each QQP delta (see the footnote under Experiment 1). The matched figures are
roughly −0.0017 for `mt-sqrt` and −0.0077 for MMoE.

Both multitask models show the same pattern, and MMoE recovers a little of the
SST loss (−0.012 against −0.018) at a slightly larger QQP cost — consistent
with its task-specific gates giving SST somewhere of its own to route to,
though the differences are inside the noise band.

Transfer follows input format, not dataset size. STS and QQP share the
`[CLS] a [SEP] b [SEP]` encoding and a semantic-similarity objective, so the
smallest task absorbs supervision from the largest. SST is single-sentence
sentiment and shares nothing with either, so it is crowded out of a fixed-size
shared encoder. The two effects nearly cancel in the equally weighted mean,
which is the main reason the aggregate is so insensitive to everything else in
this study.


## Routing diagnostics

Measured on the development split by `analysis/7_Bonus_Multitask_Classification/multitask_moe_diagnostics.py`
and stored in `analysis/7_Bonus_Multitask_Classification/diag/routing.json`.

| Task | Mean gate weights, experts 1–4 | Mean entropy | Effective experts |
|---|---|---:|---:|
| SST | 0.18, 0.40, 0.21, 0.21 | 0.94 | 2.56 |
| QQP | 0.33, 0.20, 0.21, 0.26 | 1.17 | 3.23 |
| STS | 0.25, 0.25, 0.26, 0.24 | 1.39 | 4.00 |

SST concentrates on a single expert, QQP has a milder preference for a
different one, and STS is almost perfectly uniform. Jensen-Shannon divergence
between the mean gates is 0.040 for SST vs QQP, 0.020 for SST vs STS, and 0.007
for QQP vs STS — the same ordering that appears in the sparse encoder's routing
later on, and the same explanation: SST is the odd task out because it is the
only single-sentence one.

Expert masking tells the other half of the story. Disabling expert 1 costs
0.0005 of the development mean and the other three cost 0.0002 each — all far
below the noise floor. So the gates *do* learn distinguishable task preferences,
but no single expert is load-bearing, which is consistent with the adapter
being a small residual perturbation (learned scale 0.108) rather than a
structural change.

These gate means are reported to two decimals deliberately. Repeated passes in
one process are bit-identical, but the values shift by up to 0.04 depending on
what ran on the GPU beforehand: cuBLAS selects a different matrix-multiplication
algorithm once the allocator state changes, and enough SST examples sit near a
routing tie that a 1e-4 perturbation flips which expert dominates. Development
accuracy is bit-identical across all such runs, and the ordering above was
stable in every run observed; the third decimal was not.

## Sparse Mixture-of-Experts: a negative result

A sparse, token-routed Mixture-of-Experts encoder in the style of Mixtral 8x7B
was implemented in `moe.py` and studied as an alternative to the dense adapter
above. It did not improve the multitask average. This section records what was
built, what was tested, and what the failure explains — the course description
asks for experiments that did not yield an improvement to be reported and
discussed, and this one is informative about *why* conditional computation does
not transfer to fine-tuning scale.

### How it works

A dense transformer applies the same feed-forward network to every token. A
sparse Mixture-of-Experts layer instead holds `E` independent feed-forward
experts and a router that selects `k` of them per token, so the parameter count
scales with `E` while the cost per token scales only with `k`. For a token
representation `x`:

```text
p     = softmax(W_r x)                      router distribution over E experts
T     = top_k(p)                            selected experts for this token
w_e   = p_e / sum_{e' in T} p_{e'}          renormalised gate weights
y     = sum_{e in T} w_e * Expert_e(x)      sparse mixture
```

The block is placed exactly where Mixtral places it — as the feed-forward
sub-layer, inside the residual stream:

```mermaid
flowchart TB
    IN["Layer input (tokens)"] --> ATT[Multi-head self-attention]
    ATT --> AN1[Add and norm]
    AN1 --> R{"Router<br/>softmax(W_r x)"}
    AN1 --> RES[Residual]
    R -->|top-2 gate weights| MIX
    R --> E1[Expert 1<br/>768-3072-768]
    R --> E2[Expert 2]
    R --> EE[...]
    R --> E8[Expert 8]
    E1 --> MIX[Weighted sum of the<br/>two selected experts]
    E2 --> MIX
    EE --> MIX
    E8 --> MIX
    MIX --> AN2[Add and norm]
    RES --> AN2
    AN2 --> OUT[Layer output]
```

Four implementation decisions matter at fine-tuning scale, and each has a
control below.

**Sparse upcycling.** minBERT starts from pretrained weights, so the experts are
initialised as copies of the pretrained feed-forward network (Komatsuzaki et
al., 2023). Because the gate weights sum to one and all experts are identical
at step zero, the converted model computes *exactly* the same function as dense
minBERT before the first update; the experts only diverge as different tokens
are routed to them. `tests/7_Bonus_Multitask_Classification/test_sparse_moe.py` asserts this function
preservation. The `split` control instead partitions the pretrained
intermediate neurons across the experts (MoEfication, Zhang et al., 2022),
which keeps the dense parameter count and isolates routing from capacity.

**Load balancing.** A softmax router left alone collapses onto a few experts,
because a well-trained expert attracts more tokens and improves further. The
Switch Transformer auxiliary loss counteracts this:

```text
L_balance = E * sum_e f_e * P_e
```

where `f_e` is the fraction of token-expert assignments that went to expert `e`
and `P_e` is its mean router probability. It is minimal, and equal to 1, when
both are uniform. The sparse baseline uses weight 0.01 with the ST-MoE
router z-loss at 0.001; the balancing sweep below varies it.

**Padding.** Roughly half of the positions in a padded batch are `[PAD]`. They
are excluded from routing entirely, so they consume no expert capacity and
cannot distort the load statistics. Padded positions never influence a real
token, because attention already masks them.

**Placement.** Experts are expensive, so only the top four of the twelve
encoder layers are converted. This follows the standard observation that BERT's
lower layers encode largely task-independent syntax while the upper layers are
the most task-specific. The `every3` control spreads the same expert budget
over the whole stack.

### What was tested, and what it showed

Six single-variable controls were run against the sparse baseline (eight
experts, top-2 routing, top four layers, upcycled initialisation, Switch
load-balancing weight 0.01). Three findings came out of them. The remaining two
controls — top-1 routing (0.760) and spreading the same expert budget over
layers 2/5/8/11 instead of the top four (0.764) — both landed inside the noise
and are recorded in `analysis/7_Bonus_Multitask_Classification/diag/architecture_screen.json` without
further discussion.

**Finding 1 — the sparse encoder does not beat the dense one.**
0.761 ± 0.003 over three seeds against 0.762 ± 0.000 for the plain shared
encoder it replaces, at 2.2× the parameters (241.7M against 109.5M) and an
order of magnitude more seed variance.

**Finding 2 — sparse upcycling is doing real work.** Initialising each expert
as a copy of the pretrained feed-forward, rather than randomly, is worth 0.004
at an identical parameter count (0.758 → 0.762 at seed 11711). Because the
gates sum to one and the experts start identical, the converted model computes
*exactly* the same function as dense minBERT at step zero — asserted to 1e-5 in
`tests/7_Bonus_Multitask_Classification/test_sparse_moe.py` — and the experts only diverge as different tokens
reach them.

**Finding 3 — the gain is not free capacity.** The only parameter-matched
variant, which partitions the 3,072 pretrained neurons into eight experts of
384 instead of replicating them (MoEfication, Zhang et al., 2022), scores
0.751 — the worst result in the study, 0.011 below the sparse baseline. With
top-2 of eight such experts the layer computes with 768 of its 3,072 neurons,
and routing does not recover the lost capacity. Any benefit the sparse encoder
shows has to be paid for in parameters.

### Why it does not help: the load-balancing loss

The Switch Transformer auxiliary loss exists so that expert-parallel training
does not overflow a fixed per-expert capacity. This implementation has no
capacity limit and runs every expert on one GPU, so the constraint buys nothing
here — and it costs the router its ability to differentiate.

| Balancing weight | Seed 11711 | Seed 42 | Seed 1234 | Mean ± SD | Load entropy (max 2.079) |
|---|---:|---:|---:|---:|---:|
| 0.01 (Switch default) | 0.7620 | 0.7625 | 0.7578 | 0.7608 ± 0.0026 | 2.077 |
| 0.001 | **0.7648** | 0.7599 | 0.7601 | 0.7616 ± 0.0028 | 2.032 |
| 0 | 0.7636 | 0.7597 | 0.7592 | 0.7608 ± 0.0024 | 1.484 |

Load entropy is the mean over all three tasks and all four MoE layers, taken
from `routing_smoe.json`, `routing_smoe_aux001.json` and `routing_smoe_noaux.json`
under `analysis/7_Bonus_Multitask_Classification/diag/`. The accuracy column spans 0.0008 — well inside
the metric's resolution — while the entropy column moves monotonically across
almost the whole available range, from 1.484 to the uniform ceiling of 2.079.

At the default weight the load is uniform to three decimals in every layer and
masking an expert out *improves* the development mean in five of eight cases:
the experts are interchangeable, so the model is dense BERT with extra
parameters and extra gradient noise. Remove the term and the router genuinely
specialises — entropy 1.484, several experts receiving no tokens at all — and
seven of the eight maskings then cost accuracy (0.0006 to 0.0075), the eighth
being neutral at −0.00002. The intermediate weight behaves intermediately: at
0.001 the entropy is 2.032 and only one masking of eight helps, so the experts
are already load-bearing well before the load becomes uniform.

What the specialised router separates is interpretable. Jensen-Shannon
divergence between task routing distributions in the top two MoE layers:

| Task pair | Layer 10 | Layer 11 |
|---|---:|---:|
| SST vs QQP | 0.042 | 0.038 |
| SST vs STS | 0.035 | 0.027 |
| QQP vs STS | 0.002 | 0.002 |

The router does not separate the three tasks. It separates **single-sentence
input from sentence-pair input**: QQP and STS share the
`[CLS] a [SEP] b [SEP]` encoding and route almost identically, while SST goes
elsewhere. Under the 0.01 balancing loss the same divergences collapse to 0.001
to 0.004, indistinguishable from noise; at 0.001 they sit in between, reaching
0.035 for SST vs QQP in layer 11, so the input-format split survives a light
balancing term and is destroyed only by the full one.

The mechanism therefore responds cleanly and monotonically to the balancing
weight, while the development mean does not respond at all. That contrast is
the useful result: at this scale the standard sparse-MoE recipe changes what
the model *does* without changing what it *scores*, and the middle setting's
apparent 0.003 gain at seed 11711 vanished under two further seeds — the third
time in this study that a single-seed conclusion reversed on replication.

## Reproduction

Run from the repository root:

```bash
# Single-task controls
sbatch scripts/7_Bonus_Multitask_Classification/train.sh st-sst 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh st-qqp 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh st-sts 11711

# Task-schedule controls
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-prop 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-sqrt 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-unif 11711

# Dense example-level adapters (Ma et al., 2018)
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-e1 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-dense 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-omoe 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-mmoe 11711

# Sparse Mixture-of-Experts encoder and its controls
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-top1 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-noaux 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-aux001 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-split 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-rand 11711
sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-every3 11711

# Seed replications of the submitted model and its baselines
for SEED in 42 1234; do
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-prop "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-sqrt "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-mmoe "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-aux001 "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe-noaux "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh st-sst "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh st-qqp "${SEED}"
  sbatch scripts/7_Bonus_Multitask_Classification/train.sh st-sts "${SEED}"
done

# Score every checkpoint on the development split into one report
sbatch scripts/7_Bonus_Multitask_Classification/run_screen_summary.sh

# Gate diagnostics and final predictions for the submitted MMoE model
sbatch scripts/7_Bonus_Multitask_Classification/run_diagnostics.sh
sbatch scripts/7_Bonus_Multitask_Classification/run_final_inference.sh

# Routing diagnostics for all three balancing weights discussed at the end
sbatch scripts/7_Bonus_Multitask_Classification/run_diagnostics.sh \
  models/finetune-4-2e-05-multitask-cross-ri0-bonus2-mt-smoe-s11711.pt \
  analysis/7_Bonus_Multitask_Classification/diag/routing_smoe.json
sbatch scripts/7_Bonus_Multitask_Classification/run_diagnostics.sh \
  models/finetune-4-2e-05-multitask-cross-ri0-bonus2-mt-smoe-aux001-s11711.pt \
  analysis/7_Bonus_Multitask_Classification/diag/routing_smoe_aux001.json
sbatch scripts/7_Bonus_Multitask_Classification/run_diagnostics.sh \
  models/finetune-4-2e-05-multitask-cross-ri0-bonus2-mt-smoe-noaux-s11711.pt \
  analysis/7_Bonus_Multitask_Classification/diag/routing_smoe_noaux.json
```

Every launcher above passes `--engine v2`. The default engine is the original
training loop shared with the SST, STS and ETPC tasks, which has no multitask
objective; running these configurations by hand needs `--engine v2` too.

**Released weights.** The submitted MMoE checkpoint at seed 11711 is published
at [`minbert-multitask-mmoe-sst-qqp-sts`](https://huggingface.co/MahmoudMohamed/minbert-multitask-mmoe-sst-qqp-sts). Its card quotes both the
single-seed scores of that exact file and the three-seed mean this report uses,
so the two cannot be confused.

Tracked evidence:

- `analysis/7_Bonus_Multitask_Classification/diag/architecture_screen.json` — development metrics and
  parameter counts of every run in the tables above
- `analysis/7_Bonus_Multitask_Classification/diag/final_metrics.json` — train/dev metrics of the exact
  checkpoint that produced the submitted predictions (MMoE, seed 11711: dev
  mean 0.7634). This report quotes MMoE's **three-seed mean of 0.762**, not
  this single-seed value
- `analysis/7_Bonus_Multitask_Classification/diag/routing.json` — gate statistics and expert ablations
  of the submitted MMoE model
- `analysis/7_Bonus_Multitask_Classification/diag/routing_smoe.json` — sparse routing statistics at
  balancing weight 0.01
- `analysis/7_Bonus_Multitask_Classification/diag/routing_smoe_aux001.json` — the same at the
  intermediate weight 0.001
- `analysis/7_Bonus_Multitask_Classification/diag/routing_smoe_noaux.json` — the same with the
  balancing loss removed
- `predictions/bert/multitask/` — the submitted MMoE model's test outputs
- `analysis/7_Bonus_Multitask_Classification/predictions/` — the same model's
  final train and development outputs
- `tests/7_Bonus_Multitask_Classification/test_sparse_moe.py`, `tests/7_Bonus_Multitask_Classification/test_bonus_multitask.py` — router, schedule,
  shape, and safety tests
- `tests/7_Bonus_Multitask_Classification/test_reported_numbers.py` — recomputes every
  value in the tables above from the JSON reports and fails if the report and
  its source disagree

## Limitations

- **The selection metric cannot resolve the architectures.** SST development
  accuracy is measured on 1,974 examples, so its standard error near 0.52 is
  `sqrt(0.52 * 0.48 / 1974) = 0.011`. Propagating that together with QQP
  (0.0017 on 33,783 pairs) and STS (about 0.006) through the equally weighted
  mean gives a standard error of roughly **0.004** on the reported multitask
  mean. Every architectural difference measured in this study is smaller than
  that. The controls that fall outside it — split initialisation, random
  experts — are the only architectural claims made here.
- **Seed variance is comparable to every effect of interest.** Three seeds per
  configuration was enough to overturn three single-seed conclusions — the MMoE
  adapter, the no-balancing sparse model, and the 0.001 balancing weight — and
  is still too few for a significance test. No p-value is reported for the
  multitask comparisons for that reason.
- **The submitted model is not the best-scoring one.** MMoE is chosen as the
  task's architectural contribution among configurations that are statistically
  tied; square-root sampling alone has a marginally better and much more stable
  three-seed mean. Both are reported.
- **Best-checkpoint selection uses the same development mean that is reported**,
  so all multitask numbers are mildly optimistic in the same direction.
- **Early stopping interacts with seed noise.** Patience 2 with a minimum delta
  of 0.0005 stopped `mt-mmoe` at seed 42 after three epochs following a dip at
  epoch 2, while most runs used all four. The rule is applied identically to
  every run, but it adds variance rather than removing it.
- **The arithmetic mean treats an accuracy, an accuracy and a correlation as
  equally important** despite different scales and different measurement noise.
  SST, the smallest and noisiest task, dominates the variance of the metric.
- **Positive and negative transfer partly cancel in that mean**, which is why
  the aggregate is insensitive to changes that clearly move individual tasks.
- The routing analysis describes *what* the router learned, not that this
  routing caused the observed scores.

## References

- Fedus, Zoph and Shazeer (2022), [Switch Transformers](https://jmlr.org/papers/v23/21-0998.html).
- Zoph et al. (2022), [ST-MoE](https://arxiv.org/abs/2202.08906).
- Jiang et al. (2024), [Mixtral of Experts](https://arxiv.org/abs/2401.04088).
- Komatsuzaki et al. (2023), [Sparse Upcycling](https://openreview.net/forum?id=T5nUQDrM4u).
- Zhang et al. (2022), [MoEfication](https://aclanthology.org/2022.findings-acl.71/).
- Ma et al. (2018), [Multi-gate Mixture-of-Experts](https://doi.org/10.1145/3219819.3220007).
- Liu et al. (2019), [MT-DNN](https://aclanthology.org/P19-1441/).
