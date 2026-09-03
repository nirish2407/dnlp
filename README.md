# Group Name

**Deep Learning for Natural Language Processing — SS 2026 final project,
University of Göttingen.**

- **Group name:** _to be confirmed by the group_
- **Group code:** _to be confirmed by the group_
- **Group repository:** <https://github.com/nirish2407/dnlp>
- **Tutor responsible:** _to be filled in by the group_
- **Group team leader:** _to be filled in by the group_
- **Group members:** Mahmoud Mohamed, Ajay Singh Dhillon, Nirish Samant
  (GitHub nicknames to be added, as the project description requires)

This repository implements minBERT from scratch, applies it to sentiment
classification, paraphrase detection and semantic textual similarity, applies
BART to paraphrase-type detection and generation, and adds the optional
multitask BONUS task of Appendix D.2.

### Status of the five mandatory tasks

| Task | Implementation | Report |
|---|---|---|
| minBERT core (embeddings, attention, layers, AdamW) | complete | this file |
| Quora Question Pairs (QQP) | complete | [`docs/task-qqp.md`](docs/task-qqp.md) |
| Stanford Sentiment Treebank (SST) | _pending owner merge_ | — |
| Semantic Textual Similarity (STS) | _pending owner merge_ | — |
| Paraphrase-type detection (PTD) | _pending owner merge_ | — |
| Paraphrase-type generation (PTG) | _pending owner merge_ | — |
| **BONUS D.2** — multitask SST + QQP + STS | complete | [`docs/bonus-d2-multitask.md`](docs/bonus-d2-multitask.md) |

The submission ZIP is intentionally blocked until the four outstanding owners
merge their code and predictions: `prepare_submit.py` refuses partial
submissions, and no missing result is inferred from a related experiment. See
[`docs/repository-guide.md`](docs/repository-guide.md) for the merge procedure.

### Repository layout

```text
.
├── analysis/                   evaluation and diagnostic programs
│   └── diag/{qqp,bonus_d2}/    tracked machine-readable metric reports
├── data/                       course datasets (external data is ignored)
├── docs/                       per-task method and result reports
├── predictions/
│   ├── {bert,bart}/            canonical model outputs
│   └── _experiments/           per-experiment grids (ignored by Git)
├── sanity_test/                course-provided minBERT and AdamW checks
├── scripts/{qqp,bonus_d2,shared}/   SLURM launchers
├── tests/                      focused regression tests
├── bert.py                     minBERT encoder
├── moe.py                      sparse Mixture-of-Experts layers
├── multitask_classifier.py     task heads, routing architectures, CLI
├── multitask_training.py       QQP and multitask training engine
└── prepare_submit.py           submission validator and packager
```

# Setup instructions

Everything runs from the repository root. No package outside the course `dnlp`
environment is required; PAWS-Wiki is the only external dataset and is
downloaded by a script.

### Environment

```bash
bash setup_gwdg.sh          # or: bash setup.sh outside the GWDG cluster
module load miniforge3
conda activate dnlp
```

### External data (QQP robustness experiments only)

```bash
bash scripts/qqp/download_paws_wiki.sh
```

The downloader uses a commit-pinned mirror and verifies SHA-256 checksums. Only
PAWS *training* data can enter training: the loader rejects any path whose name
contains `dev`, `validation` or `test`, so a diagnostic split can never leak
into the training distribution.

### Verify the installation

```bash
cd sanity_test
python optimizer_test.py          # AdamW against the reference update
python sanity_check.py            # minBERT forward pass against reference output
cd ..
python -m unittest discover -s tests -t . -v
sbatch scripts/shared/gpu_sanity.sh          # optional cluster GPU check
```

### Train and evaluate

Each launcher takes an experiment name and a seed, prints the exact
hyperparameters it uses, and writes its predictions to an experiment-specific
directory. Full command lists are in the two task reports.

```bash
# QQP: baseline, improvements, diagnostics, final ensemble inference
sbatch scripts/qqp/train_architecture.sh e1b
sbatch scripts/qqp/train_experiments.sh rd05 11711
sbatch scripts/qqp/run_diagnostics.sh rd05 paws10 paws20
sbatch scripts/qqp/run_final_inference.sh plain

# BONUS D.2: multitask baseline, sparse Mixture-of-Experts, controls
sbatch scripts/bonus_d2/train.sh mt-prop 11711    # multitask baseline
sbatch scripts/bonus_d2/train.sh mt-sqrt 11711    # sampling improvement
sbatch scripts/bonus_d2/train.sh mt-mmoe 11711    # submitted architecture
sbatch scripts/bonus_d2/train.sh mt-smoe 11711    # sparse MoE study
sbatch scripts/bonus_d2/run_screen_summary.sh     # score every checkpoint
sbatch scripts/bonus_d2/run_diagnostics.sh        # gate statistics
sbatch scripts/bonus_d2/run_final_inference.sh    # submitted model's predictions
```

### Build the submission

```bash
python prepare_submit.py --check_only
python prepare_submit.py --output GroupID_DNLPSS26_TutorName_Part02.zip
```

`prepare_submit.py` checks exact filenames, headers, row counts, unique IDs and
full ID coverage against the official test files, packages only the five
required test outputs, and refuses to build an incomplete ZIP. The repository
additionally retains the final train, development and test predictions for
every task, as the project description requires.

# Methodology

### minBERT core

`bert.py` implements scaled dot-product multi-head self-attention, the
post-layer-norm transformer block with its two add-and-norm stages, and the
embedding layer that sums word, position and token-type embeddings. `optimizer.py`
implements AdamW with decoupled weight decay and bias correction. Both are
verified against the course reference outputs by `sanity_test/`.

### Quora Question Pairs

The Part 1 baseline encodes the two questions independently and applies one
linear layer to the concatenation of the two pooled vectors, so its logit is
additive in the two questions and cannot represent token-level interaction.
Part 2 replaces it with a **cross-encoder**: one joint sequence
`[CLS] q1 [SEP] q2 [SEP]` with the segment IDs that activate BERT's pretrained
segment-B embedding.

Three improvements are then layered on top, each targeting a specific measured
weakness:

- **Swap augmentation.** QQP labels are symmetric, but a cross-encoder does not
  guarantee order invariance, and the baseline flips 9.2% of its predictions
  when the two questions are exchanged. Adding `(q2, q1, y)` for every training
  pair attacks that directly.
- **R-Drop** (Liang et al., 2021). Each batch is passed twice with independent
  dropout masks and the objective adds the symmetric KL divergence between the
  two Bernoulli predictions, which regularises the model towards a
  dropout-invariant function without adding inference cost.
- **PAWS-Wiki replay** (Zhang et al., 2019). PAWS pairs have high lexical
  overlap and adversarial labels, so a model that relies on word overlap fails
  on them. Replacing 10–20% of QQP updates with PAWS training batches, at a
  fixed total update budget, tests whether the shortcut can be removed.

The final prediction rule is a five-checkpoint equal-weight probability
ensemble with one tuned threshold, selected by five-fold cross-fitting on the
development split so that no example is used to choose the rule that predicts
it.

### BONUS D.2 — one model for SST, QQP and STS

One minBERT encoder feeds three task heads, one loss per batch, with the task
of each batch drawn from a sampling distribution. The multitask baseline uses
proportional sampling; square-root and uniform sampling test how much the
135k-example QQP split should be allowed to dominate the 7.9k SST and 5.7k STS
splits. Every schedule uses the same number of optimizer updates.

The main architectural work is a **Mixtral-style sparse Mixture-of-Experts
encoder** in `moe.py`. In the top four encoder layers the dense feed-forward
network is replaced by eight independent experts and a learned router that
sends each *token* to its top-2 experts, so capacity grows eightfold while the
cost per token only doubles. Three implementation decisions matter at
fine-tuning scale:

- experts are initialised as copies of the pretrained feed-forward network
  (*sparse upcycling*, Komatsuzaki et al., 2023), which makes the converted
  model an exact re-parameterisation of dense minBERT at step zero — asserted
  by the test suite to within 1e-5;
- the Switch Transformer load-balancing loss controls whether the router
  differentiates at all, which turns out to be the decisive hyperparameter;
- padded positions are excluded from routing, so they neither consume expert
  capacity nor distort the load statistics.

This is a genuinely sparse, token-level mixture. It is contrasted against the
dense, example-level Multi-gate Mixture-of-Experts of Ma et al. (2018), which
this repository also implements, and against a parameter-matched control in
which the pretrained feed-forward neurons are *split* across experts instead of
replicated, so that routing can be separated from capacity.

The **submitted architecture** is the dense, example-level Multi-gate
Mixture-of-Experts of Ma et al. (2018): four shared `768 → 192 → 768` experts
above the pooled representation with one gate per task, added at a cost of
1.2M parameters. Alongside it, **square-root task sampling** is the
intervention that improves the average on every seed.

Across three seeds no mixture variant beat the plain shared encoder on the
mean, so the sparse encoder is reported as a controlled negative result: a
study of what does and does not transfer from pretraining-scale MoE to
fine-tuning, with routing diagnostics that explain the failure. The Experiments
section states this in full rather than selecting the seed that would have made
it look otherwise.

# Experiments

Every experiment fixes one recipe and varies one intervention at a time.
Metrics come from the development splits; official test labels are never read
and are only used to write predictions.

## Quora Question Pairs

**What was run and how it is evaluated.** Twelve controlled training runs cover
the pair architecture, relational augmentation of the training graph, and two
regularisers. Beyond development accuracy, every checkpoint is scored on the
lexical-overlap subgroups, on the swap flip rate (the fraction of pairs whose
prediction changes when the two questions are exchanged), and on zero-shot
PAWS-Wiki accuracy.

**Expectations.** Cross-encoding was expected to give the single largest gain,
because the additive baseline structurally cannot model interaction. Swap
augmentation was expected to reduce flips without changing accuracy much.
Transitive-closure augmentation — adding `(a, c)` positives implied by `(a, b)`
and `(b, c)` — was expected to help low-overlap positives, where the graph adds
information that surface similarity does not.

**Results and discussion.**

- Cross-encoding is by far the dominant improvement: **0.779 → 0.890**.
- Swap augmentation cuts the flip rate from 0.046 to 0.026 at unchanged
  accuracy: order invariance is a property the model does not learn by itself.
- R-Drop gives the best individual in-domain accuracy (**0.895**) and the
  lowest flip rate (0.022).
- PAWS replay is the robustness winner by a wide margin — PAWS accuracy 0.472 →
  **0.918** — at essentially unchanged QQP accuracy. In-domain accuracy and
  adversarial robustness are therefore *separate* axes, and neither improvement
  subsumes the other.
- Transitive closure raised low-overlap-positive accuracy monotonically with
  dose (0.842 → 0.861) but did **not** improve aggregate accuracy, and a
  size-matched replacement control was clearly worse (0.880). The closure
  therefore shifts the decision boundary rather than adding information, and it
  is reported as a negative result rather than silently dropped.
- The five-member ensemble adds a further 0.006 over R-Drop, with a paired
  bootstrap 95% interval of `[0.004, 0.008]`.

## BONUS D.2 — multitask learning and sparse Mixture-of-Experts

**What was run.** Three single-task controls establish the comparison the task
asks for. Three sampling schedules test data imbalance at a fixed update
budget. Four dense adapters (one expert, a parameter-matched dense MLP, a
shared-gate OMoE, and a task-gated MMoE) separate capacity from routing above
the pooled vector. Six sparse Mixture-of-Experts runs then test the encoder-level
mixture and its design choices: top-1 versus top-2 routing, with and without the
load-balancing loss, replicated versus split expert initialisation, random
versus pretrained initialisation, and expert placement in the top four layers
versus spread across the stack. The multitask baseline, the two schedules, the
MMoE adapter, three sparse variants and all three single-task controls are each
replicated on seeds 11711, 42 and 1234 — 22 training runs in total.

**Expectations.** Multitask training was expected to help the two small tasks
(SST, STS) and to cost a little QQP accuracy, since QQP alone has more
supervision than the shared encoder can devote to it. Sparse routing was
expected to beat the dense adapters because the mixture sits inside the encoder,
where representations are still task-differentiated, rather than on top of a
single pooled vector.

**Results and discussion.** Both expectations were wrong, and finding that out
required replication rather than a better model.

- **Multitask training does not beat three separate models on the average**
  (0.762 against 0.764), but it does not lose either. What it does is
  *redistribute*: STS gains **+0.014** Pearson, SST loses **−0.018** accuracy,
  QQP loses 0.003. The pattern follows input format rather than dataset size —
  STS is a sentence-pair task encoded exactly like QQP and absorbs its 135k
  pairs of supervision, while single-sentence SST shares nothing with the other
  two and is crowded out. The argument for the multitask model is therefore not
  accuracy, it is that it reaches the same mean with **one 109.5M encoder
  instead of three**.
- **The sampling schedule is the one intervention that survives replication.**
  Square-root sampling beat proportional sampling on every seed
  (0.7620 ± 0.0002 against 0.7609 ± 0.0009), with non-overlapping distributions.
- **No mixture architecture improved the mean.** The dense MMoE
  (0.7617 ± 0.0039) and the sparse encoder (0.7608 ± 0.0026) are both
  indistinguishable from the plain shared encoder at 0.7620 ± 0.0002, and both
  are far noisier. At seed 11711 alone, MMoE, the no-balancing sparse model and
  the 0.001 balancing weight each looked like clear winners; none survived two
  more seeds. Three single-seed conclusions in this study were wrong. MMoE is
  still the submitted architecture — everything is tied, and it does beat the
  parameter-matched dense control by 0.005, which is the claim Ma et al. make —
  but its three-seed mean is what this report quotes.
- **The sparse controls that *did* move the number are the ones that broke it,**
  and both are larger than the measurement resolution: initialising experts
  randomly instead of upcycling them from the pretrained feed-forward costs
  0.004 at an identical parameter count, and splitting the pretrained neurons
  across experts instead of replicating them — the only parameter-matched
  variant — costs 0.011. Sparse routing is not free capacity.
- **The load-balancing loss decides whether experts specialise at all.** At the
  Switch Transformer default of 0.01 the router converges to a perfectly
  uniform load (entropy 2.079 of a maximum 2.079) and masking an expert out
  *improves* the score in five of eight cases — the experts are
  interchangeable. Removing it produces genuine specialisation (entropy 1.49,
  several dead experts) and makes every expert load-bearing. That loss exists
  for systems reasons, to keep expert-parallel training inside a fixed
  per-expert capacity; with no capacity limit and every expert on one GPU it
  buys nothing here and costs differentiation.
- **What the router learns is interpretable.** Without the balancing loss, the
  Jensen-Shannon divergence between task routing distributions in the top two
  layers is 0.042 for SST vs QQP and 0.035 for SST vs STS, but only 0.002 for
  QQP vs STS. The router separates single-sentence from sentence-pair input,
  not the three tasks.

**Why the aggregate is so insensitive.** SST development accuracy is measured
on 1,974 examples, giving a standard error near 0.011; propagated through the
equally weighted three-task mean alongside QQP (0.0017) and STS (about 0.006),
the reported multitask mean carries a standard error of roughly **0.004**.
Every architectural difference in this study is smaller than that, and the
positive and negative transfer described above partly cancel inside the same
number. The metric cannot resolve these architectures, which is why the
conclusions above rest on the controls that fall outside it.


## Teammate experiment slots

The SST, STS, PTD and PTG owners add their experiment questions, controlled
changes, metrics and failure analysis here, and their extended material as
`docs/task-<name>.md` following
[`docs/task-report-template.md`](docs/task-report-template.md).

## Results

All values are development-split scores at three-digit precision. Higher-precision
values and machine-readable reports are kept under `analysis/diag/`.

| **Stanford Sentiment Treebank (SST)** | **Accuracy** |
|---|---:|
| Baseline | _pending owner merge_ |
| Improvement 1 | _pending owner merge_ |

| **Quora Question Pairs (QQP)** | **Accuracy** | **PAWS accuracy** | **Swap flip rate** |
|---|---:|---:|---:|
| Baseline (Part 1 additive bi-encoder) | 0.779 | 0.555 | 0.092 |
| Improvement 1 — cross-encoder | 0.890 | 0.472 | 0.046 |
| Improvement 2 — cross-encoder + swap augmentation | 0.892 | 0.479 | 0.026 |
| Improvement 3 — swap + R-Drop (`α=0.5`) | 0.895 | 0.477 | **0.022** |
| Improvement 4 — swap + 10% PAWS replay | 0.892 | 0.902 | 0.026 |
| Improvement 5 — swap + 20% PAWS replay | 0.893 | **0.918** | 0.028 |
| Improvement 6 — five-model ensemble, cross-fitted estimate | 0.898 | — | — |
| Improvement 6 — five-model ensemble, development refit¹ | **0.901** | — | — |

¹ Selection and threshold refit on all development examples: a descriptive
score, not an unbiased estimate. The unbiased estimate of the same procedure is
0.898. The gain over R-Drop is 0.006 (bootstrap 95% CI `[0.004, 0.008]`,
corrected Monte-Carlo `p < 0.001`).

| **Semantic Textual Similarity (STS)** | **Pearson correlation** |
|---|---:|
| Baseline | _pending owner merge_ |
| Improvement 1 | _pending owner merge_ |

| **Paraphrase Type Detection (PTD)** | **Label accuracy** | **Mean MCC** |
|---|---:|---:|
| Baseline | _pending owner merge_ | _pending owner merge_ |
| Improvement 1 | _pending owner merge_ | _pending owner merge_ |

| **Paraphrase Type Generation (PTG)** | **Penalized BLEU** |
|---|---:|
| Baseline | _pending owner merge_ |
| Improvement 1 | _pending owner merge_ |

| **BONUS D.2 — multitask SST + QQP + STS** | **SST acc.** | **QQP acc.** | **STS Pearson** | **Mean** |
|---|---:|---:|---:|---:|
| Three single-task models (mean of three) | **0.532** | **0.892** | 0.869 | **0.764** |
| Baseline — shared encoder, proportional sampling | 0.525 | 0.891 | 0.867 | 0.761 |
| Improvement 1 — square-root task sampling | 0.514 | 0.889 | **0.883** | **0.762** |
| Improvement 2 — task-gated MMoE (submitted) | 0.520 | 0.883 | 0.882 | **0.762** |
| Sparse Mixtral-style MoE encoder (negative result) | 0.513 | 0.887 | 0.883 | 0.761 |

All BONUS rows are means over seeds 11711, 42 and 1234. Standard deviations are
0.0002 for square-root sampling, 0.0009 for the baseline, 0.0039 for MMoE and
0.0026 for the sparse encoder. Per-seed values, the four single-seed controls
and the full sparse study are in the
[BONUS D.2 report](docs/bonus-d2-multitask.md#results).

The submitted multitask model is the task-gated MMoE, and
`predictions/bert/multitask/` holds its train, development and test outputs.
Every multitask configuration is statistically tied on this metric, so the
choice rests on MMoE being the architectural contribution of the task rather
than on a score difference the metric cannot resolve.


### Hyperparameter Optimization

No unstructured search was run. The recipe was fixed once from published
fine-tuning practice — learning rate `2e-5`, batch size 32, dropout 0.1, weight
decay 0.01, warmup ratio 0.06, gradient clipping 1.0, four epochs with early
stopping patience 2 — and every subsequent experiment changes exactly one thing
against a seed-matched control, so that each number in the tables above answers
a specific question.

The parameters that *were* tuned, and the reason each candidate set was chosen:

| Parameter | Candidates | Choice | Why these candidates |
|---|---|---|---|
| Pair encoding | bi-encoder, cross-encoder | cross | tests whether token-level interaction is needed at all |
| Re-initialised top layers | 0, 2 | 0 | Zhang et al. (2021) report gains for small data; QQP is large, and 2 was worse |
| R-Drop `α` | 0, 0.5 | 0.5 | the value reported for GLUE-scale classification |
| PAWS replay rate | 0, 10%, 20% | 20% for robustness | a dose–response pair, not a grid |
| Closure dose / weight | 25%, 50%, 100%, weight 0.5 | rejected | a dose–response check of a negative result |
| Task sampling exponent | 1.0, 0.5, 0.0 | 0.5 | the three canonical multitask samplers |
| Experts × top-k | 8 × 2, 8 × 1 | 8 × 2 | Mixtral's configuration and its Switch Transformer ablation |
| Expert placement | top 4 layers, every 3rd layer | top 4 | equal expert budget, different depth profile |
| Expert initialisation | upcycle, split, random | upcycle | replicate vs partition vs from scratch, the capacity-versus-routing question |
| Load-balancing weight | 0.01, 0.001, 0 | 0.001 | the Switch Transformer default, a light setting, and its removal |

The last four rows describe the sparse encoder, which is not part of the
selected multitask model; the "choice" recorded there is the best of the sparse
variants, not a setting that entered the submitted system. Two of them changed
the model measurably — expert initialisation (upcycle beats random by 0.004 and
the parameter-matched split by 0.011) and the load-balancing weight, which
moves router load entropy from 1.49 to the uniform ceiling of 2.079. Neither
changed the development mean by more than the metric can resolve, which is the
point of reporting them here rather than as improvements.

## Visualizations

QQP development accuracy per epoch, for the three matched improvement runs:

```mermaid
xychart-beta
    title "QQP development accuracy by epoch"
    x-axis [1, 2, 3, 4]
    y-axis "Accuracy" 0.880 --> 0.897
    line "R-Drop 0.5" [0.8907, 0.8943, 0.8948, 0.8951]
    line "PAWS 10%" [0.8858, 0.8903, 0.8893, 0.8921]
    line "PAWS 20%" [0.8811, 0.8904, 0.8888, 0.8925]
```

R-Drop is ahead from the first epoch and keeps a small, stable margin: it
regularises rather than changing what the model can represent. Both PAWS runs
start clearly lower — a fifth or a fifth of their updates come from a different
distribution — and only catch up by the fourth epoch, which is the in-domain
price paid for the large robustness gain.

BONUS D.2, the same three configurations plotted per seed rather than
averaged. Each line is one seed across six configurations:

```mermaid
xychart-beta
    title "Bonus D.2 development mean, one line per seed"
    x-axis [PROP, SQRT, MMoE, SMoE, "SMoE aux .001", "SMoE aux 0"]
    y-axis "Mean of SST, QQP, STS" 0.755 --> 0.767
    line "seed 11711" [0.7599, 0.7618, 0.7634, 0.7620, 0.7648, 0.7636]
    line "seed 42" [0.7616, 0.7619, 0.7572, 0.7625, 0.7599, 0.7597]
    line "seed 1234" [0.7611, 0.7623, 0.7645, 0.7583, 0.7601, 0.7592]
```

The lines cross repeatedly: seed 11711 ranks MMoE, `SMoE aux .001` and
`SMoE aux 0` at the top, seed 42 ranks all three at the bottom, and seed 1234
disagrees with both. Only `SQRT` is stable, which is why it is the one
improvement this project claims. This plot is the argument for the
three-seed protocol, and the reason two earlier single-seed conclusions in this
repository were withdrawn.

Router load entropy against the load-balancing weight, where the mechanism
*is* monotone and reproducible:

```mermaid
xychart-beta
    title "Router load entropy by balancing weight (uniform ceiling 2.079)"
    x-axis ["weight 0", "weight 0.001", "weight 0.01"]
    y-axis "Mean load entropy" 1.4 --> 2.1
    bar [1.494, 2.066, 2.079]
```

The balancing loss cleanly controls how much the router differentiates, from
strong specialisation with dead experts at 0, through mild differentiation at
0.001, to a perfectly uniform load at the Switch Transformer default. The
contrast between this plot and the one above is the summary of the bonus task:
the intervention has a large, reproducible effect on the *mechanism* and no
resolvable effect on the *metric*.


Architecture diagrams live with their experiments, in the
[QQP report](docs/task-qqp.md#architecture) and the
[BONUS D.2 report](docs/bonus-d2-multitask.md#architecture).

## Members Contribution

The project description requires each member to be listed as
`Full Name (github-nickname)`; the group must fill in the nicknames before
submission.

**Mahmoud Mohamed (_github nickname_):** minBERT Part 1 implementation (embeddings, multi-head
attention, transformer layer, AdamW). Complete QQP Part 2 contribution:
cross-encoder, relational augmentation of the training graph, swap
augmentation, R-Drop, PAWS-Wiki replay, the diagnostic suite, and the
cross-fitted ensemble. Complete BONUS D.2 contribution: the corrected
multitask training engine, the task-sampling study, the dense MMoE family, the
sparse Mixtral-style Mixture-of-Experts encoder in `moe.py` with its upcycling,
load balancing and routing diagnostics, and all controls and seed replications.
Repository structure, test suite, and submission validator.

**Ajay Singh Dhillon (_github nickname_):** STS work recorded in the repository history;
_final Part 2 contribution to be added on merge._

**Nirish Samant (_github nickname_):** Part 1 attention, embedding, transformer-layer and optimizer
work recorded in the repository history;
_final Part 2 contribution to be added on merge._

The group must verify this section against its final allocation before
submission.

# AI-Usage Card

Artificial intelligence assisted the development of this project. The
disclosure framework is [AI Usage Cards](https://ai-cards.org/); the
project-specific card must be published by the group and linked here before
submission.

**What AI was used for:** literature discovery, experiment planning,
implementation review, test design, debugging, organising results, and writing
documentation.

**What AI was not used for:** AI did not produce labels, did not inspect
official test labels, did not select any model using the official test split,
and did not edit prediction values by hand.

**Verification:** every reported value was checked against development
predictions, the tracked diagnostic JSON files, or SLURM logs. The known
failure modes — implementation defects, incorrect literature summaries and
overconfident interpretation — were mitigated by primary-source review,
controlled ablations, cross-fitting, automated tests, and explicit single-seed
qualifications. The group remains responsible for all submitted code and claims.

# References

**Methods**

- Devlin et al. (2019), [BERT](https://aclanthology.org/N19-1423/).
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Loshchilov and Hutter (2019), [Decoupled Weight Decay Regularization](https://openreview.net/forum?id=Bkg6RiCqY7).
- Liang et al. (2021), [R-Drop](https://proceedings.neurips.cc/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html).
- Zhang et al. (2019), [PAWS](https://aclanthology.org/N19-1131/).
- Zhang et al. (2021), [Revisiting Few-sample BERT Fine-tuning](https://openreview.net/forum?id=cO1IH43yUF).
- Xu et al. (2020), [Improving BERT fine-tuning via self-ensemble and self-distillation](https://aclanthology.org/2020.acl-main.489/).
- Dror et al. (2018), [The Hitchhiker's Guide to Testing Statistical Significance in NLP](https://aclanthology.org/P18-1128/).

**Multitask learning and Mixture-of-Experts**

- Liu et al. (2019), [MT-DNN](https://aclanthology.org/P19-1441/).
- Ma et al. (2018), [Modeling Task Relationships with Multi-gate Mixture-of-Experts](https://doi.org/10.1145/3219819.3220007).
- Shazeer et al. (2017), [Outrageously Large Neural Networks](https://openreview.net/forum?id=B1ckMDqlg).
- Fedus, Zoph and Shazeer (2022), [Switch Transformers](https://jmlr.org/papers/v23/21-0998.html).
- Zoph et al. (2022), [ST-MoE](https://arxiv.org/abs/2202.08906).
- Jiang et al. (2024), [Mixtral of Experts](https://arxiv.org/abs/2401.04088).
- Komatsuzaki et al. (2023), [Sparse Upcycling](https://openreview.net/forum?id=T5nUQDrM4u).
- Zhang et al. (2022), [MoEfication](https://aclanthology.org/2022.findings-acl.71/).

**Course material and scaffold**

- University of Göttingen DNLP, [mandatory README template](https://github.com/gipplab/dnlp_readme_template).
- Stanford [CS224N](https://web.stanford.edu/class/cs224n/) and Carnegie Mellon
  [11-711 Advanced NLP](http://phontron.com/class/anlp2021/index.html), the
  origin of the minBERT scaffold.
- Scaffold code derived from
  [Hugging Face Transformers](https://github.com/huggingface/transformers),
  covered by the included [`LICENSE`](LICENSE).
