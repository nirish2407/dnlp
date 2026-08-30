# QQP Part 2 — Delivery Plan

Owner: Mahmoud · Task: Quora Question Pairs · Metric: accuracy
Reproduce the data analysis with `python analysis/qqp_*.py`

---

## 0. Read this first: what Part 2 actually grades

I had been planning this as "pick the best technique." That is wrong. Re-reading §4.3–4.5 and §6, **Part 2 is graded on a document**, and the model is one input to it.

### Hard fail conditions (§6.1 + §4.4)

| Condition | Source |
| --- | --- |
| No meaningful improvement for a task | §6.1 |
| Repository incomplete or missing key sections | §6.1 |
| **"If one section is missing, the group will receive a FAIL score."** | §4.4 |

That last line is about the [mandatory README template](https://github.com/gipplab/dnlp_readme_template). It is not a suggestion.

### The mandatory README sections

Every one must be filled:

1. **Group Name** — members, tutor, repo URL, GitHub nicknames
2. **Setup Instructions** — must let a stranger reproduce your results
3. **Methodology** — *"clarification of existing vs. novel contributions"*
4. **Experiments** — per experiment: how it was run and evaluated, **expected outcome**, what changed from the base model, results, metrics/plots, discussion
5. **Results** — per-task tables, **three-digit precision**
6. **Hyperparameter Optimization** — *"motivated approach (not random parameter searches)"*
7. **Visualizations** — accuracy/validation-loss graphs, convergence comparisons
8. **Members Contribution** — understandable in 5 minutes
9. **AI-Usage Card** — [ai-cards.org](https://ai-cards.org/)
10. **References**

Two of these — **Hyperparameter Optimization** and **Visualizations** — are things I had not planned for at all, and they are mandatory. They now drive the run plan (§4, §5).

Note also §4.3: predictions for **train, dev, and test** go in `predictions/`, and you may **submit only once** on StudIP.

### Where the best prior repo lost points

[token-tricksters](https://github.com/token-tricksters/deep-learning-nlp) is the strongest public example from this course (QQP 87.0 %). Its documented weaknesses are your opening:

| Their weakness | Your counter |
| --- | --- |
| Sparse visualizations — screenshots, no real plots | Ship actual matplotlib figures (§5) |
| **No systematic ablation** — modifications mixed together | One-factor-at-a-time table (§4) |
| Inconsistent metric reporting | Fixed schema, 3 decimals, ± std over seeds |
| HPO described but not analysed | Parameter-importance + parallel-coordinate plots (§4.4) |

They did do one thing very well — **honest reporting of failures** (Sophia didn't converge faster; they said so and cited why). Copy that instinct.

---

## 1. The technical bet

One idea, chosen because it is specific to QQP, is not in the handout (§6 credits "unusual" approaches), and — unusually — **its core evidence is already measured, before any GPU time.**

> **QQP's `is_duplicate` is not a binary attribute of a pair. It is an equivalence relation over questions. Standard training discards that structure. Recovering it yields 60 096 new positives that are lexically indistinguishable from negatives — free training data that attacks the shortcut BERT is known to learn.**

### Evidence already in hand (`analysis/`)

**(a) The shortcut is most of your current model.** A single Jaccard word-overlap threshold — no network:

| Model | Dev accuracy |
| --- | --- |
| Majority class | 0.630 |
| **One Jaccard threshold (t = 0.3)** | **0.686** |
| Your Part 1 bi-encoder | 0.779 |

**(b) The relation is transitive — measured against held-out dev labels.** Graph built from **train pairs only**; connected components treated as equivalence classes:

```
closure says DUPLICATE → dev agrees 4388 / disagrees 6
PRECISION = 0.9986   (n = 4394)
```

Stable across component sizes (>20 questions: 0.9985). The reverse rule (a≡b ∧ b≢c ⟹ a≢c) is far weaker — 0.774 on n=31 — so use closure for positives and treat derived negatives with suspicion. That asymmetry is a reportable finding.

**(c) The payoff.** Closure yields **60 096** new positives against 49 796 labeled ones — 2.2×. What matters is *what kind*:

| Pair type | n | mean Jaccard | % below 0.4 |
| --- | --- | --- | --- |
| Labeled positives | 49 796 | 0.431 | 49.4 % |
| **Derived positives** | **60 096** | **0.284** | **76.8 %** |
| Labeled negatives | 85 338 | 0.265 | 76.2 % |

The derived positives have almost exactly the overlap profile of negatives. They are duplicates that *look like* non-duplicates to a bag-of-words model — precisely what punishes the shortcut, at 99.86 % label precision, from your own training set.

Note the symmetry with [PAWS](https://aclanthology.org/N19-1131/) (BERT: ~91 % on QQP, **32.2 %** on PAWS): PAWS supplies high-overlap *negatives*; closure supplies low-overlap *positives*. Same shortcut, opposite directions — and one is free and carries no honor-code risk.

**The falsifiable claim:** adding these pairs should (i) raise accuracy, (ii) *flatten* the overlap-stratified accuracy curve, and (iii) lift PAWS zero-shot. Three predictions, one mechanism.

---

## 2. Phase 0 — Fix the architecture (1–2 days)

Not the contribution. Your `predict_paraphrase` computes `W_a·u + W_b·v + b` — purely additive, no term where the questions meet. It cannot express "u is similar to v" for any weights.

| File | Line | Change |
| --- | --- | --- |
| `bert.py` | 185, 203, 234 | `embed(input_ids, token_type_ids=None)`; line 203 hardcodes zeros, so BERT's pretrained **segment-B embedding is dead**. Thread through `forward`. Keep `None` default — teammates' SST/STS runs stay identical. |
| `datasets.py` | 129 | `tokenizer(sent1, sent2, ..., max_length=128)` (`text_pair` supported at line 1183). p99 of your pairs is 56 words; you truncate at 512 today. |
| `multitask_classifier.py` | 70, 96 | Head → `Linear(768, 1)`; optional `token_type_ids_1=None` |
| `evaluation.py` | 62, 230 | Pass `batch["token_type_ids_1"]` |

Also: `multitask_classifier.py:296` evaluates the full 135k train set every epoch — subsample it. Raise `#SBATCH -t` from 20 min. Recipe: `lr=2e-5`, `batch=32`, 3 epochs, 6 % warmup + linear decay, wd 0.01 excluding bias/LayerNorm, clip 1.0, bf16.

Target **~0.87**. This alone satisfies the mandatory "one improvement."

---

## 3. Experiment program

Designed so that every run feeds a required README section. **One factor changes per row** — that is the ablation discipline the prior repo lacked.

| ID | Experiment | Pre-registered expectation | Feeds |
| --- | --- | --- | --- |
| E0 | Part 1 baseline (measured 0.779) | — | Results |
| E1 | Cross-encoder + recipe | 0.86–0.87 | Methodology, Results |
| E2 | + re-init top 2 layers | +0.00–0.01, **lower seed variance** | Experiments |
| E3 | + swap augmentation (symmetry) | +0.005 | Experiments |
| **E4** | **+ transitive closure, all 60 096** | **+0.01, PAWS up, overlap curve flattens** | **Methodology (novel)** |
| E5 | E4 but balance-corrected subsample | isolates distribution shift | Experiments |
| E6 | E4 with derived pairs loss-weighted (0.3/0.5/1.0) | tests noise tolerance | Experiments |
| E7 | E4 + 12 280 derived negatives | may *hurt* (rule is 0.774 precise) | Experiments |
| E8 | HPO study over best config | +0.005 | **Hyperparameter Optimization** |
| E9 | Threshold calibration + symmetry TTA | +0.005, free | Experiments |
| E10 | 3 seeds of best + greedy [model soup](https://arxiv.org/abs/2203.05482) | +0.005–0.01 | Results |

**Pre-register E4–E7 expectations in writing before running them.** The template literally asks for "expected outcomes"; most students write those post-hoc. Doing it honestly — and reporting where you were wrong — is cheap and distinctive.

E4 introduces a real methodological problem: label balance moves **37 % → 56 %** while dev/test stay at 37 %. E5–E7 are the controlled response. Cap component size at 60 (largest is 96; giant components are where topic drift lives).

### Diagnostics — run on *every* checkpoint

| ID | Diagnostic | Why |
| --- | --- | --- |
| D1 | Dev accuracy ± std over 3 seeds | Results table |
| D2 | Accuracy stratified by Jaccard bucket | Tests prediction (ii) |
| D3 | PAWS-Wiki zero-shot | Tests prediction (iii) |
| D4 | Flip rate under pair swap | [Xu et al.](https://arxiv.org/abs/1909.03405) measured ≈4.7 % for BERT |

---

## 4. Hyperparameter Optimization (mandatory section)

The template demands a *motivated* method, "not random parameter searches." So motivate it:

**Method: TPE + ASHA** (both in [Optuna](https://huggingface.co/learn/cookbook/en/optuna_hpo_with_transformers)).

- **Why not grid search:** a 5-dimensional grid at 3 values each is 243 runs × 40 min. Infeasible, and grid spends equal budget on obviously-bad configs.
- **Why ASHA:** [Asynchronous Successive Halving](https://arxiv.org/pdf/2003.05689) allocates a small budget to all configs, promotes the top 1/η, and repeats. Bad trials die after one epoch instead of three. Benchmarks show SHA/Hyperband "outperform random search and state-of-the-art model-based search methods on many hyperparameter optimization benchmarks."
- **Why TPE:** Tree-structured Parzen Estimator models the distribution of good configs vs. all configs and samples where improvement is likely — cheap per trial, unlike GP-based Bayesian optimization. Current practice is TPE **with** ASHA pruning.

**Search space:** `lr` log-uniform [1e-5, 5e-5]; `batch` {16, 32, 64}; `warmup_ratio` [0, 0.1]; `weight_decay` [0, 0.1]; `hidden_dropout` [0.1, 0.3]; `epochs` {2, 3, 4}; `reinit_layers` {0, 2, 4}.

**Report:** best config, **parameter-importance plot**, **parallel-coordinate plot**, and total GPU-hours saved vs. the equivalent grid. That last number is a nice concrete honesty signal.

*If installing Optuna is inconvenient, implement ASHA by hand (~60 lines). More effort credit, and it fits a course where you already wrote your own optimizer.*

---

## 5. Visualizations (mandatory section)

The prior repo's biggest gap. Ship real figures, saved to `analysis/figures/`:

| Figure | Content | Why it matters |
| --- | --- | --- |
| **F1** | Overlap histograms: labeled-pos vs derived-pos vs neg | **This single figure is the thesis** |
| F2 | Training/validation loss curves, all variants overlaid | Template asks for convergence comparison |
| F3 | Accuracy vs. Jaccard bucket, before vs. after E4 | The flattening curve |
| F4 | Closure precision vs. component size (error bars) | Honest about the method's limits |
| F5 | HPO parameter importance + parallel coordinates | Fills §4 |
| F6 | Cost/accuracy Pareto: GPU-minutes vs dev accuracy | Communicates the whole program at a glance |
| F7 | Dev accuracy per experiment with seed error bars | The ablation the prior repo lacked |

Log everything to [W&B](https://wandb.ai/site/experiment-tracking/) or a CSV — it saves git commit, hyperparameters, and metrics together, which is exactly what "reproduce your results" means.

---

## 6. Honor code

**This design is clean and the cleanliness is a selling point — say so explicitly.**

- Graph built from `quora-paraphrase-train.csv` **only**. Dev is used to *validate* closure precision (allowed — dev is for tuning/evaluation) and never to generate training pairs.
- ⚠️ **Never download public QQP.** The 404k Kaggle/GLUE/HuggingFace release contains your test pairs **with labels**. Same for **PAWS-QQP** (derived from QQP sources). Use **PAWS-Wiki** only.
- ⚠️ This is **not** the Kaggle "magic features," which compute question frequency and common-neighbour counts over the whole corpus **including test** — a §4 violation. Yours is train-only augmentation.
- ⚠️ **Do not use the graph as a test-time lookup.** ~13 % of dev pairs are already determined by train closure, so it is tempting. Don't — it is memorization, not modelling, and training on the augmented data captures most of the value anyway. Saying you considered and rejected it demonstrates judgment.

---

## 7. Rejected, with reasons

§6 rewards "thoroughness in exploring and comparing" — that includes what you ruled out.

| Rejected | Reason |
| --- | --- |
| MNLI/SNLI intermediate training | Verified dead: [STILTs](https://arxiv.org/abs/1811.01088) reports QQP **91.5 → 91.4**. Helps small tasks; 135k isn't small. |
| SMART | +0.6 on QQP, and a prior group in this course already did it |
| SimCSE | Its numbers are STS embedding quality, not supervised pair classification |
| Dataset cartography | In-distribution accuracy flat (WinoGrande 79.7 → 78.7); efficiency play |
| POS/NER features, synthetic data, Sophia optimizer | All three measurably *hurt* for prior groups in this course |
| EDA / back-translation | Perturbs exactly the words carrying the paraphrase label |

**The pattern to name in your README:** SMART reports +7.7 on RTE but +0.6 on QQP; R-Drop +2.9 on RTE but +0.4 on QQP. The whole regularization family shines on *small* datasets — QQP at 135k is the least favourable GLUE task for it. That reasoning is why a **data-structure** approach is the right bet, and stating it is the judgment §6 rewards.

---

## 8. Timeline

| Week | Work | Output |
| --- | --- | --- |
| 1 | Phase 0 architecture fix; E1–E2; W&B logging | ~0.87 baseline, F2 |
| 2 | E3–E7 (symmetry + transitivity + ablations); D1–D4 | The contribution, F1/F3/F4/F7 |
| 3 | E8 HPO; E9–E10; regenerate all predictions | F5/F6, final model |
| 4 | README, figures, AI-Usage Card, zip, submit | Submission |

**Do not leave week 4 short.** An incomplete README is a FAIL regardless of accuracy.

Realistic outcome **0.88–0.89**. Prior groups reached [87.0 %](https://github.com/token-tricksters/deep-learning-nlp) and [86.4 %](https://github.com/FrederikHennecke/DeepLearning4NLP); the widely-quoted 91 % figures use GLUE's 364k split, 2.7× ours.

---

## 9. Submission checklist (§4.5)

- [ ] QQP baseline improvement implemented, evaluated, documented
- [ ] Predictions for **train, dev, and test** in `predictions/`
- [ ] `predictions/bert/quora-paraphrase-test-output.csv` exists at the exact path
- [ ] README: all 10 template sections filled (missing one = FAIL)
- [ ] Results tables at three-digit precision
- [ ] HPO section with a *motivated* method
- [ ] Visualizations section with real figures
- [ ] Members Contribution — with GitHub nicknames
- [ ] AI-Usage Card from [ai-cards.org](https://ai-cards.org/)
- [ ] References complete
- [ ] `python prepare_submit.py` → rename to `GroupID_DNLPSS26_TutorName_Part02.zip`
- [ ] Submit on StudIP — **one attempt only**

---

## 10. Coordination

- The `bert.py` `token_type_ids` fix is shared infrastructure — it also unblocks a cross-encoder for STS and the ETPC/minBERT bonus. Announce the commit; the `None` default keeps others' runs identical.
- Sections 1, 8, 9 of the README are **group-level**, not yours alone. Someone must own them; if nobody does, everyone fails. Raise this early.
- The symmetry argument (§3, E3) transfers to STS and ETPC even though they have no graph structure. Ten minutes with those teammates.
- For the bonus multitask model, [PCGrad](https://arxiv.org/abs/2001.06782) produced this course's best QQP number (86.4 %).

---

## References

- Zhang, Baldridge & He (2019). *PAWS.* NAACL. [aclanthology.org/N19-1131](https://aclanthology.org/N19-1131/) · [data](https://github.com/google-research-datasets/paws)
- Xu et al. (2019). *Symmetric Regularization based BERT.* [arxiv.org/abs/1909.03405](https://arxiv.org/abs/1909.03405)
- Kumar et al. (2022). *Striking a Balance.* ACL Findings. [arxiv.org/abs/2203.13491](https://arxiv.org/abs/2203.13491)
- Devlin et al. (2019). *BERT.* NAACL. [aclanthology.org/N19-1423](https://aclanthology.org/N19-1423/)
- Reimers & Gurevych (2019). *Sentence-BERT.* EMNLP. [arxiv.org/abs/1908.10084](https://arxiv.org/abs/1908.10084)
- Zhang et al. (2021). *Revisiting Few-sample BERT Fine-tuning.* ICLR. [arxiv.org/abs/2006.05987](https://arxiv.org/abs/2006.05987)
- Wortsman et al. (2022). *Model Soups.* ICML. [arxiv.org/abs/2203.05482](https://arxiv.org/abs/2203.05482)
- Phang, Févry & Bowman (2018). *Sentence Encoders on STILTs.* [arxiv.org/abs/1811.01088](https://arxiv.org/abs/1811.01088)
- Akiba et al. (2019). *Optuna.* KDD. [optuna.org](https://optuna.org/)
- Li et al. (2020). *A System for Massively Parallel Hyperparameter Tuning (ASHA).* MLSys. [arxiv.org/abs/1810.05934](https://arxiv.org/abs/1810.05934)
- Yu et al. (2020). *Gradient Surgery (PCGrad).* NeurIPS. [arxiv.org/abs/2001.06782](https://arxiv.org/abs/2001.06782)
- Wahle, Ruas & Gipp (2023). *Paraphrase Types for Generation and Detection.* EMNLP. [aclanthology.org/2023.emnlp-main.746](https://aclanthology.org/2023.emnlp-main.746/) — this course's own lab
- Course README template: [github.com/gipplab/dnlp_readme_template](https://github.com/gipplab/dnlp_readme_template)
- Prior course repos: [token-tricksters](https://github.com/token-tricksters/deep-learning-nlp) (87.0 %) · [FrederikHennecke](https://github.com/FrederikHennecke/DeepLearning4NLP) (86.4 %)
