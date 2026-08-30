# QQP Part 2 — Additional Datasets

Companion to [`QQP_PART2_PLAN.md`](./QQP_PART2_PLAN.md) and [`QQP_ARCHITECTURE.md`](./QQP_ARCHITECTURE.md).
§4.1.10 of the handout explicitly permits extra datasets. This document catalogues what is available, what is safe, and what is actually worth using.

---

## 0. ⚠️ Two landmines — read before downloading anything

The handout links to dataset collections that **contain your own test set**. Both traps are easy to walk into.

### Trap 1 — `quora_duplicates` inside the sbert paraphrase collection

The handout links to [sbert.net/datasets/paraphrases](https://sbert.net/datasets/paraphrases). That directory contains:

```
quora_duplicates.jsonl.gz            3.4 MB    ← THIS IS QQP
quora_duplicates_triplets.jsonl.gz   5.3 MB    ← ALSO QQP
```

Your train/dev/test are splits of that same corpus. Downloading it hands you **your own test pairs with labels** — an honor-code violation under §4 even if you never read them. **Take other files from that directory; never these two.**

### Trap 2 — PAWS-QQP cannot be obtained without downloading QQP

PAWS ships two flavours. PAWS-QQP is distributed only as an **index file**: you must reconstruct the text "using the original Quora dataset plus the index file with provided Python scripts." That means downloading the full 404k QQP release. Doubly forbidden.

> **Use PAWS-Wiki. Never PAWS-QQP.**

---

## 1. The handout's four links, decoded

| Link | What it is | Verdict |
| --- | --- | --- |
| [arxiv.org/abs/1508.05326](https://arxiv.org/abs/1508.05326) | **SNLI** — 570k NLI pairs | ⚠️ different task, weak transfer |
| [arxiv.org/abs/1704.05426](https://arxiv.org/abs/1704.05426) | **MultiNLI** — 433k NLI pairs | ⚠️ same |
| [sbert.net/datasets/paraphrases](https://sbert.net/datasets/paraphrases) | 36-file paraphrase collection | ✅ **but see Trap 1** |
| [aclanthology.org/2022.emnlp-main.631](https://aclanthology.org/2022.emnlp-main.631/) | **MultiPIT** — 130k Twitter pairs (Dou, Jiang & Xu 2022) | ✅ labeled, safe |

**On the NLI pair:** intermediate training on MNLI is the obvious idea and it is a verified dead end for QQP. [Phang et al. (STILTs)](https://arxiv.org/abs/1811.01088) report BERT→MNLI→QQP at **91.4/88.4** versus a **91.5/88.5** baseline — slightly *worse*. STILTs helps tasks with little data (RTE, MRPC sometimes +10 points); at 135k pairs you are in the diminishing-returns regime.

---

## 2. Catalogue

### 2a. Ready-to-use, binary-labeled (drop straight into the cross-encoder)

| Dataset | Size | Domain | % positive | Notes |
| --- | --- | --- | --- | --- |
| **PAWS-Wiki Labeled (Final)** | 49 401 / 8 000 / 8 000 | Wikipedia | 44.2 % | Adversarial: high overlap, opposite labels |
| **PAWS-Wiki Labeled (Swap-only)** | 30 397 | Wikipedia | **9.6 %** | ⭐ effectively a pure hard-negative set |
| PAWS-Wiki Unlabeled (noisy) | 645 652 | Wikipedia | 50 % | Noisy labels; large |
| **MRPC** | 4 076 / 1 725 | News | ~67 % | Small, clean, classic |
| **MultiPIT** | 130 000 | Twitter | — | Crowdsourced + expert; SOTA 84.2 F1 |
| **CQADupStack** | 12 subforums | StackExchange | — | Ships train/dev/test splits for classification |

Download PAWS from [google-research-datasets/paws](https://github.com/google-research-datasets/paws) or [HuggingFace](https://huggingface.co/datasets/google-research-datasets/paws).

### 2b. Positives-only (need negative mining)

These are built for contrastive bi-encoder training (MNRL), **not** for supervised binary classification. A cross-encoder needs negatives, so you must mine them — usually random in-batch pairs plus hard negatives from near-miss clusters.

| Dataset | Size | Domain | Notes |
| --- | --- | --- | --- |
| **StackExchange duplicates** (title-title) | 100k–1M pairs | Technical Q&A | [HF](https://huggingface.co/datasets/sentence-transformers/stackexchange-duplicates) · closest domain match to QQP |
| **WikiAnswers duplicates** | 761M pairs (33.9 GB) | Open-domain questions | [HF](https://huggingface.co/datasets/sentence-transformers/wikianswers-duplicates) — must subsample |

**WikiAnswers is worth a closer look.** The [original corpus](http://knowitall.cs.washington.edu/oqa/data/wikianswers/) is **30 370 994 clusters** of user-tagged paraphrase questions, ~25 questions per cluster. That is the *same equivalence-class structure* you found inside QQP — which means the transitivity machinery from `analysis/qqp_graph_stats.py` applies directly: within-cluster pairs are positives, cross-cluster pairs from topically-near clusters are hard negatives.

### 2c. Different task

| Dataset | Size | Verdict |
| --- | --- | --- |
| SNLI | 570k | Verified weak transfer (§1) |
| MultiNLI | 433k | Same |

*One idea worth a footnote rather than a run: mutual entailment approximates paraphrase, but NLI annotates only one direction, so you cannot cleanly derive symmetric labels. Not worth the complexity here.*

---

## 3. The design that makes this interesting

Most extra-data plans are "add more pairs and hope." There is a better one available, and it falls out of what you already measured.

Your transitive-closure work produces **60 096 low-overlap positives** (mean Jaccard 0.284, against 0.431 for labeled positives). PAWS-Wiki Swap-only supplies **30 397 high-overlap negatives** (9.6 % positive by construction).

Those are the two cells that the lexical-overlap shortcut gets wrong — and they attack it from opposite directions:

```
                    LOW overlap              HIGH overlap
              ┌─────────────────────┬─────────────────────┐
   POSITIVE   │  transitive closure │  labeled positives  │
              │  +60 096  (free)    │  (already have)     │
              ├─────────────────────┼─────────────────────┤
   NEGATIVE   │ labeled negatives   │  PAWS-Wiki swap     │
              │ (already have)      │  +30 397  (external)│
              └─────────────────────┴─────────────────────┘
                        ↑                      ↑
                 shortcut says NEG       shortcut says POS
                 truth says POS          truth says NEG
```

That is a clean 2×2: closure alone, PAWS alone, both, neither. Four runs, one hypothesis, and each cell has a mechanistic prediction rather than "more data is better."

### The comparison worth making

There is a real trade-off between the two sources, and nobody has published it for QQP:

| | Right *property* | Right *domain* |
| --- | --- | --- |
| **PAWS-Wiki** | ✅ adversarial hard negatives | ❌ Wikipedia declaratives, not questions |
| **StackExchange / WikiAnswers** | ❌ positives only, negatives must be mined | ✅ genuine questions |
| **Transitive closure** | ✅ anti-shortcut positives | ✅ QQP itself |

So: **does adversarial structure matter more than domain match?** That is a well-posed question with a cheap experiment behind it, and it is exactly the kind of "well-reasoned research question" §6 asks for.

⚠️ Expect a cost from PAWS: Wikipedia declarative sentences are a real domain shift from Quora questions, and the PAWS paper's "performance maintained" claim was measured with PAWS-**QQP**, which is off-limits to you. If in-domain accuracy drops, **report it** — a robustness/accuracy trade-off is a legitimate finding, not a failure.

---

## 4. Recommended additions, in priority order

| Priority | Dataset | Why | Cost |
| --- | --- | --- | --- |
| **1** | *(none — transitive closure)* | 60 096 pairs from your own train set, 99.86 % precise, zero download, zero honor-code risk | free |
| **2** | **PAWS-Wiki Labeled (Final)** | Evaluation first: measure the shortcut before fixing it | eval only |
| **3** | **PAWS-Wiki Swap-only** | The high-overlap-negative cell of the 2×2 | 1 run |
| 4 | **StackExchange duplicates** (title-title) | Best domain match; tests "domain vs. adversarial" | 1 run + negative mining |
| 5 | MRPC | Tiny, clean, free extra ablation row | 1 run |
| 6 | MultiPIT | Labeled, 130k, different domain again | 1 run |
| ✗ | SNLI / MNLI | Verified 91.5 → 91.4 | skip |
| 🚫 | sbert `quora_duplicates` | **Is QQP** | forbidden |
| 🚫 | PAWS-QQP | **Requires downloading QQP** | forbidden |

**Use PAWS-Wiki as an evaluation set before using it as a training set.** Zero-shot PAWS accuracy on your Phase-0 model is a free diagnostic (D3 in the plan) and it establishes the problem before you spend a run fixing it.

---

## 5. Integration into the experiment plan

These slot in after E7 in [`QQP_PART2_PLAN.md`](./QQP_PART2_PLAN.md):

| ID | Run | Pre-registered expectation |
| --- | --- | --- |
| E11 | + PAWS-Wiki Swap-only (30 397) | PAWS ↑↑, QQP dev flat or −0.005 |
| E12 | + StackExchange title-title, mined negatives | QQP dev +0.005; PAWS unchanged |
| E13 | closure + PAWS together (the 2×2 full cell) | best overlap-curve flattening |
| E14 | + MRPC / MultiPIT | probably neutral — report honestly |

Every one of these is a **data** change only. The architecture stays frozen after Phase 0, so they belong to Phase 1 and stay attributable.

---

## 6. Honor-code summary for the README

State this explicitly — volunteering it reads far better than being asked:

- Extra data used: **PAWS-Wiki** (Wikipedia-sourced), **StackExchange duplicates**, and pairs derived by transitive closure over the **provided QQP train split only**.
- **No** file from any public QQP release was downloaded. The sbert collection's `quora_duplicates*.jsonl.gz` were deliberately excluded.
- **PAWS-QQP was deliberately not used**, because obtaining it requires reconstructing text from the original Quora corpus.
- The duplicate graph is built from `quora-paraphrase-train.csv` only. Dev was used to *validate* closure precision (allowed) and never to generate training pairs.
- Test inputs were never used for feature engineering, graph construction, or any statistic — this is what separates the approach from the Kaggle "magic features," which compute corpus-wide counts including test.

---

## References

- Bowman et al. (2015). *SNLI.* [arxiv.org/abs/1508.05326](https://arxiv.org/abs/1508.05326)
- Williams et al. (2018). *MultiNLI.* [arxiv.org/abs/1704.05426](https://arxiv.org/abs/1704.05426)
- Dou, Jiang & Xu (2022). *Improving Large-scale Paraphrase Acquisition and Generation (MultiPIT).* EMNLP. [aclanthology.org/2022.emnlp-main.631](https://aclanthology.org/2022.emnlp-main.631/)
- Zhang, Baldridge & He (2019). *PAWS.* NAACL. [aclanthology.org/N19-1131](https://aclanthology.org/N19-1131/) · [data](https://github.com/google-research-datasets/paws)
- Hoogeveen, Verspoor & Baldwin (2015). *CQADupStack.* ADCS. [nlp.cis.unimelb.edu.au/resources/cqadupstack](http://nlp.cis.unimelb.edu.au/resources/cqadupstack/)
- Fader, Zettlemoyer & Etzioni (2014). *WikiAnswers / Paraphrase-Driven Learning for Open QA.* [corpus](http://knowitall.cs.washington.edu/oqa/data/wikianswers/)
- Dolan & Brockett (2005). *MRPC.*
- Phang, Févry & Bowman (2018). *Sentence Encoders on STILTs.* [arxiv.org/abs/1811.01088](https://arxiv.org/abs/1811.01088)
- Reimers & Gurevych (2019). *Sentence-BERT.* EMNLP. [arxiv.org/abs/1908.10084](https://arxiv.org/abs/1908.10084) · [dataset overview](https://sbert.net/docs/sentence_transformer/dataset_overview.html)
