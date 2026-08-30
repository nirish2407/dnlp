# QQP Part 2 — Architecture & Phases

Companion to [`QQP_PART2_PLAN.md`](./QQP_PART2_PLAN.md) (the delivery plan and experiment list).
This document covers **what the model looks like now, what it becomes, and what each phase actually changes.**

---

## The organizing idea

The three phases change three different things. Keeping them separate is what makes the ablation table clean — and mixing them is exactly what cost the best prior repo in this course its ablation section.

| Phase | What changes | Architecture touched? |
| --- | --- | --- |
| **0** | The model | ✅ yes — the only phase that does |
| **1** | The data fed to it | ❌ no |
| **2** | Training / inference procedure | ❌ no (E9 changes the inference *graph*, not the model) |

---

# 1. Current architecture (Part 1)

## 1.1 Data path

`datasets.py:129-130` tokenizes the two questions **separately**:

```python
encoding1 = self.tokenizer(sent1, return_tensors="pt", padding=True, truncation=True)
encoding2 = self.tokenizer(sent2, return_tensors="pt", padding=True, truncation=True)
```

producing two independent tensors:

```
token_ids_1      [B, L₁]   [CLS] what is the step-by-step guide … [SEP] [PAD]…
attention_mask_1 [B, L₁]
token_ids_2      [B, L₂]   [CLS] what is the step-by-step guide … [SEP] [PAD]…
attention_mask_2 [B, L₂]
```

Note there is no `max_length`, so truncation happens at BERT's 512 limit — while p99 of your pairs is **56 words**.

## 1.2 Model path

```
token_ids_1 [B,L₁] ──► BertModel ──► pooler_output  u [B,768] ──► dropout ─┐
                       (110M params)                                        │
                                                                    cat ──► [B,1536]
                                                                            │
token_ids_2 [B,L₂] ──► BertModel ──► pooler_output  v [B,768] ──► dropout ─┘
                       (same weights — Siamese)                             │
                                                                            ▼
                                                            Linear(1536, 1) ──► logit [B,1]
```

Inside each `BertModel` pass (`bert.py`):

```
embed()                    word_emb + pos_emb + segment_emb   [B, L, 768]
   │                       ⚠️ segment_emb is ALWAYS index 0
   ▼
encode()  BertLayer ×12    self-attention, O(L²) per layer    [B, L, 768]
   │
   ▼
sequence_output[:, 0]      the [CLS] vector                   [B, 768]
   │
   ▼
pooler_dense + tanh                                           [B, 768]
```

## 1.3 Defect 1 — the head cannot compare

`multitask_classifier.py:70` defines `nn.Linear(BERT_HIDDEN_SIZE * 2, 1)` = `Linear(1536, 1)`, applied to `cat([u, v])`. Split the weight matrix in half:

```
W·[u; v] + b  =  W_a·u  +  W_b·v  +  b
```

**Purely additive.** No term contains both `u` and `v`. The model cannot express "u is similar to v" for *any* weight values — only "questions like u tend to be duplicates" plus "questions like v tend to be duplicates."

Reaching 0.779 out of that means BERT's embeddings leak a usable per-question prior. For reference, a single Jaccard word-overlap threshold — no network at all — scores **0.686** on the same dev set (majority class = 0.630).

## 1.4 Defect 2 — segment embeddings are dead

`bert.py:203`:

```python
tk_type_ids = torch.zeros(input_shape, dtype=torch.long, device=input_ids.device)
```

`self.tk_type_embedding` is `nn.Embedding(2, 768)` — **two** learned 768-d vectors from pretraining, one per segment, added to every token. **Index 1 is never used.**

Harmless today (one sentence per pass). Fatal the moment you concatenate two questions: BERT would see a flat sequence with no marker of where q1 ends and q2 begins, with only the `[SEP]` token as a hint — while its pretrained weights expect the segment signal to be there.

---

# 2. New architecture (Part 2)

## 2.1 Data path

One joint encoding — the bundled tokenizer already supports it (`tokenizer.py:1183`):

```python
enc = self.tokenizer(sent1, sent2, return_tensors="pt",
                     padding=True, truncation=True, max_length=128)
```

```
input_ids      [B,L]  [CLS] what is the guide to investing [SEP] what is the guide [SEP]
token_type_ids [B,L]    0     0   0   0    0   0     0       0     1    1   1   1     1
attention_mask [B,L]    1     1   1   1    1   1     1       1     1    1   1   1     1
```

`max_length=128` is set from the measured p99 of 56 words. Let the tokenizer build the pair — it handles `[SEP]` placement and longest-first truncation correctly.

## 2.2 Model path

```
input_ids [B,L] ─┐
token_type [B,L] ─┼──► BertModel ──► [CLS] ──► pooler ──► dropout ──► Linear(768,1) ──► logit [B,1]
attn_mask [B,L] ─┘    (one pass)      [B,768]
```

Inside:

```
embed(input_ids, token_type_ids)
   │   word_emb + pos_emb + segment_emb[token_type_ids]   ← index 1 now live
   ▼
BertLayer ×12
   │   ┌───────────────────────────────────────────┐
   │   │  every q1 token attends to every q2 token │  ← the actual change
   │   │  12 times, before any compression          │
   │   └───────────────────────────────────────────┘
   ▼
sequence_output[:, 0] → pooler_dense + tanh → [B, 768]
```

## 2.3 Where the interaction moved

| | Interaction happens | Dimensionality of the meeting point |
| --- | --- | --- |
| **Old** | after both are compressed | two 768-d vectors, combined additively |
| **New** | inside every attention layer | L₁ × L₂ token pairs × 12 layers × 12 heads |

## 2.4 Cost

Attention is O(L²). Two passes of length L cost `2L²`; one pass of length `2L` costs `4L²` — so roughly **2× the attention compute**.

Irrelevant when scoring 33 783 fixed pairs. It matters enormously for Quora's actual problem — searching millions of questions — where embeddings must be precomputed and reused. That is why bi-encoders exist ([Sentence-BERT](https://arxiv.org/abs/1908.10084)), and why keeping yours as a reported ablation with an inference-cost column is worth doing rather than deleting it.

## 2.5 The edits

| File | Line | Change |
| --- | --- | --- |
| `bert.py` | 185 | `def embed(self, input_ids, token_type_ids=None)` |
| | 203 | `if token_type_ids is None: token_type_ids = torch.zeros(...)` |
| | 234 | `def forward(self, input_ids, attention_mask, token_type_ids=None)` → pass through to `embed` |
| `datasets.py` | 129 | joint `tokenizer(sent1, sent2, ..., max_length=128)` |
| `multitask_classifier.py` | 70 | head → `nn.Linear(768, 1)` |
| | 96 | `predict_paraphrase(..., token_type_ids_1=None)` |
| `evaluation.py` | 62, 230 | pass `batch["token_type_ids_1"]` |

**The `None` defaults matter:** SST and STS behave byte-identically for your teammates. Announce the commit anyway, since `bert.py` and `evaluation.py` are shared files.

---

# 3. Phase 0 — Change the model

The only phase that touches the network.

### E1a — cross-encoder, old hyperparameters
Architecture change in isolation, so the gain is attributable to the architecture alone.

### E1b — add the training recipe
No architecture change. `lr=2e-5`, `batch=32`, 3 epochs, 6 % warmup + linear decay, weight decay 0.01 excluding bias/LayerNorm, `clip_grad_norm_(1.0)`, bf16 autocast.

> Running E1a and E1b separately costs one extra 40-minute run and removes a confound. The prior repo's ablation section was criticised for exactly this kind of bundling.

### E2 — re-initialize the top 2 layers
Not an architecture change either — a **weight initialization** change. Before training:

```
bert_layers[0..9]   ← keep pretrained weights
bert_layers[10,11]  ← reset to N(0, 0.02²)   the most MLM/NSP-specialized layers
pooler_dense        ← reset
```

Per [Zhang et al., ICLR 2021](https://arxiv.org/abs/2006.05987), BERT's top layers are the least transferable and re-initializing them "consistently improves mean performance and usually also decreases variance."

The variance reduction is the real reason this goes early: **if seed noise is ±0.005 and your effects are +0.01, nothing downstream is readable.**

Also fix while you are here: `multitask_classifier.py:296` evaluates the full 135k train set every epoch; and `run_train.sh` caps at `#SBATCH -t 00:20:00`.

**After Phase 0 the architecture is frozen.** Everything below leaves the network untouched.

---

# 4. Phase 1 — Change the data

Same model, same parameter shapes, same forward pass. Only the training set contents change.

```
                    ┌── labeled positives      49 796  (Jaccard 0.431)
train set  ─────────┼── labeled negatives      85 338  (Jaccard 0.265)
                    ├── E3: swapped copies    +135 134
                    ├── E4: derived positives  +60 096  (Jaccard 0.284) ⭐
                    └── E7: derived negatives  +12 280  (⚠️ 77.4 % precise)
```

### E3 — swap augmentation
For each `(a, b, y)` also add `(b, a, y)`.

This is only *meaningful* because the new architecture is order-sensitive. Under the old bi-encoder, swapping merely permutes `u` and `v` into different halves of the concatenation — nearly a no-op. The cross-encoder genuinely computes a different function for `f(a,b)` and `f(b,a)`, and the relation being modelled is symmetric.

### E4 — transitive closure ⭐
Union-find over positive edges → connected components → every within-component pair not already labeled. **Cap components at 60 questions** (largest is 96; giant components are where topic drift lives).

Measured at **99.86 % precision** against held-out dev (n = 4 394), and the derived pairs carry the Jaccard profile of *negatives* rather than labeled positives — duplicates that look like non-duplicates to a bag-of-words model.

⚠️ Label balance moves **37 % → 56 % positive** while dev/test stay at 37 %. E5–E7 are the controlled response.

### E5 — balance-corrected subsample
Subsample derived positives to hold 37 %. **The control for E4** — separates "the new pairs carry information" from "the class prior shifted the decision boundary." If E4's gain vanishes here, it was the prior.

### E6 — loss-weight the derived pairs
Per-example weight `w ∈ {0.3, 0.5, 1.0}` in the BCE. A softer knob than hard subsampling. Given 99.86 % precision, `w = 1.0` should be fine; if a lower `w` wins, the *shift* rather than the *noise* was doing the damage.

### E7 — add derived negatives
The rule `a ≡ b ∧ b ≢ c ⟹ a ≢ c` yields 12 280 pairs and would fix the balance shift. But it measured only **77.4 % precision** (n = 31). Included deliberately as a likely negative result — the contrast between 99.86 % and 77.4 % says which direction of the relational algebra survives QQP's annotation noise.

---

# 5. Phase 2 — Change the procedure

### E8 — hyperparameter optimization
TPE search with ASHA early stopping. Model unchanged; only training hyperparameters move.

### E9 — the inference graph changes
The one structural change outside Phase 0:

```
                     ┌──► (q1, q2) ──► model ──► logit_a ──┐
input pair ──────────┤                                      ├──► mean ──► sigmoid ──► ≥ τ
                     └──► (q2, q1) ──► model ──► logit_b ──┘                          ↑
                                                                        tuned on dev, not 0.5
```

Two forward passes at test time, **one** model. A free 2-member ensemble — and swapping is a genuinely label-preserving transform, which is rare enough in NLP that test-time augmentation usually struggles there.

The threshold matters because `evaluation.py:63` hardcodes `logits.sigmoid().round()` — i.e. 0.5 — on a 63/37 class split, where the accuracy-optimal threshold rarely is 0.5.

### E10 — weight space, not architecture

```
soup:      θ₁, θ₂, θ₃  ──► elementwise average ──► θ_soup   → ONE model, 1× inference cost
ensemble:  θ₁, θ₂, θ₃  ──► average logits                   → 3× inference cost
```

Report both — the [greedy soup](https://arxiv.org/abs/2203.05482) usually wins on cost-adjusted terms, and you need the 3 seeds for the ± std column anyway.

---

# 6. Summary

Exactly one phase touches the network. **Phase 0 fixes a model that mathematically cannot do the task**; Phases 1 and 2 then exploit that fixed model by feeding it better data and spending more compute at inference.

```
Phase 0   architecture      0.779 → ~0.87    fixes an additive head that cannot compare
Phase 1   data              ~0.87 → ~0.88    60k anti-shortcut positives, for free
Phase 2   procedure         ~0.88 → ~0.89    HPO, symmetry TTA, threshold, soup
```

Keeping the three axes separate is not just tidiness — it is what lets the README attribute each gain to a cause, which is the ablation discipline §6 rewards and the gap in every prior repo from this course.
