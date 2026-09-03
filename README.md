# DNLP SS26 Final Project

This repository contains our project for the **Deep Learning for Natural Language Processing (DNLP)** course at the University of Göttingen. The project is based on the official course handout, which can be found [here](https://docs.google.com/document/d/1pZiPDbcUVhU9ODeMUI_lXZKQWSsxr7GO/edit).

The project focuses on implementing and improving Transformer-based models for several Natural Language Processing tasks. We work with both **BERT** and **BART** and evaluate them on multiple downstream tasks.

For the **BERT**-based tasks, we address:
- Sentiment classification (SST)
- Paraphrase detection (QQP)
- Semantic textual similarity (STS)

For the **BART**-based tasks, we address:
- ETPC paraphrase-type detection
- ETPC paraphrase generation

In addition to the required tasks, we have also implemented and evaluated the two optional BONUS tasks specified in the project:
- minBERT Paraphrase-Type Detection
- Multitask Classification (Single model jointly on QQP, SST, and STS)

The repository contains our implementations, training and evaluation procedures, experiments, results, and analysis. We compare baseline approaches with our proposed improvements and investigate their effectiveness across the different tasks.

# Group Name: Attention Is All You Need

-   **Group name:** Attention Is All You Need
    
-   **Group code:** G05

-   **Group repository:** https://github.com/nirish2407/dnlp
    
-   **Tutor responsible:** 	Tolga Ermis
    
-   **Group team leader:** Nirish Samant
    
-   **Group members:**
    - Ajay Singh Dhillon
    - Mahmoud Abdellahi
    - Mohammad Hasnain Imtiyazali Sayyed
    - Nirish Samant
    - Praveen Babu Geddada

# Group Member Contributions

| **Group Member Name**                          |  **Contribution**                                                                   |
|:-----------------------------------------------|:------------------------------------------------------------------------------------|
| **Mohammad Hasnain Imtiyazali Sayyed**         | 1) Sentiment Analysis (SST)                                                         |
| **Ajay Singh Dhillon**                         | 2) Semantic Textual Similarity (STS)                                                |
| **Mahmoud Abdellahi**                          | 3) Quora Paraphrase Detection (QQP), Multitask Classification                       |
| **Nirish Samant**                              | 4) ETPC BART Paraphrase Type Detection, minBERT Paraphrase Type Detection           |
| **Praveen Babu Geddada**                       | 5) ETPC BART Paraphrase Type Generation                                             |

<br>

# 1) SST Sentiment Classification

## 1.1) Task Description

Sentiment Analysis is the task of identifying the sentiment expressed in a piece of text. In this project, we use the Stanford Sentiment Treebank dataset. Each movie review sentence is labelled with one of five sentiment classes: negative (0), somewhat negative (1), neutral (2), somewhat positive (3), and positive (4).

The project data contains 7,898 training examples, 1,974 development examples, and 1,975 test examples. The model receives one sentence and predicts its sentiment class. Performance is evaluated using classification accuracy on the development set.

## 1.2) Training and Execution

The Part 1 SST baseline can be executed with:

```bash
python multitask_classifier.py \
  --option finetune \
  --task sst \
  --epochs 8 \
  --use_gpu \
  --local_files_only
```

The final Part 2 configuration can be executed with:

```bash
python multitask_classifier.py \
  --option finetune \
  --task sst \
  --epochs 5 \
  --lr 2e-5 \
  --batch_size 64 \
  --use_gpu \
  --local_files_only
```

The default random seed is 11711.

## 1.3) Baseline Implementation Part 01

The baseline uses a pretrained BERT model for five class sentiment classification. Each sentence is passed through BERT and the `pooler_output` representation is used as the sentence representation.

Dropout is applied before a linear classification layer maps the 768 dimensional BERT representation to the five sentiment classes.

During fine tuning, all BERT parameters are updated together with the sentiment classifier. Cross Entropy is used as the training loss.

### 1.3.1) Model Configuration

| Parameter | Configuration |
|---|---|
| Pretrained model | bert base uncased |
| Sentence representation | `pooler_output` using CLS |
| Classification layer | Linear 768 → 5 |
| Dropout probability | 0.3 |
| Optimizer | AdamW |
| Learning rate | 1e-5 |
| Batch size | 64 |
| Number of epochs | 8 |
| Loss function | Cross Entropy |
| Random seed | 11711 |

### 1.3.2) Training Procedure

The baseline model is trained for 8 epochs. For each batch, the sentence is first passed through BERT to obtain the pooled CLS representation. Dropout is then applied before the representation is passed to the linear classifier. The classifier produces one score for each of the five sentiment classes.

Cross Entropy loss is calculated using the correct sentiment label. Backpropagation is then used to calculate the gradients and AdamW updates the model parameters.

After every epoch, training accuracy and development accuracy are calculated. A new checkpoint is saved only when development accuracy improves. Training still continues for all requested epochs, but the checkpoint with the best development result is kept for the final evaluation.

### 1.3.3) Baseline Results

| Epoch | Training Loss | Training Accuracy | Development Accuracy |
|------:|-------------:|------------------:|--------------------:|
| 1 | 1.413 | 0.505 | 0.477 |
| 2 | 1.120 | 0.602 | 0.507 |
| 3 | 0.980 | 0.666 | **0.530** |
| 4 | 0.874 | 0.722 | 0.528 |
| 5 | 0.754 | 0.796 | 0.527 |
| 6 | 0.658 | 0.835 | 0.520 |
| 7 | 0.555 | 0.855 | 0.511 |
| 8 | 0.460 | 0.903 | 0.503 |

The best development accuracy was **0.530** at epoch 3. The checkpoint from this epoch was saved and later used for evaluation.

After epoch 3, training accuracy continued to increase from 0.666 to 0.903. At the same time, development accuracy decreased from 0.530 to 0.503. This shows that the model was learning the training examples more closely without improving on unseen development examples. This behaviour indicates overfitting.


## 1.4) Experiments Part 02

The main issue observed in the baseline was overfitting. Development accuracy reached its highest value at epoch 3 while training accuracy continued to increase during the remaining epochs.

The Part 2 experiments therefore explored different ways to improve generalization and development accuracy. We tested regularization, learning rate scheduling, layer specific optimization, a larger classification head, alternative sentence representations, and hyperparameter tuning.

### 1.4.1) Regularization and Learning Rate Scheduling

The first experiments focused on reducing overfitting.

Label smoothing was tested because standard Cross Entropy encourages the model to place most of its probability on one class. A softer target can reduce overconfidence.

Gradient clipping was also tested to limit very large updates during fine tuning.

A warmup and linear decay schedule was tested to change the learning rate during training instead of keeping it constant.

Stronger dropout was tested because the baseline already showed a growing gap between training and development accuracy.

| Configuration | Best Development Accuracy |
|---|---:|
| Label smoothing 0.1 configuration | 0.528 |
| Warmup 10 percent followed by linear decay | 0.525 |
| Label smoothing 0.05 with gradient clipping | 0.527 |
| Dropout 0.5 with 5 epochs | 0.521 |

None of these configurations improved over the baseline result of 0.530.

The experiments showed that stronger regularization did not automatically solve the overfitting problem. In particular, increasing dropout to 0.5 reduced development accuracy to 0.521. This suggested that too much regularization could also remove useful information from the model.

### 1.4.2) Layer Wise Learning Rate Decay

Lower BERT layers generally capture more general language information while upper layers are closer to the final prediction task.

We therefore tested smaller learning rates for the lower layers and larger learning rates for the upper layers. The goal was to preserve useful pretrained representations while allowing the upper part of BERT to adapt more strongly to sentiment classification.

This experiment was tested together with label smoothing 0.05.

| Layer Group | Learning Rate |
|---|---:|
| Layers 0 to 5 | 1e-6 |
| Layers 6 to 11 | 5e-6 |
| Classifier and embeddings | 1e-5 |

| Configuration | Best Development Accuracy |
|---|---:|
| Layer wise learning rate decay with label smoothing 0.05 | 0.527 |

The development accuracy reached 0.527 and therefore remained below the baseline.

The experiment reduced how aggressively the whole BERT model was updated, but this did not lead to better generalization on the SST development set.

### 1.4.3) MLP Classification Head

The baseline uses only one linear classification layer. We tested whether adding an additional hidden layer could learn more complex relationships between the five sentiment classes.

The classification head was changed from:

```text
768 → 5
```

to:

```text
768 → 256 → ReLU → 5
```

This experiment was tested together with layer wise learning rates.

| Configuration | Best Development Accuracy |
|---|---:|
| MLP head with layer wise learning rates | 0.522 |

The larger classification head did not improve the result. Development accuracy decreased to 0.522.

This experiment showed that adding more model capacity did not help this task. The simple linear classifier was already sufficient for the BERT representation and the additional parameters did not improve generalization.

### 1.4.4) Mean Pooling over Token Representations

The baseline uses `pooler_output`, which is based on the CLS representation. We wanted to test whether information from all tokens in the sentence could provide a stronger sentiment representation.

Mean pooling averages the final BERT representations of all valid tokens while ignoring padding tokens.

Two versions were tested.

The first version changed the shared `forward()` function. The second version applied mean pooling only inside `predict_sentiment()` so that the representation change was limited to SST.

| Configuration | Best Development Accuracy |
|---|---:|
| Mean pooling in `forward()` | 0.527 |
| Mean pooling only in `predict_sentiment()` | 0.525 |

Neither version improved over the baseline.

This suggests that averaging all token representations did not provide a stronger sentiment signal than the original pooled representation in this setup.

### 1.4.5) Raw Final Layer CLS Representation

The baseline uses `pooler_output`, which applies an additional transformation to the CLS representation.

We tested the raw CLS representation directly from the final BERT hidden state. The goal was to check whether removing the additional pooling transformation would provide a better representation for sentiment classification.

The representation was taken from:

```python
outputs["last_hidden_state"][:, 0, :]
```

| Configuration | Best Development Accuracy |
|---|---:|
| Raw CLS from `last_hidden_state` | 0.528 |

The raw CLS representation reached a development accuracy of 0.528. This remained slightly below the baseline result of 0.530.

The experiment suggests that removing the additional pooling transformation did not improve sentiment classification in our setup.

### 1.4.6) Hyperparameter Optimization

After the architecture and regularization experiments did not improve the baseline, we returned to the original simple model and focused on its training configuration.

The project description notes that the provided default hyperparameters do not necessarily give the best result and suggests varying the learning rate and performing hyperparameter search.

The baseline used:

```text
Learning rate = 1e-5
Batch size = 64
```

We first increased the learning rate to 2e-5 and reduced the batch size to 32.

#### Learning Rate 2e-5 and Batch Size 32

| Epoch | Training Loss | Training Accuracy | Development Accuracy |
|------:|-------------:|------------------:|--------------------:|
| 1 | 1.260 | 0.555 | 0.481 |
| 2 | 0.983 | 0.738 | **0.532** |
| 3 | 0.760 | 0.851 | 0.523 |
| 4 | 0.556 | 0.897 | 0.508 |
| 5 | 0.381 | 0.932 | 0.514 |

This configuration reached **0.532** at epoch 2.

We then reduced the learning rate slightly while keeping batch size 32.

| Learning Rate | Batch Size | Epochs | Best Development Accuracy |
|---:|---:|---:|---:|
| 2e-5 | 32 | 5 | 0.532 |
| 1.5e-5 | 32 | 4 | 0.532 |

Both configurations reached the same best development accuracy.

We then returned to the original batch size of 64 while keeping the higher learning rate of 2e-5.

#### Learning Rate 2e-5 and Batch Size 64

| Epoch | Training Loss | Training Accuracy | Development Accuracy |
|------:|-------------:|------------------:|--------------------:|
| 1 | 1.295 | 0.571 | 0.494 |
| 2 | 1.021 | 0.668 | 0.519 |
| 3 | 0.841 | 0.782 | 0.518 |
| 4 | 0.691 | 0.837 | **0.533** |
| 5 | 0.535 | 0.896 | 0.521 |

The highest observed development accuracy was **0.533** at epoch 4.

The baseline and final configurations differ mainly in the learning rate:

| Parameter | Baseline | Best Part 2 Model |
|---|---:|---:|
| Learning rate | 1e-5 | 2e-5 |
| Batch size | 64 | 64 |
| Training epochs | 8 | 5 |
| Best development accuracy | 0.530 | **0.533** |

The most useful change was therefore increasing the learning rate from 1e-5 to 2e-5 while keeping the original batch size of 64.

Reducing the number of requested epochs from 8 to 5 also avoided unnecessary later training. However, checkpoint selection was still based on development accuracy, so the best epoch was kept automatically.

### 1.4.7) Random Seed Experiment

We also tested whether the result changed when the random seed was changed.

The seed experiments used learning rate 2e-5, batch size 32, and 5 epochs.

| Seed | Best Development Accuracy |
|---:|---:|
| 11711 | 0.532 |
| 2026 | 0.530 |
| 42 | 0.517 |

Seeds 11711 and 2026 produced similar results, while seed 42 performed noticeably worse.

This shows that SST fine tuning is sensitive to randomness. Small differences in accuracy should therefore be interpreted carefully.

For the final model, seed 11711 was kept. This is also the default seed used for the baseline.

## 1.5) Summary of All Experiments

| Experiment | Main Configuration | Best Dev Accuracy |
|---|---|---:|
| Baseline Part 01 | `pooler_output`, linear classifier, lr 1e-5, batch 64 | 0.530 |
| Label smoothing | smoothing 0.1 | 0.528 |
| Learning rate scheduler | 10 percent warmup followed by linear decay | 0.525 |
| Label smoothing with clipping | smoothing 0.05 with gradient clipping | 0.527 |
| Stronger dropout | dropout 0.5 with 5 epochs | 0.521 |
| Layer wise learning rate decay | layer specific learning rates with smoothing 0.05 | 0.527 |
| MLP classification head | 768 → 256 → 5 with layer wise learning rates | 0.522 |
| Mean pooling in `forward()` | average valid token representations | 0.527 |
| Mean pooling only for SST | average valid token representations in `predict_sentiment()` | 0.525 |
| Raw CLS representation | raw CLS from `last_hidden_state` | 0.528 |
| Learning rate tuning | lr 2e-5, batch 32, 5 epochs | 0.532 |
| Learning rate tuning | lr 1.5e-5, batch 32, 4 epochs | 0.532 |
| **Best Part 2 configuration** | **lr 2e-5, batch 64, 5 epochs** | **0.533** |

## 1.6) Analysis

The Part 1 baseline already performed well and reached a development accuracy of 0.530. This was slightly above the official reference mean of 0.526 provided in the project description.

However, the training curve showed clear overfitting. The best development result appeared at epoch 3. After this point, training accuracy continued to increase while development accuracy decreased. By epoch 8, training accuracy had reached 0.903 while development accuracy had fallen to 0.503.

For Part 2, we tested several approaches to understand which changes could improve this behaviour.

The regularization experiments included label smoothing, gradient clipping, stronger dropout, and learning rate scheduling. These methods did not improve development accuracy. Stronger dropout produced one of the weakest results at 0.521.

We also tested changes to the model itself. A larger MLP classification head reached 0.522. Mean pooling reached 0.527 when applied in the shared forward function and 0.525 when applied only to SST. Using the raw final layer CLS representation reached 0.528. These results suggest that changing the sentence representation or increasing classifier complexity was not more useful than the original simple baseline.

The most successful direction was hyperparameter tuning. Increasing the learning rate from 1e-5 to 2e-5 while keeping batch size 64 produced the highest development accuracy of **0.533**.

The seed experiments also showed that BERT fine tuning on SST can vary between runs. Seed 42 reached only 0.517 while seeds 11711 and 2026 produced results around 0.530. This means that small differences between configurations should be interpreted carefully.

Overall, the experiments showed that the original simple architecture was already strong for this task. Increasing model complexity did not improve the result. Careful tuning of the training configuration, especially the learning rate, was more useful than changing the BERT representation or classification architecture.

# 2) Semantic Textual Similarity (STS)

# 3) Quora Paraphrase Detection (QQP)

# 4) Bart Paraphrase Type Detection

## 4.1) Task Description

**Paraphrase Type Detection** task asks **which specific linguistic changes make one sentence a paraphrase of the other**. A sentence pair may contain **multiple paraphrase types simultaneously**, making this a more challenging problem than binary paraphrase detection.

Given two sentences:

- **Sentence 1:** the original sentence
- **Sentence 2:** its paraphrase

the model must determine **which paraphrase types occur between them**.

The **Extended Paraphrase Typology Corpus (ETPC)** defines **26 fine-grained paraphrase types**, organized into six higher-level groups. A sentence pair may contain multiple paraphrase types from below simultaneously.

| ETPC Label ID | Paraphrase Type | Higher-Level Group | Description | Positive | Negative | Class Weight | Interpretation |
|---:|---|---|---|---:|---:|---:|---|
| 1 | Inflectional Changes | Morphology-based changes | Changes involving inflectional morphology. | 293 | 1886 | 6.4369 | Common |
| 2 | Modal Verb Changes | Morphology-based changes | Changes involving modal verbs. | 101 | 2078 | 20.5743 | Rare |
| 3 | Derivational Changes | Morphology-based changes | Changes involving derivational morphology. | 99 | 2080 | 21.0101 | Rare |
| 4 | Spelling Changes | Lexicon-based changes | Changes in spelling while preserving the intended meaning. | 295 | 1884 | 6.3864 | Common |
| 5 | Change of Format | Lexicon-based changes | Changes in the textual/formatted representation. | 383 | 1796 | 4.6893 | Common |
| 6 | Same Polarity Substitution (contextual) | Lexicon-based changes | Context-dependent substitution with the same polarity. | 1402 | 777 | 0.5542 | 	Extremely Common |
| 7 | Same Polarity Substitution (habitual) | Lexicon-based changes | Conventional/habitual substitution with the same polarity. | 253 | 1926 | 7.6126 | Common |
| 8 | Same Polarity Substitution (named ent.) | Lexicon-based changes | Substitution involving named entities while preserving polarity. | 116 | 2063 | 17.7845 | Rare |
| 9 | Converse Substitution | Lexico-syntactic based changes | Reversing the semantic roles of an action, e.g. subject/object reversal. | 2 | 2177 | 1088.5000 | ⚠️ Extremely Rare |
| 10 | Opposite Polarity Substitution (contextual) | Lexico-syntactic based changes | Context-dependent substitution with opposite polarity. | 6 | 2173 | 362.1667 | ⚠️ Extremely Rare |
| 11 | Opposite Polarity Substitution (habitual) | Lexico-syntactic based changes | Conventional/habitual substitution with opposite polarity. | 448 | 1731 | 3.8638 | Common |
| 13 | Synthetic/analytic substitution | Lexico-syntactic based changes | Replacing a synthetic expression with an analytic expression, or vice versa. | 22 | 2157 | 98.0455 | Extremely Rare |
| 14 | Diathesis Alternation | Syntax-based changes | Changes in the grammatical realization of semantic roles, e.g. active/passive alternation. | 92 | 2087 | 22.6848 | Rare |
| 15 | Ellipsis | Syntax-based changes | Omitting information that can be recovered from context. | 10 | 2169 | 216.9000 | ⚠️ Extremely Rare |
| 16 | Coordination Changes | Syntax-based changes | Changes in coordination structures. | 38 | 2141 | 56.3421 | Extremely Rare |
| 17 | Subordination and Nesting Changes | Syntax-based changes | Changes in subordination or syntactic nesting. | 27 | 2152 | 79.7037 | Extremely Rare |
| 18 | Punctuation Changes | Discourse-based changes | Changes in punctuation. | 242 | 1937 | 8.0041 | Common |
| 21 | Direct/Indirect Style Alternations | Discourse-based changes | Changes between direct and indirect styles. | 427 | 1752 | 4.1030 | Common |
| 22 | Syntax/Discourse Structure Changes | Discourse-based changes | Changes affecting syntactic or discourse-level organization. | 39 | 2140 | 54.8718 | Extremely Rare |
| 24 | Addition/Deletion | Others | Addition or deletion of textual content. | 174 | 2005 | 11.5230 | Rare |
| 25 | Change of Order | Others | Reordering of words, phrases, or larger units. | 1677 | 502 | 0.2993 | Common |
| 26 | Semantic-based | Others | A semantic change that does not fall into the other specific categories. | 417 | 1762 | 4.2254 | Common |
| 28 | Entailment | Extremes | One expression entails another. | 192 | 1987 | 10.3490 | Rare |
| 29 | Identity | Extremes | The corresponding expression remains essentially identical. | 2162 | 17 | 0.0079 | ⚠️ Extremely Common |
| 30 | Non-paraphrase | Extremes | The two expressions do not constitute a paraphrase. | 345 | 1834 | 5.3159 | Common |
| 31 | — | — | — | 48 | 2131 | 44.3958 | Extremely Rare |

The project uses the **Extended Paraphrase Typology Corpus (ETPC)**, which contains 3,900 sentence pairs annotated with the above **26 fine-grained paraphrase types**.

## 4.2) Training and Execution

The provided project pipeline can be executed with:

```bash
python bart_detection.py
```

## 4.3) Baseline Implementation (Part 01)

The baseline implementation uses a pretrained **BART-large** encoder followed by a linear classification layer. The model is fine-tuned on the **Extended Paraphrase Typology Corpus (ETPC)**.

### 4.3.1) Baseline Model Configuration

| Parameter               | Configuration                              |
| ----------------------- | ------------------------------------------ |
| Pretrained model        |  facebook/bart-large                       |
| Transformer             | BART-large                                 |
| Task                    | Multi-label paraphrase type classification |
| Number of labels        | 26                                         |
| Classification layer    | Linear                                     |
| Output Activation       | Sigmoid                                    |
| Maximum sequence length | 512                                        |
| Batch size              | 4                                          |
| Optimizer               | AdamW                                      |
| Learning rate           | 1.5e-5                                     |
| Loss function           | Binary Cross Entropy                       |
| Number of epochs        | 5                                          |
| Prediction threshold    | 0.5                                        |
| Dataset                 | ETPC                                       |
| Train/Development split | 80/20                                      |
| Training samples        | 2,184                                      |
| Input Representation    | Sentence pair                              |
| DataLoader Shuffle      | False                                      |
| Random seed             | 11711                                      |

### 4.3.2) Baseline Training Procedure

The model is trained for **5 epochs**.

For every batch, the following steps are performed:

1. Load a batch of sentence pairs.
2. Clear the previous gradients.
3. Perform a forward pass through BART.
4. Generate 26 output probabilities.
5. Calculate BCE loss.
6. Perform backpropagation.
7. Update model parameters using AdamW.

After every epoch, the **training loss**, **training accuracy**, and **development accuracy** are calculated.

### 4.3.3) Baseline Prediction Procedure

After training, the model is switched to **evaluation mode**.

For each sentence pair:

1. The model generates **26 probabilities**.
2. A threshold of **0.5** converts probabilities into binary predictions.
3. Predictions are assigned as:
   - \> 0.5 → 1
   - ≤ 0.5 → 0

Example output:

```text
[0, 1, 0, 0, 1, 0, ..., 1, 0]
```
### 4.3.4) Baseline Results

The baseline was trained for five epochs on 2,184 training samples.

| Epoch | Training Loss | Training Accuracy | Development Accuracy |
| ----: | ------------: | ----------------: | -------------------: |
|     1 |        0.2727 |            0.9077 |               0.9039 |
|     2 |        0.2496 |            0.9162 |               0.9093 |
|     3 |        0.2241 |            0.9268 |               0.9114 |
|     4 |        0.1921 |            0.9414 |               0.9123 |
|     5 |        0.1561 |            0.9589 |           **0.9132** |

## 4.4) Experiments (Part 02)

### 4.5.1) Early stopping + best-dev checkpoint

**Motivation:** In the baseline, the model is trained for 5 epochs, with the final checkpoint used for test predictions. To reduce overfitting, early stopping is applied based on the development-set MCC, and the checkpoint with the highest MCC is restored before generating the final test predictions.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.2727 | 0.9077 | 0.0245 | 0.9039 | 0.0212 | New best |
| 2 | 0.2496 | 0.9162 | 0.0925 | 0.9093 | 0.0667 | New best |
| 3 | 0.2241 | 0.9268 | 0.1997 | 0.9114 | 0.1174 | New best |
| 4 | 0.1921 | 0.9414 | 0.3727 | 0.9123 | 0.1559 | New best |
| 5 | 0.1561 | 0.9589 | 0.5267 | 0.9132 | 0.1931 | New best |
| 6 | 0.1232 | 0.9716 | 0.6481 | 0.9106 | **0.2069** | **New best** |
| 7 | 0.0921 | 0.9791 | 0.7509 | 0.9047 | 0.1991 | No improvement (1/2) |
| 8 | 0.0700 | 0.9868 | 0.7985 | 0.9093 | 0.1935 | No improvement (2/2) |

Training was stopped after **8 epochs** because the Dev MCC did not improve for **2 consecutive epochs**. The best model was restored from **Epoch 6**, which achieved a Dev MCC of **0.2069**.

### 4.5.2) Learning-rate scheduler

**Motivation:** The motivation for adding a learning-rate scheduler is to make BART fine-tuning more stable and effective. Instead of keeping the learning rate fixed, a warm-up gradually increases it at the start, while linear decay reduces it as training progresses. This can help prevent unstable updates, improve convergence, and potentially lead to better validation performance.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.3220 | 0.9070 | 0.0194 | 0.9031 | 0.0148 | New best |
| 2 | 0.2562 | 0.9128 | 0.0688 | 0.9071 | 0.0532 | New best |
| 3 | 0.2347 | 0.9214 | 0.1506 | 0.9108 | 0.0922 | New best |
| 4 | 0.2070 | 0.9346 | 0.3005 | 0.9113 | 0.1481 | New best |
| 5 | 0.1767 | 0.9489 | 0.4374 | 0.9090 | 0.1586 | New best |
| 6 | 0.1468 | 0.9609 | 0.5243 | 0.9104 | 0.1821 | New best |
| 7 | 0.1248 | 0.9701 | 0.5919 | 0.9091 | 0.1859 | New best |
| 8 | 0.1063 | 0.9778 | 0.6595 | 0.9112 | 0.2034 | New best |
| 9 | 0.0929 | 0.9818 | 0.6912 | 0.9115 | **0.2168** | **New best** |
| 10 | 0.0844 | 0.9838 | 0.6941 | 0.9093 | 0.1879 | No improvement (1/2) |

### 4.5.3) Stratified / iterative multi-label train-dev split

**Motivation:** For a multi-label problem, ordinary random splitting can produce a dev set whose distribution of the 26 paraphrase types differs substantially from the training set. Standard train_test_split randomly samples rows, but it does not try to preserve the frequency of each individual label across train and dev. A better approach would preserve label distributions across train/dev as much as possible. The multi-label stratification algorithm attempts to preserve the proportion of each label across the splits, rather than treating the entire [0,1,0,...] vector as one categorical class. This gives a more reliable evaluation.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.3240 | 0.9068 | 0.0215 | 0.9073 | 0.0246 | New best |
| 2 | 0.2568 | 0.9138 | 0.0831 | 0.9130 | 0.0742 | New best |
| 3 | 0.2358 | 0.9225 | 0.1778 | 0.9151 | 0.1108 | New best |
| 4 | 0.2092 | 0.9340 | 0.2951 | 0.9113 | 0.1684 | New best |
| 5 | 0.1815 | 0.9508 | 0.4291 | 0.9162 | 0.2076 | New best |
| 6 | 0.1535 | 0.9585 | 0.5010 | 0.9131 | 0.2208 | New best |
| 7 | 0.1288 | 0.9674 | 0.5768 | 0.9144 | 0.2243 | New best |
| 8 | 0.1108 | 0.9735 | 0.6426 | 0.9127 | 0.2228 | No improvement (1/2) |
| 9 | 0.0977 | 0.9778 | 0.7039 | 0.9115 | **0.2280** | **New best** |
| 10 | 0.0897 | 0.9821 | 0.7191 | 0.9142 | 0.2272 | No improvement (1/2) |

### 4.5.4) Dropout regularization + gradient clipping

**Motivation:** In baseline, the classification head directly passes the BART sentence-pair representation to the final linear classifier, which may allow the model to rely too heavily on specific features and potentially overfit the training data. To improve generalization, dropout is added to the BART representation before the classification layer. In addition, gradient clipping is applied after backpropagation and before the optimizer update. This limits excessively large gradients and helps make fine-tuning more stable, particularly when updating a large pretrained Transformer model.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.3374 | 0.9061 | 0.0167 | 0.9067 | 0.0188 | New best |
| 2 | 0.2640 | 0.9122 | 0.0679 | 0.9117 | 0.0645 | New best |
| 3 | 0.2385 | 0.9214 | 0.1692 | 0.9135 | 0.1022 | New best |
| 4 | 0.2116 | 0.9348 | 0.2972 | 0.9127 | 0.1679 | New best |
| 5 | 0.1825 | 0.9460 | 0.4038 | 0.9113 | 0.1897 | New best |
| 6 | 0.1578 | 0.9560 | 0.5032 | 0.9119 | 0.2165 | New best |
| 7 | 0.1375 | 0.9620 | 0.5834 | 0.9104 | 0.2084 | No improvement (1/2) |
| 8 | 0.1186 | 0.9705 | 0.6384 | 0.9107 | **0.2219** | **New best** |
| 9 | 0.1052 | 0.9729 | 0.6567 | 0.9114 | 0.2168 | No improvement (1/2) |
| 10 | 0.0977 | 0.9768 | 0.6762 | 0.9139 | 0.2162 | No improvement (2/2) |

### 4.5.5) Replace (BCELoss + Sigmoid) with BCEWithLogitsLoss

**Motivation:** BCEWithLogitsLoss is numerically more stable. It combines sigmoid and binary cross-entropy into one operation. It is the standard formulation for multi-label classification.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.3375 | 0.9061 | 0.0174 | 0.9064 | 0.0194 | New best |
| 2 | 0.2638 | 0.9126 | 0.0711 | 0.9121 | 0.0631 | New best |
| 3 | 0.2383 | 0.9216 | 0.1778 | 0.9150 | 0.1218 | New best |
| 4 | 0.2133 | 0.9316 | 0.2781 | 0.9127 | 0.1572 | New best |
| 5 | 0.1878 | 0.9425 | 0.3763 | 0.9111 | 0.1835 | New best |
| 6 | 0.1669 | 0.9516 | 0.4761 | 0.9113 | 0.2163 | New best |
| 7 | 0.1469 | 0.9600 | 0.5463 | 0.9112 | 0.2137 | No improvement (1/2) |
| 8 | 0.1291 | 0.9668 | 0.6073 | 0.9118 | 0.2205 | New best |
| 9 | 0.1155 | 0.9699 | 0.6190 | 0.9148 | **0.2267** | **New best** |
| 10 | 0.1082 | 0.9723 | 0.6174 | 0.9148 | 0.2241 | No improvement (1/2) |

### 4.5.6) Class-weighted BCE

**Motivation:** ETPC has 26 paraphrase types, and they are unlikely to occur equally often. With ordinary BCE, common labels can dominate the loss. With class-weighted BCE, each class can have its own positive weight. It addresses class imbalance by assigning higher loss weights to positive labels. This encourages the model to pay more attention to underrepresented positive classes. This should particularly help classes that appear rarely. Also, instead of directly using the calculated positive-class weights, the square root of each weight is used. This reduces the magnitude of the weighting effect while retaining the relative importance of minority positive labels.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.5918 | 0.9058 | 0.0144 | 0.9062 | 0.0137 | New best |
| 2 | 0.5313 | 0.9065 | 0.0466 | 0.9066 | 0.0443 | New best |
| 3 | 0.4941 | 0.9089 | 0.1970 | 0.9051 | 0.1445 | New best |
| 4 | 0.4282 | 0.9168 | 0.3919 | 0.8986 | 0.1810 | New best |
| 5 | 0.3485 | 0.9311 | 0.6043 | 0.8961 | 0.2122 | New best |
| 6 | 0.2881 | 0.9407 | 0.7076 | 0.8917 | 0.2161 | New best |
| 7 | 0.2302 | 0.9546 | 0.7890 | 0.8920 | 0.2169 | New best |
| 8 | 0.1843 | 0.9634 | 0.8158 | 0.8919 | 0.2246 | New best |
| 9 | 0.1473 | 0.9703 | 0.8584 | 0.8884 | 0.2247 | New best |
| 10 | 0.1200 | 0.9732 | 0.8695 | 0.8918 | **0.2374** | **New best** |
| 11 | 0.0960 | 0.9787 | 0.8872 | 0.8918 | 0.2289 | No improvement (1/2) |
| 12 | 0.0796 | 0.9818 | 0.9044 | 0.8923 | 0.2221 | No improvement (2/2) |

ChatGPT said:
Below is a README-ready section for the class-specific MCC-optimized threshold experiment, following the style of your examples. I have kept the interpretation faithful to the results you provided and avoided claiming an improvement over the original code because the original experiment's numerical results were not provided.

### 4.5.7) Class-specific MCC-optimized prediction thresholds

**Motivation:** In the baseline, a fixed threshold of 0.5 is used for all 26 paraphrase types when converting the model's predicted probabilities into binary labels. However, the paraphrase types are imbalanced and different classes may produce probability distributions with different characteristics. A threshold of 0.5 may therefore be too high for some rare classes or too low for others. To address this, one prediction threshold is optimized independently for each of the 26 classes. The threshold search is based on the Matthews Correlation Coefficient (MCC), which is the main evaluation metric and is more suitable than accuracy for the imbalanced multi-label classification problem.

After each training epoch, the model predicts probabilities for the complete training set. For each paraphrase type, all candidate thresholds between the unique predicted probabilities are evaluated, and the threshold producing the highest training-set MCC is selected. These class-specific thresholds are then used to evaluate the development set. After training, the best model according to development MCC is restored. Finally, the thresholds are recalculated using the combined train + development data and used to generate the test predictions.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.5785 | 0.9065 | 0.0241 | 0.7671 | 0.0804 | New best |
| 2 | 0.5226 | 0.9051 | 0.0934 | 0.8433 | 0.1428 | New best |
| 3 | 0.4710 | 0.9094 | 0.2488 | 0.8892 | 0.1730 | New best |
| 4 | 0.4007 | 0.9188 | 0.4442 | 0.8845 | 0.1796 | New best |
| 5 | 0.3288 | 0.9328 | 0.6187 | 0.8949 | 0.2003 | New best |
| 6 | 0.2753 | 0.9415 | 0.6961 | 0.8977 | 0.2068 | New best |
| 7 | 0.2320 | 0.9510 | 0.7510 | 0.9026 | 0.2068 | New best |
| 8 | 0.1967 | 0.9573 | 0.7967 | 0.9049 | **0.2157** | **New best** |
| 9 | 0.1762 | 0.9641 | 0.8216 | 0.9036 | 0.2081 | No improvement (1/2) |
| 10 | 0.1634 | 0.9662 | 0.8300 | 0.9069 | 0.2130 | No improvement (2/2) |

### 4.5.8) Replace CLS (Token-0) pooling with Mean / Max / EOS pooling

**Motivation:** BART does not use a dedicated BERT-style `[CLS]` token. Nevertheless, the original baseline uses the representation of the first token as the sentence-pair representation. This experiment keeps that approach explicitly as the `cls` pooling strategy, taking the hidden representation of token 0 and passing it through dropout and the classification layer. This provides a direct baseline against which alternative pooling strategies can be compared.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.5785 | 0.9065 | 0.0241 | 0.7671 | 0.0804 | New best |
| 2 | 0.5226 | 0.9051 | 0.0934 | 0.8433 | 0.1428 | New best |
| 3 | 0.4710 | 0.9094 | 0.2488 | 0.8892 | 0.1730 | New best |
| 4 | 0.4007 | 0.9188 | 0.4442 | 0.8845 | 0.1796 | New best |
| 5 | 0.3288 | 0.9328 | 0.6187 | 0.8949 | 0.2003 | New best |
| 6 | 0.2753 | 0.9415 | 0.6961 | 0.8977 | 0.2068 | New best |
| 7 | 0.2320 | 0.9510 | 0.7510 | 0.9026 | 0.2068 | New best |
| 8 | 0.1967 | 0.9573 | 0.7967 | 0.9049 | **0.2157** | **New best** |
| 9 | 0.1762 | 0.9641 | 0.8216 | 0.9036 | 0.2081 | No improvement (1/2) |
| 10 | 0.1634 | 0.9662 | 0.8300 | 0.9069 | 0.2130 | No improvement (2/2) |

Training was stopped after **10 epochs** because the Dev MCC did not improve for **2 consecutive epochs**. The best model was restored from **Epoch 8**, which achieved a Dev MCC of **0.2157**.

**Final development performance:** Accuracy = **0.905**, MCC = **0.216**.

#### 4.5.8.1) Mean pooling

**Motivation:** Instead of relying only on the first token representation, mean pooling aggregates the contextualized representations of all non-padding tokens. The attention mask is used to exclude padding tokens from the average. This provides the classifier with information distributed throughout the complete sentence pair and may produce a more representative global representation than relying on a single token.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.5649 | 0.9072 | 0.0360 | 0.7971 | 0.1253 | New best |
| 2 | 0.5049 | 0.9043 | 0.1838 | 0.8480 | 0.1649 | New best |
| 3 | 0.4300 | 0.9163 | 0.4486 | 0.8808 | 0.1944 | New best |
| 4 | 0.3386 | 0.9362 | 0.6668 | 0.8952 | 0.2170 | New best |
| 5 | 0.2591 | 0.9526 | 0.7726 | 0.9029 | 0.2263 | New best |
| 6 | 0.2029 | 0.9608 | 0.8103 | 0.9060 | 0.2313 | New best |
| 7 | 0.1607 | 0.9694 | 0.8535 | 0.9077 | 0.2260 | No improvement (1/2) |
| 8 | 0.1287 | 0.9768 | 0.8890 | 0.9095 | 0.2316 | New best |
| 9 | 0.1076 | 0.9823 | 0.9137 | 0.9093 | **0.2354** | **New best** |
| 10 | 0.0973 | 0.9846 | 0.9246 | 0.9109 | 0.2252 | No improvement (1/2) |

The best model was restored from **Epoch 9**, which achieved the highest Dev MCC of **0.2354**.

**Final development performance:** Accuracy = **0.909**, MCC = **0.235**.

Among the four pooling strategies tested, **Mean pooling achieved the highest Dev MCC (0.2354)**.

#### 4.5.8.2) Max pooling

**Motivation:** Max pooling selects the maximum activation for each hidden dimension across all non-padding tokens. This allows the classifier to retain the strongest feature activation found anywhere in the sentence pair. Unlike mean pooling, which combines information from all tokens, max pooling emphasizes the most prominent features. This experiment evaluates whether these strongest token-level activations provide a useful representation for paraphrase-type classification.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.6041 | 0.9059 | 0.0207 | 0.7680 | 0.0703 | New best |
| 2 | 0.5246 | 0.9061 | 0.0645 | 0.8036 | 0.0910 | New best |
| 3 | 0.4868 | 0.9089 | 0.2045 | 0.8517 | 0.1483 | New best |
| 4 | 0.4234 | 0.9141 | 0.4446 | 0.8576 | 0.1498 | New best |
| 5 | 0.3437 | 0.9262 | 0.6243 | 0.8836 | 0.1556 | New best |
| 6 | 0.2804 | 0.9410 | 0.7088 | 0.8911 | 0.1605 | New best |
| 7 | 0.2358 | 0.9454 | 0.7285 | 0.8963 | 0.1800 | New best |
| 8 | 0.1966 | 0.9535 | 0.7674 | 0.9003 | **0.1824** | **New best** |
| 9 | 0.1711 | 0.9607 | 0.7867 | 0.8994 | 0.1787 | No improvement (1/2) |
| 10 | 0.1564 | 0.9618 | 0.7911 | 0.8998 | 0.1772 | No improvement (2/2) |

Training was stopped after **10 epochs** because the Dev MCC did not improve for **2 consecutive epochs**. The best model was restored from **Epoch 8**, which achieved a Dev MCC of **0.1824**.

**Final development performance:** Accuracy = **0.900**, MCC = **0.182**.

Max pooling performed worse than both CLS and mean pooling, reaching a best Dev MCC of **0.1824**. This suggests that max pooling may produce a representation that is less suitable for generalization in this task.

#### 4.5.8.3) EOS pooling

**Motivation:** BART does not contain a BERT-style `[CLS]` token, but it does use an EOS token to mark the end of the input. This experiment uses the representation of the **last EOS token** as the sentence-pair representation. When multiple EOS tokens are present, such as when encoding sentence pairs, the final EOS representation is selected. This provides a BART-specific alternative to CLS pooling while using a single contextualized token representation.

| Epoch | Loss | Train Accuracy | Train MCC | Dev Accuracy | Dev MCC | Status |
|------:|-----:|---------------:|----------:|-------------:|--------:|--------|
| 1 | 0.5718 | 0.9063 | 0.0274 | 0.7521 | 0.0967 | New best |
| 2 | 0.5232 | 0.9063 | 0.0815 | 0.8391 | 0.1422 | New best |
| 3 | 0.4790 | 0.9041 | 0.2260 | 0.8647 | 0.1653 | New best |
| 4 | 0.4175 | 0.9123 | 0.4305 | 0.8781 | 0.1829 | New best |
| 5 | 0.3461 | 0.9261 | 0.5737 | 0.8869 | 0.1925 | New best |
| 6 | 0.2924 | 0.9389 | 0.6886 | 0.8936 | 0.1869 | No improvement (1/2) |
| 7 | 0.2501 | 0.9485 | 0.7446 | 0.8960 | 0.1965 | New best |
| 8 | 0.2132 | 0.9565 | 0.7747 | 0.9016 | **0.2083** | **New best** |
| 9 | 0.1888 | 0.9634 | 0.8144 | 0.9020 | 0.2029 | No improvement (1/2) |
| 10 | 0.1728 | 0.9650 | 0.8275 | 0.9032 | 0.2000 | No improvement (2/2) |

Training was stopped after **10 epochs** because the Dev MCC did not improve for **2 consecutive epochs**. The best model was restored from **Epoch 8**, which achieved a Dev MCC of **0.2083**.

**Final development performance:** Accuracy = **0.902**, MCC = **0.208**.

EOS pooling performed better than max pooling but did not reach the performance of CLS or mean pooling. Its best Dev MCC was **0.2083**, compared with **0.2157** for CLS and **0.2354** for mean pooling.

#### 4.5.8.4) Comparison of pooling strategies

The four pooling strategies were evaluated under the same general training setup, including dropout, gradient clipping, BCEWithLogitsLoss, class weighting, multi-label stratified train/dev splitting, learning-rate scheduling, early stopping, and class-specific MCC-optimized thresholds.

| Pooling Strategy | Best Epoch | Best Dev Accuracy | Best Dev MCC |
|:-----------------|------------:|------------------:|-------------:|
| **Mean** | **9** | **0.9093** | **0.2354** |
| CLS | 8 | 0.9049 | 0.2157 |
| EOS | 8 | 0.9016 | 0.2083 |
| Max | 8 | 0.9003 | 0.1824 |

The results show that **Mean pooling performed best**, achieving a Dev MCC of **0.2354**. CLS pooling achieved the second-best result with **0.2157**, followed by EOS pooling with **0.2083**. Max pooling produced the lowest Dev MCC at **0.1824**.

Overall, the experiments indicate that **Mean pooling provides the most effective sentence-pair representation for the current BART configuration and dataset**. It achieved the highest development accuracy and MCC among the four pooling strategies tested.

Because MCC is the primary evaluation metric for this task, **Mean pooling would be selected as the preferred pooling strategy based on these experiments**.

## 4.5) Methodology (Improvements Part 02)

## 4.6) Results

## 4.7) Visualizations

## 4.8) References

# 5) BART Paraphrase Type Generation

# Acknowledgement

The project description, partial implementation, and scripts were adapted from the default final project for the Stanford [CS 224N class](https://web.stanford.edu/class/cs224n/) developed by Gabriel Poesia, John, Hewitt, Amelie Byun, John Cho, and their (large) team (Thank you!)

The BERT implementation part of the project was adapted from the "minbert" assignment developed at Carnegie Mellon University's [CS11-711 Advanced NLP](http://phontron.com/class/anlp2021/index.html),
created by Shuyan Zhou, Zhengbao Jiang, Ritam Dutt, Brendon Boldt, Aditya Veerubhotla, and Graham Neubig  (Thank you!)

Parts of the code are from the [`transformers`](https://github.com/huggingface/transformers) library ([Apache License 2.0](./LICENSE)).

Parts of the scripts and code were altered by [Jan Philip Wahle](https://jpwahle.com/) and [Terry Ruas](https://terryruas.com/).

The project was modified by [Niklas Bauer](https://github.com/ItsNiklas/) and [Tolga Ermis](https://github.com/Tollgaermis/) for the 2026 DNLP course at the University of Göttingen.
