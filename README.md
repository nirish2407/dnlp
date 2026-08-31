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

## Setup instructions

* Follow `setup.sh` to properly setup a conda environment and install dependencies.
* There is a detailed description of the code structure in [STRUCTURE.md](./STRUCTURE.md), including a description of which parts you will need to implement.
* You are only allowed to use libraries that are installed by `setup.sh` (Use `setup_gwdg.sh` if you are using the GWDG clusters).
* Libraries that give you other pre-trained models or embeddings are not allowed (e.g., `transformers`).
* Use this template to create your README file of your repository: <https://github.com/gipplab/dnlp_readme_template>

## Project Description

Please refer to the project description for a through explanation of the project and its parts.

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

# 4) Bart Paraphrase Type Detection

## 4.1) Task Description

**Paraphrase Type Detection** task asks **which specific linguistic changes make one sentence a paraphrase of the other**. A sentence pair may contain **multiple paraphrase types simultaneously**, making this a more challenging problem than binary paraphrase detection.

Given two sentences:

- **Sentence 1:** the original sentence
- **Sentence 2:** its paraphrase

the model must determine **which paraphrase types occur between them**.

The **Extended Paraphrase Typology Corpus (ETPC)** defines **26 fine-grained paraphrase types**, organized into six higher-level groups. A sentence pair may contain multiple paraphrase types from below simultaneously.

| # | Paraphrase Type | Higher-Level Group | Description |
|---:|---|---|---|
| 1 | Derivational Changes | Morphology-based changes | Changes involving derivational morphology. |
| 2 | Inflectional Changes | Morphology-based changes | Changes involving inflectional morphology. |
| 3 | Modal Verb Changes | Morphology-based changes | Changes involving modal verbs. |
| 4 | Spelling Changes | Lexicon-based changes | Changes in spelling while preserving the intended meaning. |
| 5 | Change of Format | Lexicon-based changes | Changes in the textual/formatted representation. |
| 6 | Same Polarity Substitution (contextual) | Lexicon-based changes | Context-dependent substitution with the same polarity. |
| 7 | Same Polarity Substitution (habitual) | Lexicon-based changes | Conventional/habitual substitution with the same polarity. |
| 8 | Same Polarity Substitution (named ent.) | Lexicon-based changes | Substitution involving named entities while preserving polarity. |
| 9 | Converse Substitution | Lexico-syntactic based changes | Reversing the semantic roles of an action, e.g. subject/object reversal. |
| 10 | Opposite Polarity Substitution (contextual) | Lexico-syntactic based changes | Context-dependent substitution with opposite polarity. |
| 11 | Opposite Polarity Substitution (habitual) | Lexico-syntactic based changes | Conventional/habitual substitution with opposite polarity. |
| 12 | Synthetic/analytic substitution | Lexico-syntactic based changes | Replacing a synthetic expression with an analytic expression, or vice versa. |
| 13 | Coordination Changes | Syntax-based changes | Changes in coordination structures. |
| 14 | Diathesis Alternation | Syntax-based changes | Changes in the grammatical realization of semantic roles, e.g. active/passive alternation. |
| 15 | Ellipsis | Syntax-based changes | Omitting information that can be recovered from context. |
| 16 | Negation Switching | Syntax-based changes | Switching between affirmative and negative constructions. |
| 17 | Subordination and Nesting Changes | Syntax-based changes | Changes in subordination or syntactic nesting. |
| 18 | Direct/Indirect Style Alternations | Discourse-based changes | Changes between direct and indirect styles. |
| 19 | Punctuation Changes | Discourse-based changes | Changes in punctuation. |
| 20 | Syntax/Discourse Structure Changes | Discourse-based changes | Changes affecting syntactic or discourse-level organization. |
| 21 | Entailment | Extremes | One expression entails another. |
| 22 | Identity | Extremes | The corresponding expression remains essentially identical. |
| 23 | Non-paraphrase | Extremes | The two expressions do not constitute a paraphrase. |
| 24 | Addition/Deletion | Others | Addition or deletion of textual content. |
| 25 | Change of Order | Others | Reordering of words, phrases, or larger units. |
| 26 | Semantic-based | Others | A semantic change that does not fall into the other specific categories. |

The project uses the **Extended Paraphrase Typology Corpus (ETPC)**, which contains 3,900 sentence pairs annotated with the above **26 fine-grained paraphrase types**.

## 4.2) Training and Execution

The provided project pipeline can be executed with:

```bash
python bart_detection.py
```

## 4.3) Baseline Implementation (Part 01)

The baseline implementation uses a pretrained **BART-large** encoder followed by a linear classification layer. The model is fine-tuned on the **Extended Paraphrase Typology Corpus (ETPC)**.

### 4.3.1) Model Configuration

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

### 4.3.2) Training Procedure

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

### 4.3.3) Prediction Procedure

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
| 7 | 0.1288 | 0.9674 | 0.5768 | 0.9144 | **0.2243** | **New best** |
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
| 6 | 0.1578 | 0.9560 | 0.5032 | 0.9119 | **0.2165** | **New best** |
| 7 | 0.1375 | 0.9620 | 0.5834 | 0.9104 | 0.2084 | No improvement (1/2) |
| 8 | 0.1186 | 0.9705 | 0.6384 | 0.9107 | **0.2219** | **New best** |
| 9 | 0.1052 | 0.9729 | 0.6567 | 0.9114 | 0.2168 | No improvement (1/2) |
| 10 | 0.0977 | 0.9768 | 0.6762 | 0.9139 | 0.2162 | No improvement (2/2) |

### 4.5.5) Replace (BCELoss + Sigmoid) with BCEWithLogitsLoss

**Motivation:** BCEWithLogitsLoss is numerically more stable. It combines sigmoid and binary cross-entropy into one operation. It is the standard formulation for multi-label classification.

### 4.5.6) Class-weighted BCE

**Motivation:** ETPC has 26 paraphrase types, and they are unlikely to occur equally often. With ordinary BCE, common labels can dominate the loss. With class-weighted BCE, each class can have its own positive weight. This should particularly help classes that appear rarely.

## 4.5) Methodology (Improvements Part 02)

## 4.6) Results

## 4.7) Visualizations

## 4.8) References


# Acknowledgement

The project description, partial implementation, and scripts were adapted from the default final project for the Stanford [CS 224N class](https://web.stanford.edu/class/cs224n/) developed by Gabriel Poesia, John, Hewitt, Amelie Byun, John Cho, and their (large) team (Thank you!)

The BERT implementation part of the project was adapted from the "minbert" assignment developed at Carnegie Mellon University's [CS11-711 Advanced NLP](http://phontron.com/class/anlp2021/index.html),
created by Shuyan Zhou, Zhengbao Jiang, Ritam Dutt, Brendon Boldt, Aditya Veerubhotla, and Graham Neubig  (Thank you!)

Parts of the code are from the [`transformers`](https://github.com/huggingface/transformers) library ([Apache License 2.0](./LICENSE)).

Parts of the scripts and code were altered by [Jan Philip Wahle](https://jpwahle.com/) and [Terry Ruas](https://terryruas.com/).

The project was modified by [Niklas Bauer](https://github.com/ItsNiklas/) and [Tolga Ermis](https://github.com/Tollgaermis/) for the 2026 DNLP course at the University of Göttingen.
