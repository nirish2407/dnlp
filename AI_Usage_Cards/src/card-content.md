# AI Usage Card content (plain text)

Field-by-field values for the two cards owned by Mahmoud Abdellahi, for
pasting into the questionnaire at <https://ai-cards.org> if the PDFs are
generated there instead of from the LaTeX sources in this folder.

Where a value shows two entries separated by `|`, the first belongs to
ChatGPT and the second to Claude.

## 3) Quora Paraphrase Detection (QQP)

- **Correspondence(s)**  
  Mahmoud Abdellahi
- **Contact(s)**  
  moh.mah.fatah@gmail.com
- **Affiliation(s)**  
  University of Göttingen
- **Project Name**  
  DNLP SS26 Final Project
- **Key Application(s)**  
  Paraphrase detection on Quora Question Pairs with a minBERT cross-encoder, relational and adversarial data augmentation, and a cross-fitted checkpoint ensemble
- **Model(s)**  
  ChatGPT  |  Claude
- **Date(s) Used**  
  2026/08/29 – 2026/09/05  |  2026/08/29 – 2026/09/05
- **Version(s)**  
  GPT-5.6 Sol  |  Opus 5

### Ideation

_Models used: ChatGPT, Claude_

- **Generating ideas, outlines, and workflows**  
  Yes
- **Improving existing ideas**  
  Yes
- **Finding gaps or compare aspects of ideas**  
  Yes

### Literature Review

_Models used: ChatGPT, Claude_

- **Finding literature**  
  Yes
- **Finding examples from known literature**  
  Yes
- **Adding additional literature for existing statements and facts**  
  Yes
- **Comparing literature**  
  Yes

### Methodology

_Models used: ChatGPT, Claude_

- **Proposing new solutions to problems**  
  Yes
- **Finding iterative optimizations**  
  Yes
- **Comparing related solutions**  
  Yes

### Experiments

_Models used: ChatGPT, Claude_

- **Designing new experiments**  
  Yes
- **Editing existing experiments**  
  Yes
- **Finding, comparing, and aggregating results**  
  Yes

### Writing

_Models used: ChatGPT, Claude_

- **Generating new text based on instructions**  
  Yes
- **Assisting in improving own content**  
  Yes
- **Paraphrasing related work**  
  Yes
- **Putting other works in perspective**  
  Yes

### Presentation

_Models used: ChatGPT, Claude_

- **Generating new artifacts**  
  Yes
- **Improving the aesthetics of artifacts**  
  Yes
- **Finding relations between own or related artifacts**  
  Yes

### Coding

_Models used: ChatGPT, Claude_

- **Generating new code based on descriptions or existing code**  
  Yes
- **Refactoring and optimizing existing code**  
  Yes
- **Comparing aspects of existing code**  
  Yes

### Data

_Models used: ChatGPT, Claude_

- **Suggesting new sources for data collection**  
  Yes
- **Cleaning, normalizing, or standardizing data**  
  Yes
- **Finding relations between data and collection methods**  
  No

### Ethics

_Models used: ChatGPT, Claude_

- **What are the implications of using AI for this project?**  
  AI assistance shortened the path from a published method to a working, measured experiment: it helped locate the relevant literature (R-Drop, PAWS, few-sample BERT fine-tuning), draft the training and diagnostic code, and write up the results. The risks are that a model states a method or a number confidently and wrongly, and that fluent prose hides a weak result. Both risks are answered by measurement rather than by trust: every claim in the QQP report is tied to a tracked diagnostic file, and the experimental design, the choice of controls, and the interpretation of the outcomes remain my own.
- **What steps are we taking to mitigate errors of AI for this project?**  
  Every suggestion was executed and measured before it was believed. Each improvement changes exactly one thing against a seed-matched control, so no reported gain rests on an AI-generated claim about what should work. The ensemble is cross-fitted over five folds, so the selection is never scored on the examples that chose it, and its gain is reported with a paired bootstrap interval. Reported numbers are recomputed from JSON diagnostics by `tests/test_reported_numbers.py`, which fails the test suite if a table disagrees with its source; this check has already caught incorrect figures in an earlier draft of this project's own report. Results that did not survive their controls, such as the transitive-closure augmentation, are reported as negative results rather than removed.
- **What steps are we taking to minimize the chance of harm or inappropriate use of AI for this project?**  
  AI was used only as an assistant on this research task. It did not produce or alter any label, did not inspect the official test labels, was never used to select a model on the test split, and did not edit prediction values by hand. The PAWS loader rejects any path containing `dev`, `validation` or `test`, so no evaluation split can enter training. No personal data was processed beyond the public course datasets, and no decision about any individual was made or supported by a model. This card discloses the use.
- **The corresponding authors verify and agree with the modifications or generations of their used AI-generated content**  
  Yes. All AI-assisted content in the QQP task has been reviewed, executed and verified against the tracked diagnostics before being reported.

## 7) Multitask Classification (SST + QQP + STS)

- **Correspondence(s)**  
  Mahmoud Abdellahi
- **Contact(s)**  
  moh.mah.fatah@gmail.com
- **Affiliation(s)**  
  University of Göttingen
- **Project Name**  
  DNLP SS26 Final Project
- **Key Application(s)**  
  BONUS D.2: one shared minBERT encoder trained jointly on SST, QQP and STS; task-sampling study, dense Multi-gate Mixture-of-Experts, and a sparse Mixtral-style Mixture-of-Experts encoder with routing diagnostics
- **Model(s)**  
  ChatGPT  |  Claude
- **Date(s) Used**  
  2026/09/01 – 2026/09/05  |  2026/09/01 – 2026/09/05
- **Version(s)**  
  GPT-5.6 Sol  |  Opus 5

### Ideation

_Models used: ChatGPT, Claude_

- **Generating ideas, outlines, and workflows**  
  Yes
- **Improving existing ideas**  
  Yes
- **Finding gaps or compare aspects of ideas**  
  Yes

### Literature Review

_Models used: ChatGPT, Claude_

- **Finding literature**  
  Yes
- **Finding examples from known literature**  
  Yes
- **Adding additional literature for existing statements and facts**  
  Yes
- **Comparing literature**  
  Yes

### Methodology

_Models used: ChatGPT, Claude_

- **Proposing new solutions to problems**  
  Yes
- **Finding iterative optimizations**  
  Yes
- **Comparing related solutions**  
  Yes

### Experiments

_Models used: ChatGPT, Claude_

- **Designing new experiments**  
  Yes
- **Editing existing experiments**  
  Yes
- **Finding, comparing, and aggregating results**  
  Yes

### Writing

_Models used: ChatGPT, Claude_

- **Generating new text based on instructions**  
  Yes
- **Assisting in improving own content**  
  Yes
- **Paraphrasing related work**  
  Yes
- **Putting other works in perspective**  
  Yes

### Presentation

_Models used: ChatGPT, Claude_

- **Generating new artifacts**  
  Yes
- **Improving the aesthetics of artifacts**  
  Yes
- **Finding relations between own or related artifacts**  
  Yes

### Coding

_Models used: ChatGPT, Claude_

- **Generating new code based on descriptions or existing code**  
  Yes
- **Refactoring and optimizing existing code**  
  Yes
- **Comparing aspects of existing code**  
  Yes

### Data

_Models used: ChatGPT, Claude_

- **Suggesting new sources for data collection**  
  No
- **Cleaning, normalizing, or standardizing data**  
  Yes
- **Finding relations between data and collection methods**  
  No

### Ethics

_Models used: ChatGPT, Claude_

- **What are the implications of using AI for this project?**  
  This task reimplements pretraining-scale ideas – sparse upcycling, top-k token routing, Switch-style load balancing – at fine-tuning scale, where the published intuitions largely do not hold. AI assistance made that literature reachable and helped write the Mixture-of-Experts code and the routing diagnostics. The specific risk here is that a model narrates a plausible mechanism for a result that is really seed noise, and that a fluent write-up makes a negative result look like a positive one. The reported conclusion is therefore a negative one, held to three seeds, and the architectural choice is stated as a tie rather than a win.
- **What steps are we taking to mitigate errors of AI for this project?**  
  Every replicated configuration is run on three seeds, because three single-seed conclusions in this study reversed on replication; the report says so explicitly instead of quoting the seed that looked best. The sparse encoder is asserted to be an exact re-parameterisation of dense minBERT at step zero to within 1e-5 by the test suite, so an upcycling bug cannot pass silently. Claims about the mechanism rest on tracked routing diagnostics rather than on argument. Reported values are recomputed from those JSON files by `tests/test_reported_numbers.py`, which caught three router entropy figures in this task's own earlier draft that matched no measurement – including one for a setting that had never been run; the missing run was then executed rather than estimated.
- **What steps are we taking to minimize the chance of harm or inappropriate use of AI for this project?**  
  AI was used only as an assistant on this research task. It did not produce or alter any label, did not inspect the official test labels, was never used to select a model on the test split, and did not edit prediction values by hand; every diagnostic report records `official_test_labels_used: false`. Only the public course datasets were processed, no personal data was involved, and no decision concerning any individual was made or supported by a model. This card discloses the use.
- **The corresponding authors verify and agree with the modifications or generations of their used AI-generated content**  
  Yes. All AI-assisted content in the multitask bonus task has been reviewed, executed and verified against the tracked diagnostics before being reported.

