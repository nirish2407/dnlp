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
  mahmoud.abdellahi@stud.uni-goettingen.de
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

_Models used: Not used_

- **Generating ideas, outlines, and workflows**  
  No
- **Improving existing ideas**  
  No
- **Finding gaps or compare aspects of ideas**  
  No

### Literature Review

_Models used: Not used_

- **Finding literature**  
  No
- **Finding examples from known literature**  
  No
- **Adding additional literature for existing statements and facts**  
  No
- **Comparing literature**  
  No

### Methodology

_Models used: Not used_

- **Proposing new solutions to problems**  
  No
- **Finding iterative optimizations**  
  No
- **Comparing related solutions**  
  No

### Experiments

_Models used: Not used_

- **Designing new experiments**  
  No
- **Editing existing experiments**  
  No
- **Finding, comparing, and aggregating results**  
  No

### Writing

_Models used: ChatGPT, Claude_

- **Generating new text based on instructions**  
  Yes
- **Assisting in improving own content**  
  Yes
- **Paraphrasing related work**  
  Yes
- **Putting other works in perspective**  
  No

### Presentation

_Models used: ChatGPT, Claude_

- **Generating new artifacts**  
  Yes
- **Improving the aesthetics of artifacts**  
  Yes
- **Finding relations between own or related artifacts**  
  No

### Coding

_Models used: ChatGPT, Claude_

- **Generating new code based on descriptions or existing code**  
  Yes
- **Refactoring and optimizing existing code**  
  Yes
- **Comparing aspects of existing code**  
  Yes

### Data

_Models used: Not used_

- **Suggesting new sources for data collection**  
  No
- **Cleaning, normalizing, or standardizing data**  
  No
- **Finding relations between data and collection methods**  
  No

### Ethics

_Models used: ChatGPT, Claude_

- **What are the implications of using AI for this project?**  
  AI was used in this task for two things only: assistance with writing code, and assistance with writing documentation. Used this way it speeds up implementation and produces a clearer report. The risks are that generated code can be subtly wrong and that fluent prose can make a weak result read as a strong one. The research decisions are therefore mine: which improvements to try, which controls each one needs, and what the measurements mean were not delegated to a model, and every claim in the QQP report is tied to a tracked diagnostic file rather than to a model's assertion.
- **What steps are we taking to mitigate errors of AI for this project?**  
  AI-assisted code was executed and measured before it was believed, never accepted because it looked correct. Each improvement changes exactly one thing against a seed-matched control, so no reported gain rests on a generated claim about what ought to work. The ensemble is cross-fitted over five folds, so the selection is never scored on the examples that chose it, and its gain is reported with a paired bootstrap interval. Reported numbers are recomputed from the JSON diagnostics by `tests/test_reported_numbers.py`, which fails the test suite if a table disagrees with its source; this check has already caught incorrect figures in an earlier draft of this project's own report. Results that did not survive their controls, such as the transitive-closure augmentation, are reported as negative results rather than removed.
- **What steps are we taking to minimize the chance of harm or inappropriate use of AI for this project?**  
  AI was used only as an assistant on this research task. It did not produce or alter any label, did not inspect the official test labels, was never used to select a model on the test split, and did not edit prediction values by hand. The PAWS loader rejects any path containing `dev`, `validation` or `test`, so no evaluation split can enter training. No personal data was processed beyond the public course datasets, and no decision about any individual was made or supported by a model. This card discloses the use.
- **The corresponding authors verify and agree with the modifications or generations of their used AI-generated content**  
  Yes. All AI-assisted code and documentation in the QQP task has been reviewed, executed and verified against the tracked diagnostics before being reported.

## 7) Multitask Classification (SST + QQP + STS)

- **Correspondence(s)**  
  Mahmoud Abdellahi
- **Contact(s)**  
  mahmoud.abdellahi@stud.uni-goettingen.de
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

_Models used: Not used_

- **Generating ideas, outlines, and workflows**  
  No
- **Improving existing ideas**  
  No
- **Finding gaps or compare aspects of ideas**  
  No

### Literature Review

_Models used: Not used_

- **Finding literature**  
  No
- **Finding examples from known literature**  
  No
- **Adding additional literature for existing statements and facts**  
  No
- **Comparing literature**  
  No

### Methodology

_Models used: Not used_

- **Proposing new solutions to problems**  
  No
- **Finding iterative optimizations**  
  No
- **Comparing related solutions**  
  No

### Experiments

_Models used: Not used_

- **Designing new experiments**  
  No
- **Editing existing experiments**  
  No
- **Finding, comparing, and aggregating results**  
  No

### Writing

_Models used: ChatGPT, Claude_

- **Generating new text based on instructions**  
  Yes
- **Assisting in improving own content**  
  Yes
- **Paraphrasing related work**  
  Yes
- **Putting other works in perspective**  
  No

### Presentation

_Models used: ChatGPT, Claude_

- **Generating new artifacts**  
  Yes
- **Improving the aesthetics of artifacts**  
  Yes
- **Finding relations between own or related artifacts**  
  No

### Coding

_Models used: ChatGPT, Claude_

- **Generating new code based on descriptions or existing code**  
  Yes
- **Refactoring and optimizing existing code**  
  Yes
- **Comparing aspects of existing code**  
  Yes

### Data

_Models used: Not used_

- **Suggesting new sources for data collection**  
  No
- **Cleaning, normalizing, or standardizing data**  
  No
- **Finding relations between data and collection methods**  
  No

### Ethics

_Models used: ChatGPT, Claude_

- **What are the implications of using AI for this project?**  
  AI was used in this task for two things only: assistance with writing code, and assistance with writing documentation. This task reimplements pretraining-scale ideas – sparse upcycling, top-k token routing, Switch-style load balancing – at fine-tuning scale, so the implementation is intricate and a generated detail can be wrong in a way that still runs. The matching risk in the write-up is that fluent prose narrates a convincing mechanism for what is really seed noise. The research decisions stay mine, the reported conclusion is a negative one held to three seeds, and the architectural choice is stated as a tie rather than a win.
- **What steps are we taking to mitigate errors of AI for this project?**  
  Every replicated configuration is run on three seeds, because three single-seed conclusions in this study reversed on replication; the report says so instead of quoting the seed that looked best. The sparse encoder is asserted to be an exact re-parameterisation of dense minBERT at step zero to within 1e-5 by the test suite, so an upcycling error in generated code cannot pass silently. Claims about the routing mechanism rest on tracked diagnostics rather than on argument. Reported values are recomputed from those JSON files by `tests/test_reported_numbers.py`, which caught three router entropy figures in this task's own earlier draft that matched no measurement – including one for a setting that had never been run; the missing run was then executed rather than estimated.
- **What steps are we taking to minimize the chance of harm or inappropriate use of AI for this project?**  
  AI was used only as an assistant on this research task. It did not produce or alter any label, did not inspect the official test labels, was never used to select a model on the test split, and did not edit prediction values by hand; every diagnostic report records `official_test_labels_used: false`. Only the public course datasets were processed, no personal data was involved, and no decision concerning any individual was made or supported by a model. This card discloses the use.
- **The corresponding authors verify and agree with the modifications or generations of their used AI-generated content**  
  Yes. All AI-assisted code and documentation in the multitask bonus task has been reviewed, executed and verified against the tracked diagnostics before being reported.

