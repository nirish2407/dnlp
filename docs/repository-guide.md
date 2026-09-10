# Repository guide

This document describes where code, results, and reports belong, so that five
task owners can work in the same repository without overwriting each other's
artifacts. It complements the top-level [`README.md`](../README.md), which
carries the graded project report.

## Layout

```text
.
├── README.md                       group report (course template)
├── analysis/<n>_<Task_Name>/       evaluation and diagnostic programs
│   └── diag/                       tracked machine-readable metric reports
├── data/                           course datasets (external data is ignored)
├── docs/<n>_<Task_Name>/           per-task method and result reports
├── models/                         checkpoints (ignored by Git)
├── predictions/                    canonical model outputs
│   ├── bert/                       minBERT outputs
│   ├── bart/                       BART outputs
│   └── _experiments/               per-experiment grids (ignored by Git)
├── sanity_test/                    course-provided minBERT and AdamW checks
├── run_train.sh                    course scaffold launchers, kept for
├── run_gpu_sanity_check.sh           the other task owners
├── scripts/<n>_<Task_Name>/        SLURM launchers for long-running work
├── slurm_files/                    cluster logs (ignored by Git)
└── tests/<n>_<Task_Name>/          focused regression tests
```

The two course-provided launchers `run_train.sh` and
`run_gpu_sanity_check.sh` are kept at the repository root unchanged, so that
task owners who depend on them are not disrupted. New long-running work is
added under `scripts/<n>_<Task_Name>/` instead of by editing them.

### Per-task directories

`analysis/`, `docs/`, `scripts/` and `tests/` are each split by task. A task's
directory is named `<n>_<Task_Name>`, where `n` is its section number in
`README.md`:

| Section | Directory |
|---|---|
| 1) SST Sentiment Classification | `1_Sentiment_Analysis` |
| 2) Semantic Textual Similarity | `2_Semantic_Textual_Similarity` |
| 3) Quora Paraphrase Detection | `3_Quora_Paraphrase_Detection` |
| 4) BART Paraphrase Type Detection | `4_Bart_Paraphrase_Type_Detection` |
| 5) BART Paraphrase Type Generation | `5_BART_Paraphrase_Type_Generation` |
| 6) BONUS minBert Paraphrase Type Detection | `6_minBert_Paraphrase_Type_Detection` |
| 7) BONUS Multitask Classification | `7_Bonus_Multitask_Classification` |

The same names are used by the AI Usage Cards in `AI_Usage_Cards/`, so a task
can be followed across the repository by one string.

Anything genuinely shared stays at the top of its directory:
`docs/repository-guide.md`, `docs/task-report-template.md`,
`scripts/shared/` and `tests/report_tables.py`.

### Why the analysis task directories are not Python packages

A directory name beginning with a digit is not a valid Python identifier, so
`analysis/<n>_<Task_Name>/` could never be reached by an `import` statement.
Rather than work around that, these directories are deliberately **not**
packages: they hold runnable programs, which the SLURM launchers invoke by
path. Tests load them the same way:

```python
from tests.report_tables import QQP_TASK, load_task_module

qqp_ensemble = load_task_module(QQP_TASK, "qqp_ensemble")
```

`tests/<n>_<Task_Name>/` *are* packages, because `unittest discover` requires
an `__init__.py`; discovery imports them by string, which digits do not break.

Two consequences worth knowing before moving anything again:

- Each analysis program puts the repository root on `sys.path` itself, computed
  as three levels above its own file. If a program moves to a different depth
  and that expression is not updated, `from datasets import ...` silently
  resolves to the installed Hugging Face `datasets` package instead of the
  project's `datasets.py`. `tests/test_repository_layout.py` pins this.
- `unittest` runs with the repository root already on `sys.path`, so it will
  *not* reproduce that failure. Check a program by running it directly from
  another directory.

## Shared core modules

These root modules are shared across tasks and must not be duplicated:

| File | Responsibility |
|---|---|
| `bert.py` | minBERT attention, layers, embeddings, and forward pass |
| `base_bert.py` | pretrained-weight loading and base utilities |
| `moe.py` | sparse Mixture-of-Experts layers and encoder conversion |
| `tokenizer.py` | course-provided BERT tokenizer |
| `optimizer.py` | AdamW implementation |
| `datasets.py` | dataset loading, pair encoding, and batching |
| `evaluation.py` | development/test evaluation and prediction writing |
| `multitask_classifier.py` | task heads, routing architectures, and the CLI |
| `multitask_training.py` | QQP and SST/QQP/STS training engine |
| `qqp_augment.py` | relational augmentation of the QQP training split |
| `analysis/7_Bonus_Multitask_Classification/bonus_d2_summary.py` | development scoring of every Bonus D.2 checkpoint |
| `bart_detection.py` | paraphrase-type detection pipeline |
| `bart_generation.py` | paraphrase-type generation pipeline |
| `prepare_submit.py` | course-provided ZIP creation |

`evaluation.py` and `multitask_classifier.py` are the likeliest merge-conflict
points. Resolve conflicts semantically: preserve existing task behaviour, keep
the Bonus D.2 code paths restricted to SST/QQP/STS, and rerun the full test
suite afterwards.

### STS head selection

`--sts_mode` chooses the STS head and defaults to `auto`:

| Value | Head | Used by |
|---|---|---|
| `cosine` | parameter-free cosine of two pooled vectors, rescaled to [0, 5] | `--task sts` |
| `cross` | learned head over `[CLS] a [SEP] b [SEP]` | `--task multitask` (required) |
| `bi` | learned head over two concatenated pooled vectors | ablations |

`auto` resolves to `cosine` for `--task sts` and `cross` otherwise, so the
single-task STS model and the Bonus D.2 multitask model each keep the head they
were trained with.

### Two training engines

`multitask_classifier.py` carries two training paths, selected by `--engine`:

| Engine | What it is | Used by |
|---|---|---|
| `legacy` (default) | the original loop, restored byte-for-byte | SST, STS, ETPC |
| `v2` | the Part 2 / Bonus D.2 engine in `multitask_training.py` | QQP, multitask |

The legacy loop uses plain `AdamW(lr)` with no weight decay and no scheduler,
so the numbers the SST and STS owners reported reproduce from the commands they
documented. It ignores `--weight_decay`, `--warmup_ratio`, `--early_stop_*` and
every augmentation flag; those belong to `v2`, which the launchers under
`scripts/3_*` and `scripts/7_*` pass explicitly. `--task multitask` requires
`v2` and refuses to run on the legacy loop, whose multitask branch is a stub.

Checkpoints written before Part 2 carry a five-key config with no `task` field,
and two different models share that shape: the Part 1 QQP model, with only a
paraphrase head, and the original multitask model, which also had a sentiment
head. `infer_checkpoint_config` tells them apart by reading the stored
parameters, so both still load. `tests/test_shared_code_compatibility.py` pins
all of this.

## Conventions for a new task contribution

1. Put long-running launchers under `scripts/<n>_<Task_Name>/` and keep them
   idempotent, argument-driven, and safe to resubmit.
2. Put the method, controls, plots, failures, and limitations in
   `docs/<n>_<Task_Name>/`, following
   [`docs/task-report-template.md`](task-report-template.md).
3. Put small machine-readable metric reports under `analysis/<n>_<Task_Name>/diag/` so
   every number in a report can be traced to a file.
4. Keep only the decision summary and the required result tables in
   `README.md`.
5. Add focused tests to `tests/` for any new loss, sampler, or data rule.
6. Never commit checkpoints, external datasets, caches, or SLURM logs.

## Prediction ownership

The five mandatory test outputs are fixed by the project description:

| Owner | Required path |
|---|---|
| SST | `predictions/bert/sst-sentiment-test-output.csv` |
| STS | `predictions/bert/sts-similarity-test-output.csv` |
| QQP | `predictions/bert/quora-paraphrase-test-output.csv` |
| Paraphrase-type detection | `predictions/bart/etpc-paraphrase-detection-test-output.csv` |
| Paraphrase-type generation | `predictions/bart/etpc-paraphrase-generation-test-output.csv` |

Each owner also keeps the corresponding final train and development
predictions, next to the analysis that reads them rather than in
`predictions/`: STS in `analysis/2_Semantic_Textual_Similarity/`, QQP and
Bonus D.2 in `analysis/<n>_<Task_Name>/predictions/`. That keeps `predictions/`
down to what is actually submitted. The Bonus D.2 test outputs are the one
exception: they live under `predictions/bert/multitask/` and are deliberately
not part of the five-file submission. Experimental prediction grids belong in
the ignored `predictions/_experiments/` tree and must never enter
the ZIP.

## Merging a teammate contribution

1. Merge the implementation without removing existing task paths.
2. Add a reproducible launcher under `scripts/<n>_<Task_Name>/`.
3. Add final train/dev/test predictions at the canonical paths.
4. Add verified baseline and improvement values to the `README.md` tables.
5. Add the task report under `docs/`.
6. Update the member-contribution and AI-usage sections.
7. Run, in order:

   ```bash
   cd sanity_test && python optimizer_test.py && python sanity_check.py && cd ..
   python -m unittest discover -s tests -t . -v
   python prepare_submit.py
   ```

## Generated and local-only files

Git ignores checkpoints (`models/`, `*.pt`), SLURM logs (`slurm_files/`),
external datasets (`data/external/`), the course project description, Python
caches, and every prediction path except the canonical outputs listed above.
