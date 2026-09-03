# Repository guide

This document describes where code, results, and reports belong, so that five
task owners can work in the same repository without overwriting each other's
artifacts. It complements the top-level [`README.md`](../README.md), which
carries the graded project report.

## Layout

```text
.
├── README.md                       group report (course template)
├── analysis/                       evaluation and diagnostic programs
│   └── diag/<task>/                tracked machine-readable metric reports
├── data/                           course datasets (external data is ignored)
├── docs/                           per-task method and result reports
├── models/                         checkpoints (ignored by Git)
├── predictions/                    canonical model outputs
│   ├── bert/                       minBERT outputs
│   ├── bart/                       BART outputs
│   └── _experiments/               per-experiment grids (ignored by Git)
├── sanity_test/                    course-provided minBERT and AdamW checks
├── run_train.sh                    course scaffold launchers, kept for
├── run_gpu_sanity_check.sh           the other task owners
├── scripts/<task>/                 SLURM launchers for long-running work
├── slurm_files/                    cluster logs (ignored by Git)
└── tests/                          focused regression tests
```

The two course-provided launchers `run_train.sh` and
`run_gpu_sanity_check.sh` are kept at the repository root unchanged, so that
task owners who depend on them are not disrupted. New long-running work is
added under `scripts/<task>/` instead of by editing them.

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
| `analysis/bonus_d2_summary.py` | development scoring of every Bonus D.2 checkpoint |
| `bart_detection.py` | paraphrase-type detection pipeline |
| `bart_generation.py` | paraphrase-type generation pipeline |
| `prepare_submit.py` | submission validation and ZIP creation |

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

## Conventions for a new task contribution

1. Put long-running launchers under `scripts/<task>/` and keep them
   idempotent, argument-driven, and safe to resubmit.
2. Put the method, controls, plots, failures, and limitations in
   `docs/task-<name>.md`, following
   [`docs/task-report-template.md`](task-report-template.md).
3. Put small machine-readable metric reports under `analysis/diag/<task>/` so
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
predictions at the matching paths, as the project description requires. Bonus
D.2 outputs live under `predictions/bert/multitask/` and are deliberately not
part of the five-file submission. Experimental prediction grids belong in
the ignored `predictions/_experiments/` tree and must never enter
the ZIP.

## Merging a teammate contribution

1. Merge the implementation without removing existing task paths.
2. Add a reproducible launcher under `scripts/<task>/`.
3. Add final train/dev/test predictions at the canonical paths.
4. Add verified baseline and improvement values to the `README.md` tables.
5. Add the task report under `docs/`.
6. Update the member-contribution and AI-usage sections.
7. Run, in order:

   ```bash
   cd sanity_test && python optimizer_test.py && python sanity_check.py && cd ..
   python -m unittest discover -s tests -t . -v
   python prepare_submit.py --check_only
   ```

## Generated and local-only files

Git ignores checkpoints (`models/`, `*.pt`), SLURM logs (`slurm_files/`),
external datasets (`data/external/`), the course project description, Python
caches, and every prediction path except the canonical outputs listed above.
