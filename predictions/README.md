# Prediction artifacts

## Canonical submission paths

The five mandatory Part 2 test predictions use the exact paths required by the
course, and only these files enter the submission ZIP:

- `bert/sst-sentiment-test-output.csv`
- `bert/sts-similarity-test-output.csv`
- `bert/quora-paraphrase-test-output.csv`
- `bart/etpc-paraphrase-detection-test-output.csv`
- `bart/etpc-paraphrase-generation-test-output.csv`

The matching final train and development predictions stay in this directory as
well, as the project description requires. Each task owner controls only their
own canonical filenames; `scripts/3_Quora_Paraphrase_Detection/run_final_inference.sh` writes the QQP
files directly to `bert/`.

## Research artifacts

| Directory | Contents | In the ZIP? |
|---|---|---|
| `bert/multitask/` | BONUS D.2 selected model, train/dev/test | no, but tracked |
| `_experiments/` | every per-experiment prediction grid | no, gitignored |

`predictions/_experiments/` is the single scratch area for experimental
outputs. It holds `phase0/` and `phase1/` (QQP architecture and training
screens), `bonus2/` (BONUS D.2 runs), and `part1_backup/` (the immutable Part 1
QQP predictions, which must never be overwritten). One ignore rule covers the
whole tree, and nothing in it is ever packaged.

## Before building the ZIP

```bash
"${HOME}/.conda/envs/dnlp/bin/python" prepare_submit.py --check_only
```

The validator checks filenames, headers, row counts, unique IDs and full ID
coverage against the official test files, and refuses to package an incomplete
submission.
