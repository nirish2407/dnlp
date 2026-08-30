# QQP Part 2 — Results

Generated from the SLURM logs and prediction files. `slurm_files/` is gitignored, so this
file is the tracked record of the epoch curves.

All dev accuracies recomputed independently from the prediction CSVs against
`data/quora-paraphrase-dev.csv` (n=33,783), not copied from training logs.

## Main table

| Run | Description | Dev acc | Low-overlap positives | PAWS-Wiki | Flip rate | best tau |
|---|---|---|---|---|---|---|
| `part1` | Part 1 bi-encoder (additive head) | 0.7788 | 0.7801 | 0.5546 | 0.0924 | 0.65 |
| `e1a` | cross-encoder, Part 1 hyperparameters | 0.8887 | 0.8503 | 0.4845 | 0.0551 | 0.48 |
| `e1b` | cross-encoder + standard recipe  [BASELINE] | 0.8904 | 0.8420 | 0.4724 | 0.0461 | 0.49 |
| `e2` | e1b + re-init top 2 layers | 0.8835 | 0.8340 | 0.4854 | 0.0465 | 0.44 |
| `e3` | + swap augmentation (symmetry) | 0.8916 | 0.8515 | 0.4793 | 0.0260 | 0.34 |
| `e4` | + transitive closure, all 60035 | 0.8909 | 0.8612 | 0.4642 | 0.0472 | 0.75 |
| `e5b` | closure 25% dose | 0.8897 | 0.8487 | 0.4743 | 0.0533 | 0.64 |
| `e5c` | closure 50% dose | 0.8887 | 0.8534 | 0.4784 | 0.0487 | 0.50 |
| `e6` | closure, derived pairs weighted 0.5 | 0.8891 | 0.8480 | 0.4556 | 0.0465 | 0.59 |
| `e5` | closure REPLACE control (N and prior fixed) | 0.8799 | 0.8198 | 0.4759 | 0.0567 | 0.57 |
| `e7` | closure + derived negatives (77.4% precise) | 0.8875 | 0.8340 | 0.4888 | 0.0563 | 0.70 |
| `e43` | closure + swap | 0.8877 | 0.8567 | 0.4779 | 0.0248 | 0.87 |

Reference points: PAWS majority class = 0.558 (44.2% positive).
Xu et al. (2019) report ~0.047 flip rate for BERT cross-encoders on QQP.
Noise floor +/-0.005, measured from e1a's converged epochs (see below).

## Per-epoch dev accuracy

- `e1a ` 0.870 -> 0.884 -> 0.885 -> 0.888 -> 0.884 -> 0.889 -> 0.884 -> 0.889 -> 0.884 -> 0.883
- `e1b ` 0.878 -> 0.890 -> 0.890
- `e2  ` 0.871 -> 0.881 -> 0.884
- `e3  ` 0.883 -> 0.891 -> 0.890 -> 0.892
- `e4  ` 0.879 -> 0.887 -> 0.891 -> 0.891
- `e5b ` 0.879 -> 0.887 -> 0.889 -> 0.890
- `e5c ` 0.877 -> 0.888 -> 0.888 -> 0.889
- `e6  ` 0.881 -> 0.889 -> 0.886 -> 0.890 -> 0.889
- `e5  ` 0.863 -> 0.879 -> 0.880 -> 0.879
- `e7  ` 0.877 -> 0.887 -> 0.887 -> 0.887
- `e43 ` 0.881 -> 0.885 -> 0.884 -> 0.888

e1a ran 10 epochs and oscillates 0.883-0.889 after epoch 4; that +/-0.005 band is the
empirical noise floor used to judge every other difference.

## Dose-response on low-overlap positives (n=4,229)

| Derived pairs added | Low-overlap positive acc |
|---:|---:|
| 0 (e1b) | 0.8420 |
| 15,009 (e5b, 25%) | 0.8487 |
| 30,018 (e5c, 50%) | 0.8534 |
| 60,035 (e4, 100%) | 0.8612 |

Monotone. The replace control (e5), holding row count and class prior fixed while
substituting derived pairs for labelled ones, goes the other way: 0.8198.

