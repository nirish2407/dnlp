#!/bin/bash
#SBATCH --job-name=qqp-phase1
#SBATCH -t 08:00:00
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=16G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err
#
# QQP Part 2, Phase 1 -- relational augmentation. See QQP_ARCHITECTURE.md section 4.
#
# The architecture is FROZEN here (cross-encoder, re-init 2). Only the training data
# changes, so every result stays attributable.
#
#   sbatch run_phase1.sh e3     swap augmentation only              (symmetry)
#   sbatch run_phase1.sh e4     + transitive closure, all 60035     <-- the contribution
#   sbatch run_phase1.sh e5     closure REPLACE control             (rate + N held fixed)
#   sbatch run_phase1.sh e5b    closure 25% dose                    (dose-response)
#   sbatch run_phase1.sh e5c    closure 50% dose                    (dose-response)
#   sbatch run_phase1.sh e6     closure, derived pairs weighted 0.5
#   sbatch run_phase1.sh e7     closure + derived negatives         (expected to HURT)
#   sbatch run_phase1.sh e43    closure + swap                      (best combo)
#
# Baseline for all of these is Phase 0 e2 (cross + recipe + re-init 2).

set -uo pipefail
EXP="${1:-e1b}"
SEED="${2:-11711}"

PY="${HOME}/.conda/envs/dnlp/bin/python"
if [ ! -x "${PY}" ]; then
  echo "ERROR: interpreter not found at ${PY}" >&2
  exit 1
fi
export PATH="$(dirname "${PY}"):${PATH}"

echo "=== experiment: ${EXP}  seed: ${SEED} ==="
"${PY}" --version
module load git 2>/dev/null || true
echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Fail fast rather than silently training on CPU for four hours.
"${PY}" -c "import sys, torch; ok = torch.cuda.is_available(); print('CUDA available:', ok, '|', torch.cuda.get_device_name(0) if ok else 'NO GPU'); sys.exit(0 if ok else 1)"
if [ $? -ne 0 ]; then
  echo "ERROR: no CUDA device visible; aborting before the long run." >&2
  exit 1
fi

COMMON="--use_gpu --local_files_only --option finetune --task qqp --seed ${SEED}"

# Phase 0 findings baked in:
#   reinit_layers 0  -- e1b (0.890) beat e2 (0.884) and had converged; e2 was still
#                       climbing at epoch 3, so re-init needs its own longer schedule
#                       rather than being bundled in here.
#   epochs 4 + early stopping -- e1b plateaued at epoch 2 on 135k rows, but Phase 1
#                       sets are 150k-390k rows and will converge differently. Let
#                       each run find its own stopping point instead of forcing one.
#                       patience=2, not 1: dev noise on 33.8k examples is ~+/-0.002.
BASE="--para_mode cross --epochs 4 --lr 2e-5 --batch_size 32 --hidden_dropout_prob 0.1 \
      --warmup_ratio 0.06 --weight_decay 0.01 --clip_grad 1.0 --bf16 --reinit_layers 0 \
      --early_stop_patience 2 --early_stop_min_delta 0.0005"

case "${EXP}" in
  e3)   ARGS="${BASE} --aug_swap" ;;
  e4)   ARGS="${BASE} --aug_closure" ;;
  e5)   ARGS="${BASE} --aug_closure --closure_balance replace --replace_frac 0.5" ;;
  e5b)  ARGS="${BASE} --aug_closure --closure_frac 0.25" ;;
  e5c)  ARGS="${BASE} --aug_closure --closure_frac 0.50" ;;
  e6)   ARGS="${BASE} --aug_closure --closure_weight 0.5" ;;
  e7)   ARGS="${BASE} --aug_closure --aug_derived_neg" ;;
  e43)  ARGS="${BASE} --aug_closure --aug_swap" ;;
  *) echo "unknown experiment '${EXP}' (e3|e4|e5|e5b|e5c|e6|e7|e43)"; exit 1 ;;
esac
# Per-experiment prediction paths. Without this every run writes to the same
# quora-paraphrase-{dev,test}-output.csv, so concurrent jobs clobber each other
# (and would overwrite the Part 1 predictions).
OUTDIR="predictions/bert/phase1/${EXP}_seed${SEED}"
mkdir -p "${OUTDIR}"
ARGS="${ARGS} --quora_dev_out ${OUTDIR}/quora-paraphrase-dev-output.csv \
      --quora_test_out ${OUTDIR}/quora-paraphrase-test-output.csv"

ARGS="${ARGS} --exp_tag ${EXP}"

echo "args: ${COMMON} ${ARGS}"
echo "predictions -> ${OUTDIR}"
"${PY}" -u multitask_classifier.py ${COMMON} ${ARGS}
rc=$?
echo "=== ${EXP} finished with exit code ${rc} ==="
exit ${rc}
