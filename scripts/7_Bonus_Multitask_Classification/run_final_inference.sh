#!/bin/bash
#SBATCH --job-name=bonus2-final-infer
#SBATCH -t 04:00:00
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=20G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err

set -uo pipefail
if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: submit this script from the repository root" >&2
  exit 1
fi

PY="${HOME}/.conda/envs/dnlp/bin/python"
# The submitted Bonus D.2 model is the task-gated MMoE, evaluated from the
# seed-11711 checkpoint (the pre-registered main seed). Every multitask
# configuration in this study is statistically tied on the development mean,
# so the choice rests on the architecture being the task's contribution rather
# than on a score difference the metric cannot resolve; docs/7_Bonus_Multitask_Classification/bonus-d2-multitask.md
# reports MMoE's three-seed mean, not its best seed.
# Pass a different checkpoint to regenerate any other model's predictions.
CKPT="${1:-models/finetune-4-2e-05-multitask-cross-ri0-bonus2-mt-mmoe-s11711.pt}"

if [ ! -x "${PY}" ]; then
  echo "ERROR: interpreter not found at ${PY}" >&2
  exit 1
fi
if [ ! -f "${CKPT}" ]; then
  echo "ERROR: checkpoint not found at ${CKPT}" >&2
  exit 1
fi

export PATH="$(dirname "${PY}"):${PATH}"
"${PY}" -c "import sys, torch; ok=torch.cuda.is_available(); print('CUDA available:', ok); sys.exit(0 if ok else 1)" || exit 1
"${PY}" -u analysis/7_Bonus_Multitask_Classification/multitask_final_inference.py \
  --ckpt "${CKPT}" \
  --output_dir predictions/bert/multitask \
  --train_dev_output_dir analysis/7_Bonus_Multitask_Classification/predictions \
  --report analysis/7_Bonus_Multitask_Classification/diag/final_metrics.json \
  --batch_size 256 \
  --device cuda
