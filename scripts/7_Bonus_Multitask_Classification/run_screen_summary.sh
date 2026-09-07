#!/bin/bash
#SBATCH --job-name=bonus2-screen
#SBATCH -t 03:00:00
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err
#
# Score every BONUS D.2 checkpoint on the development split and write one
# tracked JSON report that backs the tables in docs/7_Bonus_Multitask_Classification/bonus-d2-multitask.md.
#
# Usage:
#   sbatch scripts/7_Bonus_Multitask_Classification/run_screen_summary.sh
#   sbatch scripts/7_Bonus_Multitask_Classification/run_screen_summary.sh 'models/*bonus2-mt-smoe*.pt'

set -uo pipefail
if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: submit this script from the repository root" >&2
  exit 1
fi

PY="${HOME}/.conda/envs/dnlp/bin/python"
OUT="analysis/7_Bonus_Multitask_Classification/diag/architecture_screen.json"
PATTERNS=("models/*bonus2-*.pt" "models/*qqp-cross-ri0-swp.pt")
if [ "$#" -gt 0 ]; then
  PATTERNS=("$@")
fi

if [ ! -x "${PY}" ]; then
  echo "ERROR: interpreter not found at ${PY}" >&2
  exit 1
fi

export PATH="$(dirname "${PY}"):${PATH}"
"${PY}" -c "import sys, torch; ok=torch.cuda.is_available(); print('CUDA available:', ok); sys.exit(0 if ok else 1)" || exit 1
"${PY}" -u analysis/7_Bonus_Multitask_Classification/bonus_d2_summary.py \
  --glob "${PATTERNS[@]}" \
  --out "${OUT}" \
  --batch_size 256 \
  --device cuda
