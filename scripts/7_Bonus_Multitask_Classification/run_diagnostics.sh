#!/bin/bash
#SBATCH --job-name=bonus2-routing-diag
#SBATCH -t 03:00:00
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

# Usage:
#   sbatch scripts/7_Bonus_Multitask_Classification/run_diagnostics.sh                       # sparse MoE
#   sbatch scripts/7_Bonus_Multitask_Classification/run_diagnostics.sh <ckpt> <out.json>     # any router
#
# Works for both Bonus D.2 router families: the sparse token-routed encoder
# (--mt_arch smoe) and the dense example-level gates (--mt_arch omoe|mmoe).
PY="${HOME}/.conda/envs/dnlp/bin/python"
CKPT="${1:-models/finetune-4-2e-05-multitask-cross-ri0-bonus2-mt-mmoe-s11711.pt}"
OUT="${2:-analysis/7_Bonus_Multitask_Classification/diag/routing.json}"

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
"${PY}" -u analysis/7_Bonus_Multitask_Classification/multitask_moe_diagnostics.py \
  --ckpt "${CKPT}" \
  --out "${OUT}" \
  --batch_size 256 \
  --device cuda
