#!/bin/bash
#SBATCH --job-name=qqp-final-inference
#SBATCH -t 08:00:00
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err
#
# Cross-fitted model/threshold selection followed by final train/dev/test
# prediction generation. Official test labels are never read.
#
#   sbatch scripts/3_Quora_Paraphrase_Detection/run_final_inference.sh
#   sbatch scripts/3_Quora_Paraphrase_Detection/run_final_inference.sh symmetry

set -uo pipefail
if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: submit this script from the repository root" >&2
  exit 1
fi
MODE="${1:-plain}"

PY="${HOME}/.conda/envs/dnlp/bin/python"
if [ ! -x "${PY}" ]; then
  echo "ERROR: interpreter not found at ${PY}" >&2
  exit 1
fi
export PATH="$(dirname "${PY}"):${PATH}"

CHECKPOINTS=(
  models/finetune-4-2e-05-qqp-cross-ri0-rd05-s11711.pt
  models/finetune-4-2e-05-qqp-cross-ri0-paws20-s11711.pt
  models/finetune-4-2e-05-qqp-cross-ri0-paws10-s11711.pt
  models/finetune-4-2e-05-qqp-cross-ri0-swp.pt
  models/finetune-4-2e-05-qqp-cross-ri0-e3-s42.pt
  models/finetune-4-2e-05-qqp-cross-ri0-e3-s1234.pt
  models/finetune-4-2e-05-qqp-cross-ri0-base-s11711.pt
  models/finetune-4-2e-05-qqp-cross-ri0-base-s42.pt
  models/finetune-4-2e-05-qqp-cross-ri0-base-s1234.pt
  models/finetune-4-2e-05-qqp-cross-ri0-e4-s11711.pt
  models/finetune-4-2e-05-qqp-cross-ri0-e4-s42.pt
  models/finetune-4-2e-05-qqp-cross-ri0-e4-s1234.pt
  models/finetune-4-2e-05-qqp-cross-ri0--clo-swp-f1.0-w1.0-bnone-s11711.pt
  models/finetune-4-2e-05-qqp-cross-ri0-e43-s42.pt
  models/finetune-4-2e-05-qqp-cross-ri0-e43-s1234.pt
)

for checkpoint in "${CHECKPOINTS[@]}"; do
  if [ ! -f "${checkpoint}" ]; then
    echo "ERROR: missing checkpoint ${checkpoint}" >&2
    exit 1
  fi
done

SYMMETRY_ARGS=()
case "${MODE}" in
  plain) ;;
  symmetry) SYMMETRY_ARGS=(--symmetry_average) ;;
  *) echo "expected mode plain|symmetry, got ${MODE}" >&2; exit 1 ;;
esac

"${PY}" --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${PY}" -c "import sys, torch; ok = torch.cuda.is_available(); print('CUDA available:', ok); sys.exit(0 if ok else 1)"
if [ $? -ne 0 ]; then
  echo "ERROR: no CUDA device visible" >&2
  exit 1
fi

"${PY}" -u analysis/3_Quora_Paraphrase_Detection/qqp_ensemble.py \
  --checkpoints "${CHECKPOINTS[@]}" \
  --device cuda \
  --batch_size 256 \
  --folds 5 \
  --seed 11711 \
  --max_members 5 \
  --bootstrap_samples 2000 \
  --output_dir predictions/bert \
  --train_dev_output_dir analysis/3_Quora_Paraphrase_Detection/predictions \
  --report "analysis/3_Quora_Paraphrase_Detection/diag/final_ensemble_${MODE}.json" \
  "${SYMMETRY_ARGS[@]}"
rc=$?
echo "=== final inference finished with exit code ${rc} ==="
exit ${rc}
