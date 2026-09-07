#!/bin/bash
#SBATCH --job-name=qqp-phase0
#SBATCH -t 04:00:00
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=16G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err
#
# QQP Part 2 architecture controls; see README.md.
#
#   sbatch scripts/3_Quora_Paraphrase_Detection/train_architecture.sh e1a  # cross-encoder
#   sbatch scripts/3_Quora_Paraphrase_Detection/train_architecture.sh e1b  # + training recipe
#   sbatch scripts/3_Quora_Paraphrase_Detection/train_architecture.sh e2   # + top-layer re-init
#   sbatch scripts/3_Quora_Paraphrase_Detection/train_architecture.sh e0   # Part-1 bi-encoder control
#
# Each arm changes one factor. The environment interpreter is called directly
# because non-interactive compute nodes do not initialize Conda shell hooks.
set -uo pipefail
if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: submit this script from the repository root" >&2
  exit 1
fi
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

COMMON="--engine v2 --use_gpu --local_files_only --option finetune --task qqp --seed ${SEED}"

case "${EXP}" in
  e0)   # Part 1 baseline, reproduced: Siamese bi-encoder, additive head
    ARGS="--para_mode bi --epochs 10 --lr 1e-5 --batch_size 64 --hidden_dropout_prob 0.1 \
          --warmup_ratio 0 --weight_decay 0 --clip_grad 0 --reinit_layers 0" ;;
  e1a)  # architecture change ONLY — Part 1 hyperparameters otherwise
    ARGS="--para_mode cross --epochs 10 --lr 1e-5 --batch_size 64 --hidden_dropout_prob 0.1 \
          --warmup_ratio 0 --weight_decay 0 --clip_grad 0 --reinit_layers 0" ;;
  e1b)  # + the standard BERT fine-tuning recipe
    ARGS="--para_mode cross --epochs 3 --lr 2e-5 --batch_size 32 --hidden_dropout_prob 0.1 \
          --warmup_ratio 0.06 --weight_decay 0.01 --clip_grad 1.0 --bf16 --reinit_layers 0" ;;
  e2)   # + re-initialize the top 2 encoder layers and the pooler
    ARGS="--para_mode cross --epochs 3 --lr 2e-5 --batch_size 32 --hidden_dropout_prob 0.1 \
          --warmup_ratio 0.06 --weight_decay 0.01 --clip_grad 1.0 --bf16 --reinit_layers 2" ;;
  *) echo "unknown experiment '${EXP}' (expected e0|e1a|e1b|e2)"; exit 1 ;;
esac

# Per-experiment prediction paths. Without this every run writes to the same
# quora-paraphrase-{dev,test}-output.csv, so concurrent jobs clobber each other
# (and would overwrite the Part 1 predictions).
OUTDIR="predictions/_experiments/phase0/${EXP}_seed${SEED}"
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
