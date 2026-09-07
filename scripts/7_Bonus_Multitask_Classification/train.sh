#!/bin/bash
#SBATCH --job-name=bonus2-multitask
#SBATCH -t 12:00:00
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=20G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err
#
# Bonus Task 2: QQP + SST + STS.
#
# Usage:
#   sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-prop [seed]
#   sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-sqrt [seed]
#   sbatch scripts/7_Bonus_Multitask_Classification/train.sh mt-smoe [seed]
#
# See docs/7_Bonus_Multitask_Classification/bonus-d2-multitask.md for all baselines and controls.
#
# The controlled architecture screen uses seed 11711; the selected model and the
# dense baseline are additionally replicated on seeds 42 and 1234.

set -uo pipefail
if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: submit this script from the repository root" >&2
  exit 1
fi
EXP="${1:-mt-mmoe}"
SEED="${2:-11711}"

PY="${HOME}/.conda/envs/dnlp/bin/python"
if [ ! -x "${PY}" ]; then
  echo "ERROR: interpreter not found at ${PY}" >&2
  exit 1
fi
export PATH="$(dirname "${PY}"):${PATH}"

echo "=== Bonus Task 2 experiment: ${EXP}  seed: ${SEED} ==="
"${PY}" --version
module load git 2>/dev/null || true
echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${PY}" -c "import sys, torch; ok = torch.cuda.is_available(); print('CUDA available:', ok, '|', torch.cuda.get_device_name(0) if ok else 'NO GPU'); sys.exit(0 if ok else 1)"
if [ $? -ne 0 ]; then
  echo "ERROR: no CUDA device visible; aborting before the long run." >&2
  exit 1
fi

BASE="--engine v2 --use_gpu --local_files_only --option finetune --seed ${SEED} \
      --para_mode cross --sts_mode cross --epochs 4 --lr 2e-5 --batch_size 32 \
      --hidden_dropout_prob 0.1 --warmup_ratio 0.06 --weight_decay 0.01 \
      --clip_grad 1.0 --bf16 --reinit_layers 0 \
      --early_stop_patience 2 --early_stop_min_delta 0.0005"

# Shared sparse-MoE recipe. The individual controls below rewrite exactly one
# of these flags, so every sparse run differs from the selected model in one
# documented way.
SMOE_BASE="--task multitask --mt_arch smoe --mt_schedule sqrt \
      --mt_sampling_alpha 0.5 --moe_layers top4 --moe_num_experts 8 \
      --moe_top_k 2 --moe_init upcycle --moe_expert_act gelu \
      --moe_aux_weight 0.01 --moe_zloss_weight 0.001 --skip_optimizer_state"

case "${EXP}" in
  st-qqp)
    ARGS="--task qqp --aug_swap" ;;
  st-sst)
    ARGS="--task sst" ;;
  st-sts)
    ARGS="--task sts" ;;
  mt-prop)
    ARGS="--task multitask --mt_arch shared --mt_schedule proportional" ;;
  mt-sqrt)
    ARGS="--task multitask --mt_arch shared --mt_schedule sqrt --mt_sampling_alpha 0.5" ;;
  mt-unif)
    ARGS="--task multitask --mt_arch shared --mt_schedule uniform" ;;
  mt-e1)
    ARGS="--task multitask --mt_arch expert1 --mt_schedule sqrt --mt_sampling_alpha 0.5" ;;
  mt-dense)
    ARGS="--task multitask --mt_arch dense --mt_dense_hidden 768 \
          --mt_schedule sqrt --mt_sampling_alpha 0.5" ;;
  mt-omoe)
    ARGS="--task multitask --mt_arch omoe --mt_num_experts 4 \
          --mt_expert_hidden 192 --mt_schedule sqrt --mt_sampling_alpha 0.5" ;;
  mt-mmoe)
    ARGS="--task multitask --mt_arch mmoe --mt_num_experts 4 \
          --mt_expert_hidden 192 --mt_schedule sqrt --mt_sampling_alpha 0.5" ;;

  # --- Mixtral-style sparse Mixture-of-Experts ---------------------------
  # Selected model: the feed-forward of the top four encoder layers becomes
  # eight upcycled experts with token-level top-2 routing.
  mt-smoe)
    ARGS="${SMOE_BASE}" ;;
  # Switch Transformer routing: one expert per token.
  mt-smoe-top1)
    ARGS="${SMOE_BASE/--moe_top_k 2/--moe_top_k 1}" ;;
  # Does the load-balancing loss matter, or does the router balance itself?
  mt-smoe-noaux)
    ARGS="${SMOE_BASE/--moe_aux_weight 0.01/--moe_aux_weight 0.0}" ;;
  # Balancing weight sweep: 0.01 is the Switch Transformer pretraining default
  # and drives the router to a perfectly uniform load in four fine-tuning
  # epochs, which leaves no room for specialisation. 0.001 keeps a weak
  # balancing pressure, and the router z-loss is dropped so that the logit
  # scale is free too.
  mt-smoe-aux001)
    ARGS="${SMOE_BASE/--moe_aux_weight 0.01 --moe_zloss_weight 0.001/--moe_aux_weight 0.001 --moe_zloss_weight 0.0}" ;;
  # Parameter-matched control: the pretrained feed-forward neurons are split
  # across experts instead of replicated, so capacity stays at dense BERT.
  mt-smoe-split)
    ARGS="${SMOE_BASE/--moe_init upcycle/--moe_init split}" ;;
  # Does the pretrained feed-forward initialisation matter?
  mt-smoe-rand)
    ARGS="${SMOE_BASE/--moe_init upcycle/--moe_init random}" ;;
  # Placement control: the same expert budget spread over the whole stack.
  mt-smoe-every3)
    ARGS="${SMOE_BASE/--moe_layers top4/--moe_layers every3}" ;;
  mt-sts-corr)
    ARGS="--task multitask --mt_arch shared --mt_schedule sqrt \
          --mt_sampling_alpha 0.5 --sts_corr_weight 0.1" ;;
  mt-no-sts)
    ARGS="--task multitask --mt_tasks sst,qqp --mt_arch shared \
          --mt_schedule sqrt --mt_sampling_alpha 0.5" ;;
  *)
    echo "unknown experiment '${EXP}'" >&2
    echo "expected st-qqp|st-sst|st-sts|mt-prop|mt-sqrt|mt-unif|mt-e1|mt-dense|mt-omoe|mt-mmoe|" >&2
    echo "         mt-smoe|mt-smoe-top1|mt-smoe-noaux|mt-smoe-aux001|mt-smoe-split|" >&2
    echo "         mt-smoe-rand|mt-smoe-every3|" >&2
    echo "         mt-sts-corr|mt-no-sts" >&2
    exit 1 ;;
esac

OUTDIR="predictions/_experiments/bonus2/${EXP}_seed${SEED}"
mkdir -p "${OUTDIR}"
ARGS="${ARGS} --exp_tag bonus2-${EXP} \
      --sst_dev_out ${OUTDIR}/sst-sentiment-dev-output.csv \
      --sst_test_out ${OUTDIR}/sst-sentiment-test-output.csv \
      --quora_dev_out ${OUTDIR}/quora-paraphrase-dev-output.csv \
      --quora_test_out ${OUTDIR}/quora-paraphrase-test-output.csv \
      --sts_dev_out ${OUTDIR}/sts-similarity-dev-output.csv \
      --sts_test_out ${OUTDIR}/sts-similarity-test-output.csv"

echo "args: ${BASE} ${ARGS}"
echo "predictions -> ${OUTDIR}"
"${PY}" -u multitask_classifier.py ${BASE} ${ARGS}
rc=$?
echo "=== ${EXP} finished with exit code ${rc} ==="
exit ${rc}
