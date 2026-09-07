#!/bin/bash
#SBATCH --job-name=sts_seed_layer
#SBATCH --output=logs/sts_seed_layer_%A_%a.out
#SBATCH --error=logs/sts_seed_layer_%A_%a.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
# Array of 3 independent tasks: two seed replicates of tunedC's exact config,
# plus one same-config run reading out from layer 11 instead of 12. The
# original tunedA/B/C sweep used the same config (epochs=6, patience=3) and
# finished inside a 30-minute budget, so per-epoch compute here is unchanged
# -- BertModel runs all 12 layers regardless of --readout_layer,
# output_hidden_states only adds the (cheap) bookkeeping of keeping
# references to the intermediate layer outputs that already exist in the
# forward pass. Budgeted at double that (1h) for margin against cluster
# variance (GPU sharing under grete:shared, I/O contention), same lesson as
# the residual-probe dump job that timed out at 40 min and needed bumping.
#SBATCH --array=0-2
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

echo "========================================"
echo "Job started: $(date)"
echo "Array job ${SLURM_ARRAY_JOB_ID}, task ${SLURM_ARRAY_TASK_ID}"
echo "Running on node: $(hostname)"
echo "========================================"

# Show allocated GPU
nvidia-smi

# Load environment
source ~/.bashrc
conda activate dnlp

# Move to the repository (optional if you always submit from the repo)
cd ~/dnlp

# ----------------------------------------------------------------------------
# Two questions this sweep answers:
#
#   1. Is tunedC's dev Pearson 0.7356 a stable result or a lucky seed? Two
#      more seeds (2026, 42) at the IDENTICAL config (bert_dropout 0.20,
#      weight_decay 0.05, freeze_bert_layers 3, epochs 6, patience 3, lr
#      1e-05, batch 32) as the original tunedC (seed 11711, already trained,
#      not re-run here). compare_seeds.py reports mean +/- spread across all
#      three once this job finishes.
#
#   2. Does reading out from layer 11 instead of 12 -- which the residual
#      probe found carries more non-lexical signal (dev Spearman 0.405 vs
#      0.384 at mean_no_special pooling, 0.402 vs 0.383 at the mean pooling
#      predict_similarity actually trains with) -- translate into a better
#      TRAINED model, not just a better frozen-feature probe score? Same
#      tunedC config and seed, just --readout_layer 11.
#
# Each task writes its own checkpoint and prediction files under a distinct
# --run_name; nothing from tunedC or the earlier tunedA/B sweep is touched.
# ----------------------------------------------------------------------------
EPOCHS=6
LR=1e-05
BATCH_SIZE=32
BERT_DROPOUT=0.20
WEIGHT_DECAY=0.05
FREEZE_LAYERS=3

case ${SLURM_ARRAY_TASK_ID} in
    0)  # seed replicate 1
        NAME=tunedC_seed2026
        SEED=2026
        EXTRA=()
        ;;
    1)  # seed replicate 2
        NAME=tunedC_seed42
        SEED=42
        EXTRA=()
        ;;
    2)  # same config and seed as tunedC, readout from layer 11 instead of 12
        NAME=tunedC_L11
        SEED=11711
        EXTRA=(--readout_layer 11)
        ;;
    *)
        echo "ERROR: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
        exit 1
        ;;
esac

echo ""
echo "########################################"
echo "# config: $NAME (seed=$SEED)"
echo "# extra args: ${EXTRA[*]}"
echo "########################################"

python -u multitask_classifier.py \
    --task sts \
    --option finetune \
    --epochs $EPOCHS \
    --patience 3 \
    --lr $LR \
    --batch_size $BATCH_SIZE \
    --bert_dropout $BERT_DROPOUT \
    --weight_decay $WEIGHT_DECAY \
    --freeze_bert_layers $FREEZE_LAYERS \
    --use_gpu \
    --seed $SEED \
    --run_name "$NAME" \
    --sts_dev_out "predictions/bert/sts-similarity-dev-output-${NAME}.csv" \
    --sts_test_out "predictions/bert/sts-similarity-test-output-${NAME}.csv" \
    "${EXTRA[@]}"

echo ""
echo "========================================"
echo "config $NAME finished: $(date)"
echo "========================================"
