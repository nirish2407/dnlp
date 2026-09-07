#!/bin/bash
#SBATCH --job-name=sts_from_nli_seeds
#SBATCH --output=logs/sts_from_nli_seeds_%A_%a.out
#SBATCH --error=logs/sts_from_nli_seeds_%A_%a.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
# Array of 2 independent seed replicates, same budget-per-task reasoning as
# run_sts_seed_and_layer_sweep.sh: each config alone finished in ~15 minutes,
# so 45 minutes is ample margin for cluster variance.
#SBATCH --array=0-1
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=00:45:00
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
# Seed-stability check for fromNLI-unfrozen-warmup (dev raw Pearson 0.7432,
# Spearman 0.7457 at seed 11711, registered as "fromNLI" in
# pooling_geometry_analysis.py). Same question run_sts_seed_and_layer_sweep.sh
# asked of tunedC: is this a stable result or a lucky seed? Two more seeds
# (2026, 42) at the IDENTICAL config -- no freeze_bert_layers, lr 5e-06,
# epochs 4, patience 2, warmup_steps 100, bert_dropout 0.20, weight_decay
# 0.05, init_from_checkpoint models/nli-biencoder.pt.
#
# Each task writes its own checkpoint and prediction files under a distinct
# --run_name; the original seed-11711 run is untouched.
# ----------------------------------------------------------------------------
EPOCHS=4
LR=5e-06
BATCH_SIZE=32
BERT_DROPOUT=0.20
WEIGHT_DECAY=0.05
WARMUP_STEPS=100

case ${SLURM_ARRAY_TASK_ID} in
    0)
        NAME=fromNLI-unfrozen-warmup_seed2026
        SEED=2026
        ;;
    1)
        NAME=fromNLI-unfrozen-warmup_seed42
        SEED=42
        ;;
    *)
        echo "ERROR: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
        exit 1
        ;;
esac

echo ""
echo "########################################"
echo "# config: $NAME (seed=$SEED)"
echo "########################################"

python -u multitask_classifier.py \
    --task sts \
    --option finetune \
    --epochs $EPOCHS \
    --patience 2 \
    --lr $LR \
    --batch_size $BATCH_SIZE \
    --bert_dropout $BERT_DROPOUT \
    --weight_decay $WEIGHT_DECAY \
    --warmup_steps $WARMUP_STEPS \
    --use_gpu \
    --seed $SEED \
    --run_name "$NAME" \
    --init_from_checkpoint models/nli-biencoder.pt \
    --sts_dev_out "predictions/bert/sts-similarity-dev-output-${NAME}.csv" \
    --sts_test_out "predictions/bert/sts-similarity-test-output-${NAME}.csv"

echo ""
echo "========================================"
echo "config $NAME finished: $(date)"
echo "========================================"

# ----------------------------------------------------------------------------
# Only the LAST array task (the one still running once both checkpoints exist)
# runs the stability comparison, so it isn't attempted twice with the other
# seed's checkpoint possibly still missing. SLURM array tasks run independently
# and in any order, so this is a best-effort convenience, not a dependency --
# if task 0 finishes after task 1, run compare_seeds.py by hand once both
# checkpoints are on disk.
# ----------------------------------------------------------------------------
BASE_CKPT="models/finetune-${EPOCHS}-${LR}-sts-fromNLI-unfrozen-warmup.pt"
SEED2026_CKPT="models/finetune-${EPOCHS}-${LR}-sts-fromNLI-unfrozen-warmup_seed2026.pt"
SEED42_CKPT="models/finetune-${EPOCHS}-${LR}-sts-fromNLI-unfrozen-warmup_seed42.pt"
if [ "${SLURM_ARRAY_TASK_ID}" -eq 1 ] && [ -f "$BASE_CKPT" ] && [ -f "$SEED2026_CKPT" ] && [ -f "$SEED42_CKPT" ]; then
    echo ""
    echo "=== seed stability: fromNLI-unfrozen-warmup ==="
    python -u analysis/2_Semantic_Textual_Similarity/compare_seeds.py --checkpoints "$BASE_CKPT" "$SEED2026_CKPT" "$SEED42_CKPT" --use_gpu
fi
