#!/bin/bash
#SBATCH --job-name=sts_control
#SBATCH --output=logs/sts_control_%j.out
#SBATCH --error=logs/sts_control_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=00:45:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

echo "========================================"
echo "Job started: $(date)"
echo "Running on node: $(hostname)"
echo "========================================"

nvidia-smi

source ~/.bashrc
conda activate dnlp

cd ~/dnlp

# ----------------------------------------------------------------------------
# THE MISSING CONTROL for README section 2.4.7.
#
# fromNLI-unfrozen-warmup (dev Pearson 0.7432, Spearman 0.7457) changed FOUR
# things at once relative to tunedC: it started from the NLI bi-encoder, it
# dropped --freeze_bert_layers, it halved the lr to 5e-06, and it added
# warmup. So we know the combination beats tunedC and we do NOT know which
# part earned it.
#
# This run is that same recipe with the NLI checkpoint taken away and nothing
# else changed. No --init_from_checkpoint, so it starts from vanilla
# bert-base-uncased. Every other flag is byte-identical to run_sts_from_nli.sh.
#
# Reading the result:
#   * If this lands near 0.743, the gentler recipe did the work and NLI
#     pretraining contributed little to the dev score. Note that this would
#     NOT explain the residual-probe gain (+0.078, CI [+0.038, +0.119]),
#     which a recipe change has no obvious route to producing, so the two
#     findings would separate.
#   * If this lands near tunedC's 0.7356 or below, NLI pretraining is what
#     earned the improvement and section 2.4.7 can drop its main caveat.
# ----------------------------------------------------------------------------
EPOCHS=4
LR=5e-06
BATCH_SIZE=32
SEED=11711
NAME=control-newrecipe

python -u multitask_classifier.py \
    --task sts \
    --option finetune \
    --epochs $EPOCHS \
    --patience 2 \
    --lr $LR \
    --batch_size $BATCH_SIZE \
    --use_gpu \
    --seed $SEED \
    --run_name "$NAME" \
    --bert_dropout 0.20 \
    --weight_decay 0.05 \
    --warmup_steps 100 \
    --sts_dev_out "predictions/bert/sts-similarity-dev-output-${NAME}.csv" \
    --sts_test_out "predictions/bert/sts-similarity-test-output-${NAME}.csv"

CKPT="models/finetune-${EPOCHS}-${LR}-sts-${NAME}.pt"
if [ -f "$CKPT" ]; then
    echo ""
    echo "=== centering: $NAME ==="
    python -u analysis/2_Semantic_Textual_Similarity/apply_centering.py \
        --checkpoint "$CKPT" \
        --use_gpu \
        --results_out "analysis/2_Semantic_Textual_Similarity/diag/centering_${NAME}.json"
else
    echo "WARNING: $CKPT not found, skipping centering for $NAME" >&2
fi

echo ""
echo "========================================"
echo "config $NAME finished: $(date)"
[ -f "analysis/2_Semantic_Textual_Similarity/diag/centering_${NAME}.json" ] && cat "analysis/2_Semantic_Textual_Similarity/diag/centering_${NAME}.json"
echo "========================================"
