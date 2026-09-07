#!/bin/bash
#SBATCH --job-name=sts_from_nli
#SBATCH --output=logs/sts_from_nli_%j.out
#SBATCH --error=logs/sts_from_nli_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=01:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

echo "========================================"
echo "Job started: $(date)"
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
# Stage 2 of 2: STS-B finetune, warm-started from the NLI bi-encoder checkpoint
# (models/nli-biencoder.pt, NLI-dev acc 0.7931 after 1 epoch on SNLI+MultiNLI)
# instead of vanilla bert-base-uncased. --init_from_checkpoint loads that
# checkpoint's bert.* weights; the STS classifier head is still initialised
# fresh (multitask_classifier.py:320-331).
#
# First attempt (fromNLI-tunedC, tunedC's config unchanged) came in worse than
# plain-BERT tunedC: raw Pearson 0.7144 vs 0.7391. Four changes for this
# attempt, aimed at not disturbing what NLI pretraining already built:
#
#   * No --freeze_bert_layers. tunedC froze the bottom 3 layers because the
#     layer-wise study showed those barely move under STS finetuning *starting
#     from vanilla BERT*. That doesn't hold here -- this encoder already moved
#     once under NLI and freezing locks in NLI-specific low-level features
#     before STS-B ever sees them.
#   * lr dropped 1e-05 -> 5e-06. Standard continued-pretraining advice: a
#     smaller step size is less likely to erase what the first stage learned.
#   * epochs 6 -> 4, patience 3 -> 2. Matches SBERT's own published STS
#     regression recipe (2-4 epochs) and stops early stopping from riding far
#     past the actual peak.
#   * --warmup_steps 100 (new flag, multitask_classifier.py). ~0.5 epoch of
#     linear lr ramp (5,719 train pairs / batch 32 = ~179 steps/epoch). No
#     decay after -- just avoids a large lr step from the very first batch,
#     which is the specific failure mode warmup addresses when continuing from
#     a checkpoint pretrained on a different task. Default is 0 (off), so this
#     flag is a no-op for every other run in this repo unless passed explicitly.
# ----------------------------------------------------------------------------
EPOCHS=4
LR=5e-06
BATCH_SIZE=32
SEED=11711
NAME=fromNLI-unfrozen-warmup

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
    --init_from_checkpoint models/nli-biencoder.pt \
    --sts_dev_out "predictions/bert/sts-similarity-dev-output-${NAME}.csv" \
    --sts_test_out "predictions/bert/sts-similarity-test-output-${NAME}.csv"

# ----------------------------------------------------------------------------
# Post-hoc mean-centering, same as run_sts_tuned.sh.
# ----------------------------------------------------------------------------
CKPT="models/finetune-${EPOCHS}-${LR}-sts-${NAME}.pt"
if [ -f "$CKPT" ]; then
    echo ""
    echo "=== centering: $NAME ==="
    python -u analysis/2_Semantic_Textual_Similarity/apply_centering.py \
        --checkpoint "$CKPT" \
        --use_gpu \
        --sts_dev_out "predictions/bert/sts-similarity-dev-output-${NAME}-centered.csv" \
        --sts_test_out "predictions/bert/sts-similarity-test-output-${NAME}-centered.csv" \
        --results_out "analysis/2_Semantic_Textual_Similarity/diag/centering_${NAME}.json"
else
    echo "WARNING: $CKPT not found, skipping centering for $NAME" >&2
fi

echo ""
echo "========================================"
echo "config $NAME finished: $(date)"
[ -f "analysis/2_Semantic_Textual_Similarity/diag/centering_${NAME}.json" ] && cat "analysis/2_Semantic_Textual_Similarity/diag/centering_${NAME}.json"
echo "========================================"
