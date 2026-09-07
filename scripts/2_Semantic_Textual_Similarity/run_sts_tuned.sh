#!/bin/bash
#SBATCH --job-name=sts_tuned
#SBATCH --output=logs/sts_tuned_%A_%a.out
#SBATCH --error=logs/sts_tuned_%A_%a.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
# Array of 3 independent tasks, one regularisation config each, so the 30-minute
# limit applies per config rather than to all three in sequence. They queue
# independently and run in parallel when the partition has room.
#SBATCH --array=0-2
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=00:30:00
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
# Regularisation sweep for the mean-pooling STS model.
#
# The unregularised run (job 15499183) peaked at dev 0.681 on epoch 2 and then
# fell to 0.540 by epoch 10 while train climbed to 0.943. Three causes, all now
# addressable from the command line:
#
#   * --hidden_dropout_prob never reached BERT's transformer blocks; they ran at
#     the pretrained default of 0.1. --bert_dropout now overrides that directly.
#   * AdamW received no weight_decay, so it was plain Adam. --weight_decay now
#     wires it through.
#   * 110M parameters were trained on 5,719 pairs. --freeze_bert_layers freezes
#     the embeddings plus the lowest N blocks; the layer-wise study showed layers
#     1-3 barely move under STS finetuning anyway.
#
# Epochs are capped at 6 with --patience 3 to fit the 30-minute limit alongside
# the centering pass. The unregularised run peaked at epoch 2 and early stopping
# replayed against its dev curve (.669 .681 .659 .659 .623 ...) ends at epoch 5,
# so 6 is enough headroom for a peak that regularisation delays by a couple of
# epochs. If a config is still improving at epoch 6, rerun that one alone with a
# higher --epochs and a longer --time.
#
# Each task writes its own checkpoint and prediction files. Nothing from the
# baseline or the meanpool run is overwritten.
# ----------------------------------------------------------------------------
EPOCHS=6
# Written as 1e-05, not 1e-5: multitask_classifier.py builds the checkpoint path
# from str(args.lr), and Python formats the float as "1e-05". The centering step
# below reconstructs that path, so the two spellings have to agree.
LR=1e-05
BATCH_SIZE=32
SEED=11711

# One config per array task.
case ${SLURM_ARRAY_TASK_ID} in
    0)  # regularisation only, all layers trainable
        NAME=tunedA
        EXTRA=(--bert_dropout 0.15 --weight_decay 0.01)
        ;;
    1)  # capacity reduction -- freeze embeddings + lower half of the encoder
        NAME=tunedB
        EXTRA=(--bert_dropout 0.10 --weight_decay 0.01 --freeze_bert_layers 6)
        ;;
    2)  # both, more aggressive
        NAME=tunedC
        EXTRA=(--bert_dropout 0.20 --weight_decay 0.05 --freeze_bert_layers 3)
        ;;
    *)
        echo "ERROR: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
        exit 1
        ;;
esac

echo ""
echo "########################################"
echo "# config: $NAME"
echo "# extra args: ${EXTRA[*]}"
echo "########################################"

python -u multitask_classifier.py \
    --task sts \
    --option finetune \
    --epochs $EPOCHS \
    --patience 3 \
    --lr $LR \
    --batch_size $BATCH_SIZE \
    --use_gpu \
    --seed $SEED \
    --run_name "$NAME" \
    --sts_dev_out "predictions/bert/sts-similarity-dev-output-${NAME}.csv" \
    --sts_test_out "predictions/bert/sts-similarity-test-output-${NAME}.csv" \
    "${EXTRA[@]}"

# ----------------------------------------------------------------------------
# Post-hoc mean-centering on the resulting checkpoint. No retraining: mu is
# estimated on the STS train sentences only and subtracted before the cosine.
# The pooling grid measured this as worth about +0.012 Pearson at layer 12.
# apply_centering.py prints raw vs centered and keeps whichever is better on dev.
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
