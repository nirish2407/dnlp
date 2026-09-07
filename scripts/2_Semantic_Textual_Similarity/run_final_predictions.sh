#!/bin/bash
#SBATCH --job-name=final_preds
#SBATCH --output=logs/final_preds_%j.out
#SBATCH --error=logs/final_preds_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
# Inference only over 5,719 train + 1,430 dev + 1,430 test sentences.
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=00:20:00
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
# REGENERATES THE SUBMITTED STS PREDICTIONS. This is the step that unblocks
# submission.
#
# The files currently at the canonical paths predate every tuned checkpoint,
# so the predictions in the repo do not come from our best model. Worse,
# prepare_submit.py walks predictions/ and bundles EVERY file it finds, so
# leaving per-experiment variants lying around both bloats the submission and
# makes it ambiguous which model was actually submitted. The cleanup step
# below removes the variants and leaves exactly the canonical pair.
#
# Why apply_centering.py rather than multitask_classifier.py: the latter's
# __main__ always calls train_multitask() before test_model(), so there is no
# way to regenerate predictions from an existing checkpoint without retraining
# it. apply_centering.py takes --checkpoint directly.
#
# It reproduces this checkpoint's readout faithfully. It re-pools with
# masked_mean_pool, which matches the checkpoint's saved pooling ("mean") and
# its readout_layer (None, i.e. the last layer). The proof is that its raw dev
# Pearson, 0.7432, is identical to what the training loop reported.
#
# It also decides raw vs centered on DEV and applies the same choice to test,
# with mu estimated on TRAIN sentences only. For this checkpoint centering
# hurts (-0.0087 Pearson), so it will write RAW predictions. That is the
# correct behaviour, not a failure.
# ----------------------------------------------------------------------------
BEST_CKPT="models/finetune-4-5e-06-sts-fromNLI-unfrozen-warmup.pt"

if [ ! -f "$BEST_CKPT" ]; then
    echo "ERROR: $BEST_CKPT not found. Nothing to generate." >&2
    exit 1
fi

python -u analysis/2_Semantic_Textual_Similarity/apply_centering.py \
    --checkpoint "$BEST_CKPT" \
    --use_gpu \
    --sts_dev_out predictions/bert/sts-similarity-dev-output.csv \
    --sts_test_out predictions/bert/sts-similarity-test-output.csv \
    --results_out analysis/2_Semantic_Textual_Similarity/diag/final_submitted_model.json

# Clear per-experiment STS prediction variants so prepare_submit.py cannot
# bundle them. Deliberately AFTER generation: if the step above fails, the
# variants are still on disk rather than deleted with no replacement written.
# The glob requires a '-' after "output", so the canonical
# sts-similarity-dev-output.csv and sts-similarity-test-output.csv are not
# matched. Only STS files are touched; SST, QQP and ETPC are left alone.
if [ -s predictions/bert/sts-similarity-test-output.csv ]; then
    echo ""
    echo "Removing per-experiment STS prediction variants:"
    find predictions/bert -maxdepth 1 -name 'sts-similarity-*-output-*.csv' -print -delete
else
    echo "WARNING: canonical predictions missing or empty, keeping variants" >&2
    exit 1
fi

echo ""
echo "=== submitted STS prediction files ==="
ls -la predictions/bert/sts-similarity-*.csv
echo ""
echo "line counts (expect 1431 each: 1 header + 1430 rows)"
wc -l predictions/bert/sts-similarity-dev-output.csv predictions/bert/sts-similarity-test-output.csv

echo ""
echo "========================================"
echo "Job finished: $(date)"
cat analysis/2_Semantic_Textual_Similarity/diag/final_submitted_model.json
echo "========================================"
