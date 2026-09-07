#!/bin/bash
#SBATCH --job-name=align_baseline
#SBATCH --output=logs/align_baseline_%j.out
#SBATCH --error=logs/align_baseline_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=00:30:00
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
# Linear alignment probe against the real 0.4636 baseline checkpoint
# (models/finetune-10-1e-05-sts.pt, 10 epochs, pooler_output). Verified locally:
# this checkpoint's own pooler_output readout gives dev pearson 0.4636, matching
# predictions/bert/sts-similarity-dev-output.csv exactly -- it is also the exact
# checkpoint every OTHER analysis script in this project defaults to
# (layer_analysis.py, pooling_geometry_analysis.py, lexical_baseline_check.py,
# residualized_probe_analysis.py all default --checkpoint to this same path), so
# this is the first time the alignment probe has been run against the same
# checkpoint the rest of the project's "finetuned" results describe -- every
# existing linear_alignment_*.json before this was --pretrained_only or
# --random_init.
#
# Two bugs fixed before this run:
#   1. main() used to silently switch identity_init off whenever --rank was set,
#      so a rank sweep confounded rank with initialization. It now raises instead
#      of silently overriding -- pass --no-identity_init explicitly for low rank.
#   2. If early stopping never improves on the starting W, aligned_cosine_* now
#      prints an explicit warning rather than silently matching raw_cosine_* (this
#      is what happened for the random-init-BERT run: W never left the identity).
#
# This run's tag is "finetuned" (neither --pretrained_only nor --random_init),
# so attach_reference_numbers() pulls plain_probe_spearman / residual_probe_spearman
# / lexical_floor_spearman from analysis/2_Semantic_Textual_Similarity/diag/residual_probe_finetuned.json -- which was
# ALSO computed against this exact checkpoint, so those copied fields are now
# correctly matched for the first time (no mismatch caveat needed here anymore).
# ----------------------------------------------------------------------------

CKPT=models/finetune-10-1e-05-sts.pt
if [ ! -f "$CKPT" ]; then
    echo "ERROR: $CKPT not found on this cluster. Check the path before proceeding." >&2
    exit 1
fi

# Full rank, identity init (default) -- the primary result: how much does a
# linear map improve raw cosine at layer 12 CLS for the REAL baseline model.
python -u analysis/2_Semantic_Textual_Similarity/linear_alignment_probe.py \
    --checkpoint "$CKPT" \
    --use_gpu \
    --layer 12 --pooling cls

# Rank sweep, all points at the SAME (random) init, so it is now a fair
# comparison of capacity alone -- this is the fix for bug #1.
for RANK in 64 128 256; do
    echo ""
    echo "=== rank $RANK (random init) ==="
    python -u analysis/2_Semantic_Textual_Similarity/linear_alignment_probe.py \
        --checkpoint "$CKPT" \
        --use_gpu \
        --layer 12 --pooling cls \
        --rank $RANK --no-identity_init
done

# The missing full-rank / random-init point, so the rank sweep has a rank=None
# entry at the SAME init method as the three above -- completes the fair sweep.
echo ""
echo "=== full rank (random init) -- completes the fair sweep ==="
python -u analysis/2_Semantic_Textual_Similarity/linear_alignment_probe.py \
    --checkpoint "$CKPT" \
    --use_gpu \
    --layer 12 --pooling cls \
    --no-identity_init

echo ""
echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
