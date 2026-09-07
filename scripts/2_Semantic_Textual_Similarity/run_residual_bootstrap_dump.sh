#!/bin/bash
#SBATCH --job-name=residual_dump
#SBATCH --output=logs/residual_dump_%j.out
#SBATCH --error=logs/residual_dump_%j.err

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
# Re-runs the residual probe analysis for all five canonical checkpoints with
# --dump_predictions, which additionally writes per-example dev predictions to
# analysis/2_Semantic_Textual_Similarity/diag/residual_probe_preds_<tag>.npz. Those are what residual_bootstrap.py
# needs to compute paired confidence intervals on the headline non-lexical
# signal numbers -- the JSON grid alone only has scalar correlations, not
# per-example predictions, so bootstrapping isn't possible without this dump.
#
# This is only step 3/5 of run_full_analysis.sh (residualized_probe_analysis.py
# alone, not lexical_baseline/pooling_geometry/layer_analysis/linear_alignment
# too), which is why this job's time budget is well under that script's
# 02:30:00 for all five steps combined.
#
# --dump_predictions does not change the JSON outputs (residual_probe_*.json
# is byte-for-byte identical either way), so this is safe to run even though
# analysis/2_Semantic_Textual_Similarity/diag/ already has JSONs from the prior full analysis run. It just adds
# the five new .npz files alongside them. No --skip_existing here on purpose:
# that flag keys off the JSON filename, which already exists for all five
# tags, so it would skip everything and produce no dumps.
# ----------------------------------------------------------------------------
python -u analysis/2_Semantic_Textual_Similarity/residualized_probe_analysis.py \
    --checkpoints random_init pretrained part1 meanpool tunedC \
    --use_gpu \
    --dump_predictions

echo ""
echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
