#!/bin/bash
#SBATCH --job-name=sts_analysis
#SBATCH --output=logs/sts_analysis_%j.out
#SBATCH --error=logs/sts_analysis_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=02:30:00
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
# Full refactored STS analysis suite, all five canonical checkpoints:
# random_init, pretrained, part1 (baseline, 0.464), meanpool (0.681),
# tunedC (best, 0.736). Runs lexical baseline, pooling geometry, residualized
# probe, layer analysis, and linear alignment probe in one pass. Fails loudly
# and immediately if any requested checkpoint file is missing.
#
# --skip_existing: if this job gets killed on wall-time and you resubmit,
# each script skips any checkpoint tag whose output JSON is already in
# analysis/2_Semantic_Textual_Similarity/diag/ instead of recomputing it from scratch. Safe to always pass --
# it has no effect on a clean run where analysis/2_Semantic_Textual_Similarity/diag/ is empty.
# ----------------------------------------------------------------------------
python -u analysis/2_Semantic_Textual_Similarity/run_all_analysis.py \
    --checkpoints random_init pretrained part1 meanpool tunedC \
    --use_gpu \
    --local_files_only \
    --skip_existing

echo ""
echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
