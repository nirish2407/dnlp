#!/bin/bash
#SBATCH --job-name=residual_fromNLI
#SBATCH --output=logs/residual_fromNLI_%j.out
#SBATCH --error=logs/residual_fromNLI_%j.err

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

# Show allocated GPU
nvidia-smi

# Load environment
source ~/.bashrc
conda activate dnlp

# Move to the repository (optional if you always submit from the repo)
cd ~/dnlp

# ----------------------------------------------------------------------------
# Extends the residual-probe / bootstrap comparison (originally pretrained vs
# tunedC, see residual_bootstrap.py's module docstring) to the new "fromNLI"
# checkpoint (fromNLI-unfrozen-warmup, registered in
# pooling_geometry_analysis.py's CHECKPOINT_REGISTRY).
#
# Step 1 only dumps fromNLI's per-example dev predictions --
# analysis/2_Semantic_Textual_Similarity/diag/residual_probe_preds_tunedC.npz already exists from the earlier
# five-checkpoint run (run_residual_bootstrap_dump.sh), so it is not
# regenerated here. --dump_predictions does not change the JSON outputs, only
# adds the .npz needed for bootstrapping.
#
# Step 2 runs the SAME paired-bootstrap machinery used for pretrained vs
# tunedC, just with tunedC as the --baseline instead of pretrained, and
# writes to its own --out/--plot_out so the earlier pretrained-vs-tunedC
# analysis/2_Semantic_Textual_Similarity/diag/residual_bootstrap.json is untouched.
# ----------------------------------------------------------------------------
python -u analysis/2_Semantic_Textual_Similarity/residualized_probe_analysis.py \
    --checkpoints fromNLI \
    --use_gpu \
    --dump_predictions

echo ""
echo "=== paired bootstrap: fromNLI vs tunedC ==="
python -u analysis/2_Semantic_Textual_Similarity/residual_bootstrap.py \
    --tags tunedC fromNLI \
    --baseline tunedC \
    --metrics residual cos_lexical \
    --layer 12 \
    --pooling mean_no_special \
    --out analysis/2_Semantic_Textual_Similarity/diag/residual_bootstrap_fromNLI_vs_tunedC.json \
    --plot_out analysis/2_Semantic_Textual_Similarity/plots/residual_bootstrap_ci_fromNLI_vs_tunedC.png

echo ""
echo "========================================"
echo "Job finished: $(date)"
cat analysis/2_Semantic_Textual_Similarity/diag/residual_bootstrap_fromNLI_vs_tunedC.json
echo "========================================"
