#!/bin/bash
#SBATCH --job-name=nli_pretrain
#SBATCH --output=logs/nli_pretrain_%j.out
#SBATCH --error=logs/nli_pretrain_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=03:00:00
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
# Stage 1 of 2: NLI pretraining, bi-encoder, on the full combined SNLI +
# MultiNLI training sets (942,069 pairs after dropping the 785 no-consensus
# rows). Stage 2 is the STS-B finetune on top, which is a separate job using
# the existing multitask_classifier.py with --init_from_checkpoint.
#
# This job only touches NLI data. The STS split is not read here at all.
#
# Time budget: 942,069 / 32 = ~29,440 steps, two forward passes each since it's
# a bi-encoder. 03:00:00 rather than the ~1.5h this should actually need,
# because the residual-probe dump job was estimated at 40 min and got killed on
# wall-time, and requeueing on a busy partition costs far more than asking for
# headroom up front.
#
# Run preprocess_nli.py first if data/nli-train.csv doesn't exist yet.
# ----------------------------------------------------------------------------
if [ ! -f data/nli-train.csv ]; then
    echo "data/nli-train.csv missing, running preprocessing first"
    python -u analysis/2_Semantic_Textual_Similarity/preprocess_nli.py
fi

python -u analysis/2_Semantic_Textual_Similarity/nli_pretrain.py \
    --nli_train data/nli-train.csv \
    --nli_dev data/nli-dev.csv \
    --filepath models/nli-biencoder.pt \
    --batch_size 32 \
    --lr 2e-5 \
    --epochs 1 \
    --use_gpu

echo ""
echo "========================================"
echo "Job finished: $(date)"
ls -la models/nli-biencoder.pt 2>&1
echo "========================================"
