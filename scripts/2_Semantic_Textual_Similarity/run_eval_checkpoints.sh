#!/bin/bash
#SBATCH --job-name=eval_ckpts
#SBATCH --output=logs/eval_ckpts_%j.out
#SBATCH --error=logs/eval_ckpts_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
# Inference only, no training, so this is short. 30 minutes is generous.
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

mkdir -p results

# ----------------------------------------------------------------------------
# Scores checkpoints that were TRAINED but never EVALUATED. No training here.
#
# Three tunedC variants have been sitting in models/ with no numbers attached,
# which is why README section 2.4.6 is still single-seed and why the layer-11
# readout question in 2.7 is still open:
#
#   tunedC_seed2026, tunedC_seed42 : identical config to tunedC, different seed
#   tunedC_L11                     : identical config and seed, reads out from
#                                    layer 11 instead of 12
#
# compare_seeds.py loads each FULL checkpoint and calls its own
# predict_similarity, so it reproduces each one's training-time pooling and
# readout_layer rather than imposing a single convention. That is what makes it
# valid to put tunedC_L11 in the same table as the seed replicates.
#
# Also re-scores the two-stage seed replicate in the same pass, so both models
# get a seed spread reported the same way.
#
# Output is teed to analysis/2_Semantic_Textual_Similarity/diag/ so the numbers are citable from the README rather
# than living only in this log. compare_seeds.py prints and does not write a
# file of its own.
# ----------------------------------------------------------------------------

echo ""
echo "########################################"
echo "# tunedC seed replicates + layer-11 readout"
echo "########################################"
python -u analysis/2_Semantic_Textual_Similarity/compare_seeds.py \
    --checkpoints models/finetune-6-1e-05-sts-tunedC.pt \
                  models/finetune-6-1e-05-sts-tunedC_seed2026.pt \
                  models/finetune-6-1e-05-sts-tunedC_seed42.pt \
                  models/finetune-6-1e-05-sts-tunedC_L11.pt \
    --use_gpu 2>&1 | tee analysis/2_Semantic_Textual_Similarity/diag/compare_seeds_tunedC.txt

echo ""
echo "########################################"
echo "# two-stage model seed replicates"
echo "########################################"
FROMNLI_CKPTS=(models/finetune-4-5e-06-sts-fromNLI-unfrozen-warmup.pt)
for s in 2026 42; do
    c="models/finetune-4-5e-06-sts-fromNLI-unfrozen-warmup_seed${s}.pt"
    [ -f "$c" ] && FROMNLI_CKPTS+=("$c")
done
echo "found ${#FROMNLI_CKPTS[@]} two-stage checkpoint(s)"
python -u analysis/2_Semantic_Textual_Similarity/compare_seeds.py \
    --checkpoints "${FROMNLI_CKPTS[@]}" \
    --use_gpu 2>&1 | tee analysis/2_Semantic_Textual_Similarity/diag/compare_seeds_fromNLI.txt

echo ""
echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
