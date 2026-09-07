#!/bin/bash
#SBATCH --job-name=sts_meanpool
#SBATCH --output=logs/sts_meanpool_%j.out
#SBATCH --error=logs/sts_meanpool_%j.err

# Project account
#SBATCH --account=nhr_ni_dnlpss26_g05

# Resources
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=01:00:00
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
# Protect the Part 1 baseline results.
#
# The baseline ran at the same --task/--epochs/--lr as this job, so without
# --run_name this run would write to the same checkpoint path, and without
# --sts_*_out it would write to the same two prediction files:
#
#   models/finetune-10-1e-05-sts.pt
#   predictions/bert/sts-similarity-dev-output.csv
#   predictions/bert/sts-similarity-test-output.csv
#
# test_model_multitask() gates its writes on --task, so with --task sts the
# SST/Quora/ETPC prediction files are never touched by this job.
# ----------------------------------------------------------------------------
BASELINE_DEV=predictions/bert/sts-similarity-dev-output.csv
BASELINE_TEST=predictions/bert/sts-similarity-test-output.csv
MEANPOOL_DEV=predictions/bert/sts-similarity-dev-output-meanpool.csv
MEANPOOL_TEST=predictions/bert/sts-similarity-test-output-meanpool.csv
BACKUP_DIR=predictions/bert/baseline_backup

# Snapshot the baseline predictions once, so a mistyped flag cannot lose them.
mkdir -p "$BACKUP_DIR"
for f in "$BASELINE_DEV" "$BASELINE_TEST"; do
    if [ -f "$f" ] && [ ! -f "$BACKUP_DIR/$(basename "$f")" ]; then
        cp -p "$f" "$BACKUP_DIR/"
        echo "Backed up $f -> $BACKUP_DIR/$(basename "$f")"
    fi
done

DEV_SUM_BEFORE=$(md5sum "$BASELINE_DEV" 2>/dev/null | cut -d" " -f1)
TEST_SUM_BEFORE=$(md5sum "$BASELINE_TEST" 2>/dev/null | cut -d" " -f1)

# Run STS with mean pooling
# Identical to the baseline invocation apart from --run_name and the two output
# paths, so the only thing this run changes is the sentence representation.
python multitask_classifier.py \
    --task sts \
    --option finetune \
    --epochs 10 \
    --lr 1e-5 \
    --batch_size 32 \
    --hidden_dropout_prob 0.3 \
    --use_gpu \
    --seed 11711 \
    --run_name meanpool \
    --sts_dev_out "$MEANPOOL_DEV" \
    --sts_test_out "$MEANPOOL_TEST"

echo "========================================"
echo "Baseline files after this run:"
for pair in "$BASELINE_DEV:$DEV_SUM_BEFORE" "$BASELINE_TEST:$TEST_SUM_BEFORE"; do
    f="${pair%:*}"
    before="${pair##*:}"
    after=$(md5sum "$f" 2>/dev/null | cut -d" " -f1)
    if [ "$before" = "$after" ]; then
        echo "  UNCHANGED  $f"
    else
        echo "  MODIFIED   $f  -> restore: cp -p $BACKUP_DIR/$(basename "$f") $f" >&2
    fi
done
echo ""
echo "This run wrote:"
ls -la models/finetune-10-1e-05-sts-meanpool.pt "$MEANPOOL_DEV" "$MEANPOOL_TEST" 2>&1
echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
