#!/bin/bash
#SBATCH --job-name=dnlp-gpu-check
#SBATCH --time=00:02:00
#SBATCH --partition=grete:shared
#SBATCH --gpus=A100:1
#SBATCH --mem-per-gpu=8G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err

set -uo pipefail

if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: submit this script from the repository root" >&2
  exit 1
fi

PY="${HOME}/.conda/envs/dnlp/bin/python"
if [ ! -x "${PY}" ]; then
  echo "ERROR: interpreter not found at ${PY}; run setup_gwdg.sh first" >&2
  exit 1
fi

"${PY}" --version
"${PY}" - <<'PY'
import sys
import torch

available = torch.cuda.is_available()
print("CUDA available:", available)
print("GPU count:", torch.cuda.device_count())
if available:
    print("GPU 0:", torch.cuda.get_device_name(0))
    tensor = torch.ones(4, device="cuda")
    print("CUDA tensor check:", float(tensor.sum()) == 4.0)
sys.exit(0 if available else 1)
PY
