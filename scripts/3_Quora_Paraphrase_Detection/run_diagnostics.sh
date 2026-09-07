#!/bin/bash
#SBATCH --job-name=qqp-diag
#SBATCH -t 03:00:00
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=16G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err
#
# D1 threshold + symmetry averaging | D2 overlap x label | D3 PAWS | D4 flip rate
# Runs every checkpoint sequentially on one GPU.

set -uo pipefail
if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: submit this script from the repository root" >&2
  exit 1
fi
PY="${HOME}/.conda/envs/dnlp/bin/python"
export PATH="$(dirname "${PY}"):${PATH}"
PAWS="data/external/paws_wiki_validation.tsv"
mkdir -p analysis/3_Quora_Paraphrase_Detection/diag

declare -A CK=(
  [part1]="models/finetune-10-1e-05-qqp.pt"
  [e1a]="models/finetune-10-1e-05-qqp-cross-ri0.pt"
  [e1b]="models/finetune-3-2e-05-qqp-cross-ri0.pt"
  [e2]="models/finetune-3-2e-05-qqp-cross-ri2.pt"
  [e3]="models/finetune-4-2e-05-qqp-cross-ri0-swp.pt"
  [e7]="models/finetune-4-2e-05-qqp-cross-ri0-clo-dneg.pt"
  [e43]="models/finetune-4-2e-05-qqp-cross-ri0--clo-swp-f1.0-w1.0-bnone-s11711.pt"
  [e4]="models/finetune-4-2e-05-qqp-cross-ri0-e4-s11711.pt"
  [e5]="models/finetune-4-2e-05-qqp-cross-ri0-e5-s11711.pt"
  [e5b]="models/finetune-4-2e-05-qqp-cross-ri0-e5b-s11711.pt"
  [e5c]="models/finetune-4-2e-05-qqp-cross-ri0-e5c-s11711.pt"
  [e6]="models/finetune-4-2e-05-qqp-cross-ri0-e6-s11711.pt"
  [rd05]="models/finetune-4-2e-05-qqp-cross-ri0-rd05-s11711.pt"
  [paws10]="models/finetune-4-2e-05-qqp-cross-ri0-paws10-s11711.pt"
  [paws20]="models/finetune-4-2e-05-qqp-cross-ri0-paws20-s11711.pt"
)
DEFAULT_ORDER="part1 e1a e1b e2 e3 e4 e5 e5b e5c e6 e7 e43 rd05 paws10 paws20"
ORDER="${*:-${DEFAULT_ORDER}}"

"${PY}" -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA:',ok,torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" || exit 1

for n in ${ORDER}; do
  if [ -z "${CK[$n]+set}" ]; then
    echo "ERROR: unknown diagnostic experiment '${n}'" >&2
    exit 1
  fi
  f="${CK[$n]}"
  if [ ! -f "$f" ]; then echo "=== SKIP ${n}: missing $f ==="; continue; fi
  echo ""; echo "################ ${n} ################"
  "${PY}" -u analysis/3_Quora_Paraphrase_Detection/qqp_diagnostics.py --ckpt "$f" --paws "$PAWS" \
      --batch_size 256 --out "analysis/3_Quora_Paraphrase_Detection/diag/${n}.json"
  echo "################ ${n} exit=$? ################"
done
echo ""; echo "ALL DIAGNOSTICS DONE"
