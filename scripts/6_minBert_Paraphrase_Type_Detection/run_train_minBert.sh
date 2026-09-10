#!/bin/bash
#SBATCH --job-name=train-minBert_classifier
#SBATCH -t 00:30:00                                          # estimated time # TODO: adapt to your needs
#SBATCH -p grete:shared                                      # the partition you are training on (i.e., which nodes), for nodes see sinfo -p grete:shared --format=%N,%G
#SBATCH -G A100:1                                            # take 1 GPU, see https://docs.hpc.gwdg.de/compute_partitions/gpu_partitions/index.html for more options
#SBATCH --mem-per-gpu=8G                                     # setting the right constraints for the splitted gpu partitions
#SBATCH --nodes=1                                            # total number of nodes
#SBATCH --ntasks=1                                           # total number of tasks
#SBATCH --cpus-per-task=8                                    # number cores per task
#SBATCH --mail-type=all                                      # send mail when job begins and ends
#SBATCH --mail-user=TODO@stud.uni-goettingen.de   
#SBATCH --output=./slurm_files/slurm-%x-%j.out               # where to write output, %x give job name, %j names job id
#SBATCH --error=./slurm_files/slurm-%x-%j.err                # where to write slurm error

source activate dnlp

# Printing out some info.
echo "Submitting job with sbatch from directory: ${SLURM_SUBMIT_DIR}"
echo "Home directory: ${HOME}"
echo "Working directory: $PWD"
echo "Current node: ${SLURM_NODELIST}"

# For debugging purposes.
python --version
python -m torch.utils.collect_env 2> /dev/null

#! /bin/bash
source ~/.bashrc
conda activate dnlp
echo "=========================================="
echo "Job started: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

python -u multitask_classifier.py --use_gpu --local_files_only --option finetune --task etpc --etpc_bert_lr 7.57896293698948e-07 --etpc_head_lr 0.0006640278704435548 --etpc_focal_gamma 2.5 --hidden_dropout_prob 0.2759647865808359 --weight_decay 0.00018400969584395042 --warmup_steps 15 --batch_size 4 --paraphrase_type_mode cross --seed 11711

echo "=========================================="
echo "Job finished: $(date)"
echo "=========================================="