#!/bin/bash
#SBATCH --job-name=train_cv
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=3090,P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

set +u
set -eo pipefail

echo "============================================================"
echo "SLURM JOB: $SLURM_JOB_NAME (ID: $SLURM_JOB_ID)"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "============================================================"

# Use conda environment
# Do NOT load conda.sh — activate via binary!
source /home/infres/hhuang-25/miniconda3/bin/activate dreambooth-test-pack
echo "Conda activated successfully."
python --version

##############standard setup above this line##############

python scripts/inference_ensemble.py

##############standard setup after this line##############
echo "============================================================"
echo "End time: $(date)"
echo "============================================================"
