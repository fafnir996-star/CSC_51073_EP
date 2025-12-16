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

# Do NOT load conda.sh — activate via binary!
#source /home/infres/${user_name}/miniconda3/bin/activate deep_learning_env
#source /home/infres/hhuang-25/miniconda3/bin/activate mist-linux
source /home/infres/hhuang-25/miniconda3/bin/activate mist_enhancement

echo "Conda activated successfully."

python --version
python -c "print('hello from inside SLURM')"

# TOOD: test hyperparameter optimization with optuna
#python cv_algorithm.py
#python mist_v3.py -img test/sample.png  --output_name misted_sample_v1 --block_num 4  --steps 30  --input_size 256
# TODO: test original v1版本的 hyperparameter optimization with optuna
#python my_mist_v3.py -img test/sample.png  --output_name misted_sample_v1 --block_num 4  --steps 30  --input_size 256
# TODO: test mist v2版本的 hyperparameter optimization with optuna
#python my_mist_v3.py -img test/sample.png  --output_name misted_sample_v1 --block_num 4  --steps 30  --input_size 256
# TODO: target_enhance and original_target
python mist_v3.py -inp original_imgs --target_dir target_imgs/ --output_dir outputs/misted_enhance --epsilon 16 --steps 40 --input_size 256 --block_num 4
python mist_v3.py -inp original_imgs --output_dir outputs/misted --epsilon 16 --steps 40 --input_size 256 --block_num 4


echo "============================================================"
echo "End time: $(date)"
echo "============================================================"
