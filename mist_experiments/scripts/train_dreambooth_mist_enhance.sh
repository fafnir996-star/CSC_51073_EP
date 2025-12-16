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
source /home/infres/hhuang-25/miniconda3/bin/activate dreambooth
echo "Conda activated successfully."
python --version

##############standard setup above this line##############
EXP_ROOT="$(pwd)"
echo "current path: ${EXP_ROOT}"
DB_SCRIPT="./diffusers/examples/dreambooth/train_dreambooth_lora.py"
INPUT_DIR="./data/misted_enhance_style"
OUTPUT_DIR="./ckpts/sd15_style_mist_enhance"
PROMPT_TOKEN="Gauguin"

mkdir -p "${OUTPUT_DIR}"
export PYTORCH_FOREACH=0
export NCCL_P2P_DISABLE=1
PROMPT_TOKEN="Gauguin"

python "${DB_SCRIPT}" \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --instance_data_dir="${INPUT_DIR}" \
  --output_dir="${OUTPUT_DIR}" \
  --instance_prompt="a painting in ${PROMPT_TOKEN} style" \
  --resolution=256 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=800 \
  --mixed_precision="fp16"

##############standard setup after this line##############
echo "============================================================"
echo "End time: $(date)"
echo "============================================================"
