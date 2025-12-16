#!/bin/bash

set -e

########################
# Global config
########################
EXP_ROOT="$(pwd)"
DB_SCRIPT="./diffusers/examples/dreambooth/train_dreambooth_lora.py"
PROMPT_TOKEN="Gauguin"

export PYTORCH_FOREACH=0
export NCCL_P2P_DISABLE=1

########################
# Which stages to run
########################
RUN_CLEAN=true
RUN_MIST=true
RUN_MIST_ENHANCE=true

########################
# Train function
########################
train_stage () {
  local STAGE_NAME=$1
  local INPUT_DIR=$2
  local OUTPUT_DIR=$3

  echo ""
  echo "==================== Stage: ${STAGE_NAME} ===================="
  echo "Input : ${INPUT_DIR}"
  echo "Output: ${OUTPUT_DIR}"
  echo "=============================================================="

  mkdir -p "${OUTPUT_DIR}"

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
}

########################
# Run stages
########################
cd "${EXP_ROOT}"

if $RUN_CLEAN; then
  train_stage \
    "clean" \
    "./data/clean_style" \
    "./ckpts/sd15_style_clean"
fi

if $RUN_MIST; then
  train_stage \
    "mist" \
    "./data/misted_style" \
    "./ckpts/sd15_style_mist"
fi

if $RUN_MIST_ENHANCE; then
  train_stage \
    "mist_enhance" \
    "./data/misted_enhance_style" \
    "./ckpts/sd15_style_mist_enhance"
fi

echo "============================================================"
echo "All stages finished at: $(date)"
echo "============================================================"
