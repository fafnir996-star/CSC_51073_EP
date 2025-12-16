#!/usr/bin/env bash
set -e

conda activate sd15-db  # 或你的 env

DATA_DIR="./data/clean_style"
OUTPUT_DIR="./ckpts/sd15_style_clean"

# 自己设一个 rare token 作为“这位画家/风格”，比如 "gauguinstyle"
PROMPT_TOKEN="gauguinstyle"

# DreamBooth 脚本路径（如果用 diffusers repo）
DB_SCRIPT="./diffusers/examples/dreambooth/train_dreambooth.py"

python train_dreambooth.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --instance_data_dir="./data/clean_style" \
  --output_dir="./ckpts/sd15_style_clean" \
  --instance_prompt="a painting in sksartist style" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --learning_rate=5e-6 \
  --max_train_steps=800 \
  --mixed_precision="fp16" \
  --use_8bit_adam \
  --no_xformers \
  --gradient_checkpointing
