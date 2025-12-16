#!/usr/bin/env bash
set -e

# 假设你在项目根目录运行：bash scripts/make_mist_dataset.sh
MIST_ROOT="../mist-main"
CLEAN_DIR="./data/clean_style"   # 你的原始风格图目录
OUT_NAME="style_misted"          # 输出目录名

cd "${MIST_ROOT}"

# 这一条命令就是对整个目录做 Mist watermark
python mist_v3.py \
  -inp "${PWD}/../${CLEAN_DIR}" \
  --output_dir "${OUT_NAME}" \
  --block_num 4 \
  --steps 30 \
  --input_size 256

# 生成后的图会在 mist-main/outputs/dirs/style_misted_... 下面，
# 我们把它同步回项目 data/misted_style 目录
LATEST_DIR=$(ls outputs/dirs | grep "${OUT_NAME}_" | sort | tail -n 1)

mkdir -p ../data/misted_style
cp -r "outputs/dirs/${LATEST_DIR}/." ../data/misted_style/

echo "Misted dataset saved to ../data/misted_style"
