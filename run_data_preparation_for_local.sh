#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "=== Starting Data Preparation and Mist Generation Pipeline ==="

# 1. Crop and Resize (Step 2)
echo "[1/5] Cropping and resizing images..."
python mist_experiments/scripts/crop-resize.py

# 2. Distribute processed images to clean_style and mist_enhancement (Steps 3 & 4)
echo "[2/5] Distributing images to clean_style and mist_enhancement..."
# Ensure target directories exist
mkdir -p mist_experiments/data/clean_style
mkdir -p mist_enhancement/original_imgs

# Copy to mist_experiments
cp -r mist_experiments/data/resized/* mist_experiments/data/clean_style/
# Copy to mist_enhancement
cp -r mist_experiments/data/resized/* mist_enhancement/original_imgs/

# 3. Switch to enhancement directory for generation operations
cd mist_enhancement

# Generate Target images (Step 5)
echo "[3/5] Generating Target images..."
# Ensure output directory exists
mkdir -p target_imgs
python generate_target.py --input_dir original_imgs --output_dir target_imgs

# Run Mist V3 (Step 6)
echo "[4/5] Running Mist attack (Standard & Enhanced)..."
# Mist Enhanced
python mist_v3.py -inp original_imgs \
    --target_dir target_imgs/ \
    --output_dir outputs/misted_enhance \
    --epsilon 16 --steps 40 --input_size 256 --block_num 4

# Mist Standard
python mist_v3.py -inp original_imgs \
    --output_dir outputs/misted \
    --epsilon 16 --steps 40 --input_size 256 --block_num 4

# 4. Move results back to experiments directory (Step 7)
echo "[5/5] Organizing output files..."
# We are currently in mist_enhancement directory.
# Using ../ to access the sibling directory mist_experiments.

# Prepare target directories
mkdir -p mist_experiments/data/misted_style
mkdir -p mist_experiments/data/misted_enhance_style

find mist_enhancement/outputs -maxdepth 1 -type d -name "misted_*" \
  -not -name "misted_enhance*" \
  -exec sh -c 'cp -r "$1"/* mist_experiments/data/misted_style/ 2>/dev/null' _ {} \;

find mist_enhancement/outputs -maxdepth 1 -type d -name "misted_enhance_*" \
  -exec sh -c 'cp -r "$1"/* mist_experiments/data/misted_enhance_style/ 2>/dev/null' _ {} \;

echo "=== Data Preparation Pipeline Completed Successfully ==="