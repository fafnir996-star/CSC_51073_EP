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
source /home/infres/hhuang-25/miniconda3/bin/activate mist_enhancement
echo "Conda activated successfully."
python --version
python -c "print('hello from inside SLURM')"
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
mkdir -p ../mist_experiments/data/misted_style
mkdir -p ../mist_experiments/data/misted_enhance_style

# Move misted_enhance_* content
find ../mist_enhancement/outputs -maxdepth 1 -type d -name "misted_*" \
  -not -name "misted_enhance*" \
  -exec sh -c 'cp -r "$1"/* ../mist_experiments/data/misted_style/ 2>/dev/null' _ {} \;
# Move misted_* content (excluding misted_enhance to avoid overlap)
find ../mist_enhancement/outputs -maxdepth 1 -type d -name "misted_enhance_*" \
  -exec sh -c 'cp -r "$1"/* ../mist_experiments/data/misted_enhance_style/ 2>/dev/null' _ {} \;


echo "=== Data Preparation Pipeline Completed Successfully ==="
echo "============================================================"
echo "End time: $(date)"
echo "============================================================"
