#!/bin/bash
#SBATCH --job-name=train_cv
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=audible,3090,P100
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
source /home/infres/hhuang-25/miniconda3/bin/activate mist-linux

echo "Conda activated successfully."

python --version
python -c "print('hello from inside SLURM')"
##############standard setup above this line##############
# Save current directory (experiment_mist/)
EXP_ROOT="$(pwd)"
echo "Experiment root directory: ${EXP_ROOT}"

# Mist directory
MIST_ROOT="${EXP_ROOT}/../mist-main"
echo "Mist directory: ${MIST_ROOT}"

# Input and output directories
INPUT_DIR="${EXP_ROOT}/data/clean_style"
OUTPUT_NAME="style_misted"
TARGET_DIR="${EXP_ROOT}/data/misted_style"
TARGET_ENHANCE_DIR="${EXP_ROOT}/data/misted_enhance_style"


echo "Input directory: ${INPUT_DIR}"
echo "Target directory: ${TARGET_DIR}"
echo "Target directory: ${TARGET_DIR}"

# Switch to Mist directory
cd "${MIST_ROOT}" || exit 1

# Run processing - only required arguments, others use default values
echo "Running mist_v3.py..."
python mist_v3.py \
  -inp "${INPUT_DIR}" \
  --output_dir "${OUTPUT_NAME}" \
  --block_num 4 \
  --steps 30 \
  --input_size 256
  # TODO: Should we increase the scale?????


# Search for output directory - using fuzzy matching
echo "Searching for output directory..."
if [ -d "outputs/dirs" ]; then
    # Find directories starting with OUTPUT_NAME
    LATEST_DIR=$(ls -t outputs/dirs | grep "^${OUTPUT_NAME}_" | head -n 1)

    if [ -n "${LATEST_DIR}" ] && [ -d "outputs/dirs/${LATEST_DIR}" ]; then
        echo "Found output directory: ${LATEST_DIR}"

        # Create target directory
        mkdir -p "${TARGET_DIR}"

        # Copy files
        echo "Copying files to: ${TARGET_DIR}"
        cp -r "outputs/dirs/${LATEST_DIR}/." "${TARGET_DIR}/"

        # Count number of files
        SRC_COUNT=$(find "outputs/dirs/${LATEST_DIR}" -type f | wc -l)
        DST_COUNT=$(find "${TARGET_DIR}" -type f | wc -l)

        echo "Copy completed!"
        echo "Source file count: ${SRC_COUNT}"
        echo "Target file count: ${DST_COUNT}"

        # Show file list
        echo "Output file examples:"
        ls "${TARGET_DIR}" | head -10
    else
        echo "Error: Output directory not found"
        echo "Existing directories:"
        ls outputs/dirs/ 2>/dev/null || echo "outputs/dirs does not exist"
        exit 1
    fi
else
    echo "Error: outputs/dirs directory does not exist"
    echo "Possible reasons:"
    echo "1. mist_v3.py execution failed"
    echo "2. Output directory structure is different"
    exit 1
fi

# Return to original directory
cd "${EXP_ROOT}"
echo "=== Processing completed ==="
echo "Output files are located in: ${TARGET_DIR}"


##############standard setup after this line##############
echo "============================================================"
echo "End time: $(date)"
echo "============================================================"
