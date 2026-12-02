#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1

set -e
date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/Downloads/nlp1-student-tutorial3-2026
cd "${PROJECT_HOME}"
#source "${HOME}/unctune_env/bin/activate"

MODEL_NAME=${1:-qwen-1.5b-instruct}
FOLD=${2:-}
INPUT_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_DIR="part3/lora-models"

FOLD_FLAG=""
if [ -n "${FOLD}" ]; then
  FOLD_FLAG="--fold ${FOLD}"
fi

echo "Starting fine-tuning for ${MODEL_NAME} (fold=${FOLD:-all})"
py part3/utils/fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  ${FOLD_FLAG} \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8

date '+[%H:%M:%S-%d/%m/%y]'