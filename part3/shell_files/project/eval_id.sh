#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1

set -e
date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/nlp1
cd "${PROJECT_HOME}"
# source "${HOME}/unctune_env/bin/activate"

INPUT_PATH="part3/data/cross_validation_sets.pkl"
ADAPTER_PATH="part3/lora-models"

# Update these with your best Step 1 settings if different
FRAMING="mc"
INST="standard"
K=1

for pair in "qwen-0.5b-instruct part3/predictions/qwen_0.5b" "qwen-1.5b-instruct part3/predictions/qwen_1.5b"; do
  set -- ${pair}
  MODEL_NAME=$1
  OUT_DIR=$2

  echo "=== ${MODEL_NAME} | 0-shot ==="
  python part3/utils/generate.py \
    --instruction_type "0-shot" --model_name "${MODEL_NAME}" \
    --framing "${FRAMING}" --instruction_variant "${INST}" \
    --input_path "${INPUT_PATH}" --output_path "${OUT_DIR}" \
    --batch_size 16 --max_new_tokens 16

  echo "=== ${MODEL_NAME} | few-shot (k=${K}) ==="
  python part3/utils/generate.py \
    --instruction_type "few-shot" --model_name "${MODEL_NAME}" \
    --framing "${FRAMING}" --instruction_variant "${INST}" \
    --num_examples_per_class "${K}" \
    --input_path "${INPUT_PATH}" --output_path "${OUT_DIR}" \
    --batch_size 16 --max_new_tokens 16

  echo "=== ${MODEL_NAME}-ft-lora | 0-shot ==="
  python part3/utils/generate.py \
    --instruction_type "0-shot" --model_name "${MODEL_NAME}-ft-lora" \
    --input_path "${INPUT_PATH}" --output_path "${OUT_DIR}" \
    --adapter_path "${ADAPTER_PATH}" \
    --batch_size 16 --max_new_tokens 16
done

date '+[%H:%M:%S-%d/%m/%y]'