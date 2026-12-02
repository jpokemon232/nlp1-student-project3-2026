#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1

set -e
date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/Downloads/nlp1-student-tutorial3-2026
cd "${PROJECT_HOME}"
# source "${HOME}/unctune_env/bin/activate"

MODE=${1:-all}  # all | ood | paraphrase
ADAPTER_PATH="part3/lora-models"

if [ "${MODE}" = "all" ] || [ "${MODE}" = "ood" ]; then
  INPUT_OOD="part3/data/ood_set.pkl"
  OUT_OOD="part3/predictions/ood"

  #for MODEL_NAME in "qwen-0.5b-instruct" "qwen-1.5b-instruct"; do
  
  for MODEL_NAME in "qwen-1.5b-instruct"; do
    #echo "=== OOD: ${MODEL_NAME} | 0-shot & few-shot ==="
    #for INST_TYPE in "0-shot" "few-shot"; do
    #for INST_TYPE in "few-shot"; do
    #  py part3/utils/generate.py \
    #    --fold 0 --instruction_type "${INST_TYPE}" --model_name "${MODEL_NAME}" \
    #    --input_path "${INPUT_OOD}" --output_path "${OUT_OOD}" \
    #    --batch_size 8 --max_new_tokens 16
    #done
    

    echo "=== OOD: ${MODEL_NAME}-ft-lora | 0-shot ==="
    py part3/utils/generate.py \
      --fold 0 --instruction_type "0-shot" --model_name "${MODEL_NAME}-ft-lora" \
      --input_path "${INPUT_OOD}" --output_path "${OUT_OOD}" \
      --adapter_path "${ADAPTER_PATH}" \
      --batch_size 8 --max_new_tokens 16
  done
fi

if [ "${MODE}" = "all" ] || [ "${MODE}" = "paraphrase" ]; then
  PARA_PKL="part3/data/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl"
  OUT_PARA="part3/predictions/paraphrases"

  # Generate DIPPER paraphrases once if they don't exist yet
  if [ ! -f "${PARA_PKL}" ]; then
    echo "=== Generating DIPPER paraphrases (Fold 0) ==="
    py part3/utils/paraphrase.py \
      --paraphrase_model "DipperParaphraser" --fold 0 \
      --input_path "part3/data/cross_validation_sets.pkl" \
      --output_path "part3/data/paraphrases" \
      --num_samples_per_class 100 \
      --offload_folder "./hf_offload"
  fi

  for MODEL_NAME in "qwen-0.5b-instruct" "qwen-1.5b-instruct"; do
    echo "=== Paraphrases: ${MODEL_NAME} | 0-shot ==="
    py part3/utils/generate.py \
      --instruction_type "0-shot" --model_name "${MODEL_NAME}" \
      --input_path "${PARA_PKL}" --output_path "${OUT_PARA}" \
      --batch_size 8 --max_new_tokens 16

    echo "=== Paraphrases: ${MODEL_NAME}-ft-lora | 0-shot ==="
    py part3/utils/generate.py \
      --instruction_type "0-shot" --model_name "${MODEL_NAME}-ft-lora" \
      --input_path "${PARA_PKL}" --output_path "${OUT_PARA}" \
      --adapter_path "${ADAPTER_PATH}" \
      --batch_size 8 --max_new_tokens 16
  done
fi

date '+[%H:%M:%S-%d/%m/%y]'