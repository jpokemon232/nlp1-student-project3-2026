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
#source "${HOME}/unctune_env/bin/activate"  # <-- verify your Snellius venv path

MODE=${1:-all}  # all | framing | sampling | few-shot
INPUT_PATH="part3/data/cross_validation_sets.pkl"

if [ "${MODE}" = "all" ] || [ "${MODE}" = "framing" ]; then
  BASE_OUT="part3/predictions/step1_framing"
  for FRAMING in "mc" "label"; do
    for INST in "minimal" "standard"; do
      for MODEL_NAME in "qwen-0.5b-instruct" "qwen-1.5b-instruct"; do
        echo "=== Framing: ${MODEL_NAME} | ${FRAMING} | ${INST} ==="
        py part3/utils/generate.py \
          --fold 0 --instruction_type "0-shot" --model_name "${MODEL_NAME}" \
          --framing "${FRAMING}" --instruction_variant "${INST}" \
          --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/${FRAMING}_${INST}" \
          --batch_size 16 --max_new_tokens 16
      done
    done
  done
fi

if [ "${MODE}" = "all" ] || [ "${MODE}" = "sampling" ]; then
  BASE_OUT="part3/predictions/sampling"
  MODEL_NAME="qwen-0.5b-instruct"

  py part3/utils/generate.py \
    --fold 0 --instruction_type "0-shot" --model_name "${MODEL_NAME}" \
    --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/greedy" \
    --batch_size 16 --max_new_tokens 16

  for T in 0.3 0.7 1.0 1.5; do
    for S in 0 1 2; do
      py part3/utils/generate.py \
        --fold 0 --instruction_type "0-shot" --model_name "${MODEL_NAME}" \
        --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/T${T}_p1.0_s${S}" \
        --do_sample --temperature "${T}" --topp 1.0 --seed "${S}" \
        --batch_size 16 --max_new_tokens 16
    done
  done

  for P in 0.5 0.8 0.95; do
    for S in 0 1 2; do
      py part3/utils/generate.py \
        --fold 0 --instruction_type "0-shot" --model_name "${MODEL_NAME}" \
        --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/T1.0_p${P}_s${S}" \
        --do_sample --temperature 1.0 --topp "${P}" --topk 0 --seed "${S}" \
        --batch_size 16 --max_new_tokens 16
    done
  done
fi

if [ "${MODE}" = "all" ] || [ "${MODE}" = "few-shot" ]; then
  BASE_OUT="part3/predictions/step1_few_shot"
  FRAMING="mc"
  INST="standard"

  for MODEL_NAME in "qwen-0.5b-instruct" "qwen-1.5b-instruct"; do
    py part3/utils/generate.py \
      --fold 0 --instruction_type "0-shot" --model_name "${MODEL_NAME}" \
      --framing "${FRAMING}" --instruction_variant "${INST}" \
      --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/k0_s0" \
      --seed 0 --batch_size 16 --max_new_tokens 16

    for K in 1 2 4; do
      BS=64
      [ "${K}" -eq 4 ] && BS=32
      py part3/utils/generate.py \
        --fold 0 --instruction_type "few-shot" --model_name "${MODEL_NAME}" \
        --framing "${FRAMING}" --instruction_variant "${INST}" \
        --num_examples_per_class "${K}" --example_order "grouped" --seed 0 \
        --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/k${K}_grouped_s0" \
        --batch_size "${BS}" --max_new_tokens 16
    done

    for K in 1 2; do
      for S in 1 2; do
        py part3/utils/generate.py \
          --fold 0 --instruction_type "few-shot" --model_name "${MODEL_NAME}" \
          --framing "${FRAMING}" --instruction_variant "${INST}" \
          --num_examples_per_class "${K}" --example_order "grouped" --seed "${S}" \
          --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/k${K}_grouped_s${S}" \
          --batch_size 16 --max_new_tokens 16
      done
    done

    for ORDER in "reversed" "interleaved" "shuffled"; do
      py part3/utils/generate.py \
        --fold 0 --instruction_type "few-shot" --model_name "${MODEL_NAME}" \
        --framing "${FRAMING}" --instruction_variant "${INST}" \
        --num_examples_per_class 2 --example_order "${ORDER}" --seed 0 \
        --input_path "${INPUT_PATH}" --output_path "${BASE_OUT}/k2_${ORDER}_s0" \
        --batch_size 16 --max_new_tokens 16
    done
  done
fi

date '+[%H:%M:%S-%d/%m/%y]'