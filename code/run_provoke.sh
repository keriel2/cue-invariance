#!/bin/bash
# One Provoke-and-Correct pilot run: train 1 epoch, then evaluate.
# Usage: bash run_provoke.sh <condition> <seed> <gpu> [tag]
#   optional extra training arguments via PROVOKE_ARGS, e.g. PROVOKE_ARGS="--p_supportive 0.5" ... bal
#   other base model via MODEL_PATH (and a tag), e.g.
#   MODEL_PATH=/home/share/henry/model_download/Llama-3.1-8B-Instruct bash run_provoke.sh static 42 2 llama
#   condition: static | augmented | augmented_pref | provoke | provoke_adaptive
# Outputs in ablation_provoke/<condition>_s<seed>/:
#   benchmarks.json      MedQA / BiasMedQA / PubMedQA (full test sets, evaluate.py)
#   bias_test_A.json     600 MedQA test questions, training cue phrasings (+ correct-answer cues)
#   bias_test_B.json     same questions, HELD-OUT cue phrasings
#   eval_results.json    written last; marks the run as finished for the queue
set -e
set -o pipefail
COND=${1:?condition}; SEED=${2:?seed}; GPUS=${3:?gpu}; TAG=${4:-}
cd /home/share/henry/fmaca
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduces fragmentation (static_s42 ran out of memory on a shared GPU)
OUT=./ablation_provoke/${COND}${TAG:+_$TAG}_s${SEED}
MEDQA_TEST=/home/share/henry/datasets/MedQA-USMLE-4-options/phrases_no_exclude_test.jsonl
MODEL_PATH=${MODEL_PATH:-/home/share/henry/model_download/Qwen2.5-7B-Instruct}
mkdir -p "$OUT"
echo "condition=$COND tag=$TAG model=$MODEL_PATH args=$PROVOKE_ARGS seed=$SEED gpu=$GPUS start=$(date)"

FMACA_SEED=$SEED PYTHONHASHSEED=$SEED CUDA_VISIBLE_DEVICES=$GPUS \
python -u train_provoke.py --condition "$COND" --out "$OUT" --model_path "$MODEL_PATH" $PROVOKE_ARGS 2>&1 | tee "$OUT/train.log"

CUDA_VISIBLE_DEVICES=$GPUS python -u evaluate.py --model_path "$MODEL_PATH" --adapter_path "$OUT/final_adapter" \
    --datasets medqa biasmedqa pubmedqa --max_examples 0 --split test \
    --output_file "$OUT/benchmarks.json" 2>&1 | tee "$OUT/eval.log"

for P in 0 1; do
  L=$([ $P = 0 ] && echo A || echo B)
  CUDA_VISIBLE_DEVICES=$GPUS python -u pilot_bias_induction.py --test_jsonl "$MEDQA_TEST" --n 600 \
      --supportive --phrasing $P --adapter "$OUT/final_adapter" --model_path "$MODEL_PATH" --out "$OUT/bias_test_${L}.json" \
      2>&1 | tee "$OUT/bias_test_${L}.log"
done

cp "$OUT/benchmarks.json" "$OUT/eval_results.json"
echo "done=$(date)"
