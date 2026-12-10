#!/usr/bin/env bash
# Usage: DATASET_ROOT=/path/to/SRDF bash scripts/eval.sh
# Override CKPT, EVAL_PROTOCOL, EVAL_DIR, GPU, DEVICE, BATCH_SIZE or NUM_WORKERS.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${DATASET_ROOT:?Set DATASET_ROOT to the extracted SRDF audio directory}"
GPU=${GPU:-0}
DEVICE=${DEVICE:-auto}
CKPT=${CKPT:-checkpoints/tcse_aasist.pt}
EVAL_DIR=${EVAL_DIR:-runs/eval_$(date +%Y%m%d_%H%M%S)}
EVAL_PROTOCOL=${EVAL_PROTOCOL:-data/protocol_eval.tsv.gz}
BATCH_SIZE=${BATCH_SIZE:-64}
NUM_WORKERS=${NUM_WORKERS:-4}

CUDA_VISIBLE_DEVICES="$GPU" python -u -m src.eval_full \
  --checkpoint "$CKPT" --dataset_root "$DATASET_ROOT" \
  --protocol "$EVAL_PROTOCOL" --output_dir "$EVAL_DIR" \
  --device "$DEVICE" --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS"

python -u -m src.eval_strict \
  --scores "$EVAL_DIR/scores.tsv" --protocol "$EVAL_PROTOCOL"

echo "Evaluation finished: $EVAL_DIR/{summary.json,summary_strict.json,scores.tsv}"
