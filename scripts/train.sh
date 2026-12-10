#!/usr/bin/env bash
# Usage: DATASET_ROOT=/path/to/SRDF GPU=0 bash scripts/train.sh [extra train arguments]
set -euo pipefail
cd "$(dirname "$0")/.."

: "${DATASET_ROOT:?Set DATASET_ROOT to the extracted SRDF audio directory}"
GPU=${GPU:-0}
OUT_DIR=${OUT_DIR:-runs/tcse_aasist_$(date +%Y%m%d_%H%M%S)}
TRAIN_PROTOCOL=${TRAIN_PROTOCOL:-data/protocol_train.tsv.gz}
DEV_PROTOCOL=${DEV_PROTOCOL:-data/protocol_dev.tsv.gz}

CUDA_VISIBLE_DEVICES="$GPU" python -u -m src.train \
  --config configs/tcse_aasist.json \
  --dataset_root "$DATASET_ROOT" \
  --train_protocol "$TRAIN_PROTOCOL" \
  --dev_protocol "$DEV_PROTOCOL" \
  --output_dir "$OUT_DIR" "$@"

echo "Training finished: $OUT_DIR/best.pt"
