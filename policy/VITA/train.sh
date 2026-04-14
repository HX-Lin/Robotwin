#!/bin/bash
# Process data and train VITA-LeWM on RoboTwin
# Usage: bash train.sh <task_name> <task_config> <expert_data_num> [extra args...]
# Examples:
#   bash train.sh place_bread_basket demo_clean 50
#   bash train.sh place_bread_basket demo_clean 50 --use_sigreg --use_lewm_vit --use_ar_predictor

set -e

TASK_NAME=${1:?"Usage: bash train.sh <task_name> <task_config> <expert_data_num>"}
TASK_CONFIG=${2:?"Usage: bash train.sh <task_name> <task_config> <expert_data_num>"}
EXPERT_DATA_NUM=${3:?"Usage: bash train.sh <task_name> <task_config> <expert_data_num>"}
shift 3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Step 1: Process data ==="
python process_data.py "$TASK_NAME" "$TASK_CONFIG" "$EXPERT_DATA_NUM" --img_size 224

echo "=== Step 2: Train ==="
python train.py \
    --task_name "$TASK_NAME" \
    --task_config "$TASK_CONFIG" \
    --expert_data_num "$EXPERT_DATA_NUM" \
    "$@"

echo "=== Done ==="
