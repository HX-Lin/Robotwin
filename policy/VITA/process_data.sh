#!/bin/bash
# Process RoboTwin raw data for VITA-LeWM
# Usage: bash process_data.sh <task_name> <task_config> <expert_data_num>
# Example: bash process_data.sh place_bread_basket demo_clean 50

set -e

TASK_NAME=${1:?"Usage: bash process_data.sh <task_name> <task_config> <expert_data_num>"}
TASK_CONFIG=${2:?"Usage: bash process_data.sh <task_name> <task_config> <expert_data_num>"}
EXPERT_DATA_NUM=${3:?"Usage: bash process_data.sh <task_name> <task_config> <expert_data_num>"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python process_data.py "$TASK_NAME" "$TASK_CONFIG" "$EXPERT_DATA_NUM" --img_size 224
