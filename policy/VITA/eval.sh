#!/bin/bash
# VITA-LeWM Evaluation on RoboTwin
# Usage: bash eval.sh <task_name> <task_config> <ckpt_setting> <seed> <gpu_id>
# Example: bash eval.sh place_bread_basket demo_clean best 0 0

policy_name=VITA
task_name=${1:?"Usage: bash eval.sh <task_name> <task_config> <ckpt_setting> <seed> <gpu_id>"}
task_config=${2:?"Missing task_config"}
ckpt_setting=${3:?"Missing ckpt_setting (e.g. best, final, step_0100000)"}
seed=${4:-0}
gpu_id=${5:-0}

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPT_PATH="${SCRIPT_DIR}/outputs/${task_name}/${task_config}/checkpoints/${ckpt_setting}.pt"

echo "Checkpoint: ${CKPT_PATH}"

cd ../..

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config policy/$policy_name/deploy_policy.yml \
    --overrides \
    --task_name ${task_name} \
    --task_config ${task_config} \
    --ckpt_setting ${ckpt_setting} \
    --checkpoint_path ${CKPT_PATH} \
    --seed ${seed}
