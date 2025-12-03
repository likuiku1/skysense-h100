#!/bin/bash

# 1. 关键：把项目根目录 (包含 models 文件夹的那一层) 加入路径
# 假设你的目录结构是 SkySense/classification/run_train.sh
# 那么 $(pwd)/.. 就是 SkySense/
export PYTHONPATH=$PYTHONPATH:$(pwd)/..

export CUDA_VISIBLE_DEVICES=0
# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_USE_CUDA_DSA=1
# H100 补丁
export TORCH_DISTRIBUTED_DEBUG=INFO

CONFIG_FILE="configs/skysense_aid_huge.py"

# 使用 mmpretrain 的训练脚本
python /home/ubuntu/miniconda3/envs/sky-10/lib/python3.10/site-packages/mmpretrain/.mim/tools/train.py \
    $CONFIG_FILE \
    --cfg-options randomness.seed=$RANDOM