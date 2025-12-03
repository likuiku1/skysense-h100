#!/bin/bash

# 1. 设置路径
export PYTHONPATH=$PYTHONPATH:$(pwd)/..

# 2. 显式指定使用第 0 号显卡
export CUDA_VISIBLE_DEVICES=0

# export NVIDIA_TF32_OVERRIDE=0 

# 2. 强制同步执行，虽然慢一点点，但如果报错能看到具体在哪一行
export CUDA_LAUNCH_BLOCKING=1
export TORCH_DISTRIBUTED_DEBUG=INFO

export TORCH_USE_CUDA_DSA=1

# 3. 指定配置文件
CONFIG_FILE="configs/swin_transformer_v2/upernet_swinv2_huge_patch4_window8_896x896_80k_isaid.py"

# 4. 【核心修改】
# 不再使用 mim train --launcher pytorch
# 而是直接运行 train.py 脚本
# 这样会以 "非分布式 (Non-Distributed)" 模式运行，彻底规避 NCCL 报错
python /home/ubuntu/miniconda3/envs/sky-10/lib/python3.10/site-packages/mmseg/.mim/tools/train.py \
    $CONFIG_FILE \
    --cfg-options randomness.seed=$RANDOM \
    --resume