# 设置路径
export PYTHONPATH=$PYTHONPATH:$(pwd)/..
export CUDA_VISIBLE_DEVICES=0

# 配置文件路径
CONFIG_FILE="configs/swin_transformer_v2/upernet_swinv2_huge_patch4_window8_896x896_80k_isaid.py"

# 权重文件路径 (示例，请替换为你真实的路径)
CHECKPOINT_FILE="work_dirs/upernet_swinv2_huge_patch4_window8_896x896_80k_isaid/iter_36500.pth"

# 启动测试
# --work-dir 指定测试日志保存的位置，避免搅乱训练日志
python /home/ubuntu/miniconda3/envs/sky-10/lib/python3.10/site-packages/mmseg/.mim/tools/test.py \
    $CONFIG_FILE \
    $CHECKPOINT_FILE \
    --work-dir work_dirs/manual_test