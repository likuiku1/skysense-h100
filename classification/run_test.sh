# 假设你现在的 checkpoint 是 epoch_5.pth
export PYTHONPATH=$PYTHONPATH:$(pwd)/..

CHECKPOINT="work_dirs/skysense_aid_huge/epoch_10.pth"
CONFIG="/home/ubuntu/yh/SkySense/classification/configs/skysense_aid_huge.py"

# 创建一个目录放结果
mkdir -p work_dirs/cls_vis_result

python /home/ubuntu/miniconda3/envs/sky-10/lib/python3.10/site-packages/mmpretrain/.mim/tools/test.py \
    $CONFIG \
    $CHECKPOINT \
    --show-dir work_dirs/cls_vis_result