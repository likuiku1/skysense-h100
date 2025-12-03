import os
import sys
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules

# 1. 【关键】将上级目录加入环境变量，确保能找到 models 文件夹
#    这相当于我们在 shell 脚本里写的 export PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir) # 获取 SkySense 目录
sys.path.append(project_root)

def main():
    # 2. 指定你的配置文件路径
    config_path = 'configs/swin_transformer_v2/upernet_swinv2_huge_patch4_window8_896x896_80k_isaid.py'
    
    # 3. 读取配置
    cfg = Config.fromfile(config_path)

    # 4. 【调试专用修改】
    # 修改工作目录，防止覆盖正常训练的日志
    cfg.work_dir = './work_dirs/debug_run'
    # 强制使用单卡 (GPU 0)
    cfg.gpu_ids = [0]
    # 减少 DataLoader 线程数，防止调试时多进程卡死
    if hasattr(cfg, 'train_dataloader'):
        cfg.train_dataloader.num_workers = 0
    if hasattr(cfg, 'val_dataloader'):
        cfg.val_dataloader.num_workers = 0

    # 5. 注册 MMSegmentation 的所有组件
    register_all_modules(init_default_scope=True)

    # 6. 构建 Runner
    print(f"Debug: 开始构建 Runner，加载配置: {config_path}")
    runner = Runner.from_cfg(cfg)

    # 7. 启动训练
    print("Debug: 开始训练循环...")
    runner.train()

if __name__ == '__main__':
    main()