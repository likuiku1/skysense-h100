# ========================================================
# SkySense Classification Config for AID (H100 Optimized)
# ========================================================

# 1. 基础环境配置
default_scope = 'mmpretrain'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=10),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3), # 每5轮存一次
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='VisualizationHook', enable=False),
)

env_cfg = dict(
    cudnn_benchmark=False, # H100 关闭更稳
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

visualizer = dict(
    type='UniversalVisualizer',
    vis_backends=[dict(type='LocalVisBackend')]
)

# 随机种子
randomness = dict(seed=2024, deterministic=False)

# 2. 模型定义
# 引用上一级目录的 models 文件夹
custom_imports = dict(imports=['models.swin_transformer_v2'], allow_failed_imports=False)

model = dict(
    type='ImageClassifier',
    data_preprocessor=dict(
        num_classes=30, # AID 有 30 个类别
        # RGB 归一化 (使用 ImageNet 均值方差)
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True,
    ),
    
    backbone=dict(
        type='SwinTransformerV2', # 调用本地代码
        arch='huge',
        img_size=224, # 分类任务标准尺寸
        patch_size=4,
        window_size=8, # 224/32=7, 这里设8会触发pad，没问题
        drop_path_rate=0.2, # 正则化
        pad_small_map=True,
        stage_cfgs=dict(downsample_cfg=dict()), # 兼容性修复
        
        # 加载 SkySense 预训练权重 (作为初始权重)
        init_cfg=dict(
            type='Pretrained',
            # 请确认这个路径是正确的，建议用绝对路径
            checkpoint='/home/ubuntu/yh/SkySense/segmentation/pretrain/skysense_model_backbone_hr.pth',
            # prefix='backbone', 
            map_location='cpu'
        )
    ),
    
    neck=dict(type='GlobalAveragePooling'),
    
    head=dict(
        type='LinearClsHead',
        num_classes=30, # AID 30类
        in_channels=2816, # Swin-Huge 输出通道
        loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
        topk=(1, 5),
    )
)

# 3. 数据集配置
dataset_type = 'CustomDataset'
data_root = '/home/ubuntu/yh/SkySense/classification/data_root/AID_split' # 指向新生成的路径

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=224),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='ResizeEdge', scale=256, edge='short'),
    dict(type='CenterCrop', crop_size=224),
    dict(type='PackInputs'),
]

train_dataloader = dict(
    batch_size=32, # H100 显存大，分类任务可以开大 Batch
    num_workers=4,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix='train', # 自动读取 train 文件夹下的子文件夹作为类别
        pipeline=train_pipeline,
    ),
    sampler=dict(type='DefaultSampler', shuffle=True),
)

val_dataloader = dict(
    batch_size=32,
    num_workers=4,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix='val',
        pipeline=test_pipeline,
    ),
    sampler=dict(type='DefaultSampler', shuffle=False),
)
test_dataloader = val_dataloader

# 评估指标
val_evaluator = dict(type='Accuracy', topk=(1, 5))
test_evaluator = val_evaluator

# 4. 优化策略 (H100 稳定版)
train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=1)
val_cfg = dict()
test_cfg = dict()

optim_wrapper = dict(
    # 开启 BF16 混合精度，防止 H100 崩溃
    type='AmpOptimWrapper',
    dtype='bfloat16',
    loss_scale=dict(enabled=False), 
    
    # 梯度累积 (32*4 = 128 BatchSize)
    accumulative_counts=4,
    
    optimizer=dict(
        type='AdamW',
        lr=5e-5, # 初始学习率
        betas=(0.9, 0.999),
        weight_decay=0.05,
        eps=1e-5 # 增加数值稳定性
    ),
    
    # 梯度裁剪 (防止爆炸)
    clip_grad=dict(max_norm=1.0, norm_type=2)
)

# 学习率调度 (余弦退火)
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-3,
        by_epoch=True,
        begin=0,
        end=5,
        convert_to_iter_based=True
    ),
    dict(
        type='CosineAnnealingLR',
        T_max=95,
        by_epoch=True,
        begin=5,
        end=100,
        eta_min=1e-6,
        convert_to_iter_based=True
    )
]

# 自动恢复
resume = True
load_from = None