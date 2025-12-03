_base_ = [
    '../_base_/models/upernet_swin.py', '../_base_/datasets/isaid.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_80k.py'
]

# ==================================================================
# 1. 基础环境配置
# ==================================================================
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
log_level = 'INFO'
# load_from = '/home/ubuntu/yh/SkySense/segmentation/work_dirs/upernet_swinv2_huge_patch4_window8_896x896_80k_isaid/iter_80000.pth'
# load_from = None
resume = True

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=500, max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook')
)

# ==================================================================
# 2. 训练/验证/测试 循环控制器
# ==================================================================
train_cfg = dict(type='IterBasedTrainLoop', max_iters=24000, val_interval=8000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator

# ==================================================================
# 3. 模型配置
# ==================================================================
custom_imports = dict(imports=['models.swin_transformer_v2'], allow_failed_imports=False)
checkpoint_file = 'pretrain/skysense_model_backbone_hr.pth'

model = dict(
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=255,
        size=(896, 896)),
        
    backbone=dict(
        _delete_=True,
        type='SwinTransformerV2', 
        arch='huge',
        img_size=224, 
        patch_size=4,
        in_channels=3,
        window_size=8,
        drop_rate=0.,
        drop_path_rate=0.2,
        out_indices=(0, 1, 2, 3),
        use_abs_pos_embed=False,
        interpolate_mode='bicubic',
        with_cp=False,
        frozen_stages=-1,
        norm_eval=False,
        pad_small_map=True, 
        norm_cfg=dict(type='LN'),
        stage_cfgs=dict(downsample_cfg=dict()),
        patch_cfg=dict(),
        pretrained_window_sizes=[0, 0, 0, 0],
        init_cfg=dict(type='Pretrained',
                      checkpoint=checkpoint_file,
                    #   prefix='backbone',
                      map_location='cpu')),
    
    decode_head=dict(
        in_channels=[352, 704, 1408, 2816], 
        num_classes=16,
        # 显式定义 Loss，加上 avg_non_ignore=True
        loss_decode=dict(
            type='CrossEntropyLoss', 
            use_sigmoid=False, 
            loss_weight=1.0, 
            avg_non_ignore=True  # <--- 关键修改：消除警告
        )
    ),
    auxiliary_head=dict(
        in_channels=1408, 
        num_classes=16,
        # 显式定义 Loss，加上 avg_non_ignore=True
        loss_decode=dict(
            type='CrossEntropyLoss', 
            use_sigmoid=False, 
            loss_weight=0.4, 
            avg_non_ignore=True  # <--- 关键修改：消除警告
        )
    )
)

# ==================================================================
# 4. 数据集与 Dataloader (核心修复: Resize -> RandomResize)
# ==================================================================
dataset_type = 'iSAIDDataset'
data_root = '/home/ubuntu/yh/SkySense/segmentation/data_root'
crop_size = (896, 896)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    # --- 核心修复开始 ---
    # 旧版: dict(type='Resize', scale=..., ratio_range=...)
    # 新版: Resize 不支持 ratio_range，必须用 RandomResize
    dict(
        type='RandomResize', 
        scale=(896, 896), 
        ratio_range=(0.5, 2.0), 
        keep_ratio=True
    ),
    # --- 核心修复结束 ---
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs') 
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    # 测试时不需要随机缩放，所以保持 Resize 即可
    dict(type='Resize', scale=(896, 896), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='img_dir/train', seg_map_path='ann_dir/train'),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        pipeline=test_pipeline))

test_dataloader = val_dataloader

# ==================================================================
# 5. 优化器与调度器
# ==================================================================
optim_wrapper = dict(
    # _delete_=True,
    # type='OptimWrapper',
    type='AmpOptimWrapper',
    
    # 2. 指定使用 bfloat16 (H100 专属，极其稳定)
    dtype='bfloat16',
    loss_scale=dict(enabled=False),
    accumulative_counts=8, 
    optimizer=dict(
        type='AdamW',
        lr=0.000001,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        eps=1e-5
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2)
    # clip_grad=dict(max_norm=20, norm_type=2)
    # constructor='LearningRateDecayOptimizerConstructor',
    # paramwise_cfg=dict(
    #     num_layers=24,
    #     layer_decay_rate=0.9,
    #     depths=[2, 2, 18, 2],
    #     custom_keys={
    #         'bias': dict(decay_mult=0.),
    #         'absolute_pos_embed': dict(decay_mult=0.),
    #         'relative_position_bias_table': dict(decay_mult=0.),
    #         'norm': dict(decay_mult=0.)
    #     }
    # )
)

param_scheduler = [
    # dict(
    #     type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500
    # ),
    dict(
        # type='PolyLR',
        type='ConstantLR',
        # eta_min=0.0,
        # power=1.0,
        factor=1.0,
        begin=0,
        end=80000,
        by_epoch=False,
    )
]