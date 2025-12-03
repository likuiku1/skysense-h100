import torch
# 注意这里可能需要根据之前的修改调整 import 路径
from models.swin_transformer_v2 import SwinTransformerV2 

# 1. 实例化模型 (加上 pad_small_map=True)
model = SwinTransformerV2(arch='huge', img_size=224, pad_small_map=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# 2. 加载权重文件
ckpt_path = 'skysense_model_backbone_hr.pth'
checkpoint = torch.load(ckpt_path, map_location='cpu')

# --- 调试代码：看看权重文件里到底长什么样 ---
print(f"权重文件类型: {type(checkpoint)}")
if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
    # 很多 checkpoint 会把权重包在 'state_dict' 键里
    print("发现 'state_dict' 键，正在提取...")
    checkpoint = checkpoint['state_dict']

first_key = list(checkpoint.keys())[0]
print(f"权重里的第一个 Key 是: {first_key}")

# --- 智能修正 Keys ---
new_ckpt = {}
for k, v in checkpoint.items():
    # 如果权重里有 backbone. 前缀，去掉它
    if k.startswith('backbone.'):
        new_key = k.replace('backbone.', '')
    else:
        # 如果没有前缀，就直接用
        new_key = k
    new_ckpt[new_key] = v

# 3. 加载权重
msg = model.load_state_dict(new_ckpt, strict=False)

# 4. 打印加载结果
print("\n--- 加载报告 ---")
print(f"Missing keys (丢失): {len(msg.missing_keys)} 个")
if len(msg.missing_keys) > 0:
    print(f"示例: {msg.missing_keys[:3]} ...")
    
print(f"Unexpected keys (多余): {len(msg.unexpected_keys)} 个")

# 5. 测试推理
dummy_input = torch.randn(1, 3, 224, 224).to(device)
try:
    outs = model(dummy_input)
    print("\n✅ 模型前向传播成功！")
    for i, o in enumerate(outs):
        print(f"Output {i} shape: {o.shape}")
except Exception as e:
    print(f"\n❌ 推理失败: {e}")