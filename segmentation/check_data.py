
import os
import numpy as np
from PIL import Image
from collections import Counter
from tqdm import tqdm

# 修改为你的真实路径
ann_dir = '/home/ubuntu/yh/SkySense/segmentation/data_root/iSAID_new/ann_dir/train'

print(f"正在检查目录: {ann_dir}")

# 随机检查 100 张图片，或者检查所有
files = os.listdir(ann_dir)[:5000] 

total_pixels = Counter()
files_with_other_classes = 0

for f in tqdm(files):
    if not f.endswith('.png'): continue
    
    path = os.path.join(ann_dir, f)
    # 打开图片，不转换模式，直接读像素值
    img = Image.open(path)
    data = np.array(img)
    
    # 统计这张图里有哪些像素值
    unique_values = np.unique(data)
    
    # 更新总计数
    for v in unique_values:
        total_pixels[v] += 1
        
    # 如果包含除了 0 (背景) 和 1 (假设是船) 以外的值
    if np.any((unique_values != 0) & (unique_values != 1) & (unique_values != 255)):
        files_with_other_classes += 1

print("\n=== 检查结果 ===")
print(f"扫描了 {len(files)} 张掩码图。")
print(f"发现的像素值类别 (Class IDs): {sorted(total_pixels.keys())}")
print(f"包含 '背景/船' 以外类别的图片数量: {files_with_other_classes}")

if len(total_pixels) <= 3:
    print("⚠️ 警告：你的验证集似乎真的只包含极少数类别！")
else:
    print("✅ 数据集看起来包含了多个类别，可能是之前运气不好没碰到？(不太可能)")