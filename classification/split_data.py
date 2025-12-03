import os
import shutil
import random
from tqdm import tqdm

# === 配置 ===
# 你的原始数据路径
SOURCE_DIR = '/home/ubuntu/yh/SkySense/classification/data_root/AID'
# 输出路径 (会自动创建)
TARGET_DIR = '/home/ubuntu/yh/SkySense/classification/data_root/AID_split'
# 划分比例 (80% 训练, 20% 验证)
TRAIN_RATIO = 0.8

def split_dataset():
    if not os.path.exists(SOURCE_DIR):
        print(f"❌ 找不到源目录: {SOURCE_DIR}")
        return

    # 获取所有类别文件夹
    classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    classes.sort()
    
    print(f"检测到 {len(classes)} 个类别: {classes}")

    # 创建目标目录
    os.makedirs(os.path.join(TARGET_DIR, 'train'), exist_ok=True)
    os.makedirs(os.path.join(TARGET_DIR, 'val'), exist_ok=True)

    for class_name in tqdm(classes):
        class_src_path = os.path.join(SOURCE_DIR, class_name)
        
        # 获取该类下的所有图片
        images = [f for f in os.listdir(class_src_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif'))]
        random.shuffle(images) # 打乱顺序
        
        # 计算切分点
        split_idx = int(len(images) * TRAIN_RATIO)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]
        
        # 创建类别子文件夹
        os.makedirs(os.path.join(TARGET_DIR, 'train', class_name), exist_ok=True)
        os.makedirs(os.path.join(TARGET_DIR, 'val', class_name), exist_ok=True)
        
        # 复制文件 (使用 copy 而不是 move，保留原数据)
        for img in train_imgs:
            shutil.copy(os.path.join(class_src_path, img), os.path.join(TARGET_DIR, 'train', class_name, img))
            
        for img in val_imgs:
            shutil.copy(os.path.join(class_src_path, img), os.path.join(TARGET_DIR, 'val', class_name, img))

    print(f"\n✅ 数据集划分完成！")
    print(f"新数据位于: {TARGET_DIR}")
    print(f"训练集: {TARGET_DIR}/train")
    print(f"验证集: {TARGET_DIR}/val")

if __name__ == '__main__':
    split_dataset()