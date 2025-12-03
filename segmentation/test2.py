import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import random

# === 配置 ===
TARGET_DIR = '/home/ubuntu/yh/SkySense/segmentation/data_root/ann_dir/train'
# 我们专门找之前验证过包含丰富类别的源图 P0030
TARGET_SOURCE_ID = 'P0000' 

# 类别映射
CLASSES = {
    0: 'Background', 1: 'Ship', 2: 'Store_tank', 3: 'Baseball_diamond',
    4: 'Tennis_court', 5: 'Basketball_court', 6: 'Ground_Track_Field',
    7: 'Bridge', 8: 'Large_Vehicle', 9: 'Small_Vehicle', 10: 'Helicopter',
    11: 'Swimming_pool', 12: 'Roundabout', 13: 'Soccer_ball_field',
    14: 'plane', 15: 'Harbor'
}

def verify_specific_data():
    if not os.path.exists(TARGET_DIR):
        print(f"❌ 路径不存在: {TARGET_DIR}")
        return

    print(f"📂 正在扫描目录: {TARGET_DIR}")
    
    # 1. 获取所有 png 文件
    all_files = [f for f in os.listdir(TARGET_DIR) if f.endswith('.png')]
    print(f"✅ 总共找到 {len(all_files)} 张切片。")

    # 2. 筛选属于 P0030 的切片
    target_files = [f for f in all_files if f.startswith(TARGET_SOURCE_ID)]
    
    if not target_files:
        print(f"⚠️ 还没生成到 {TARGET_SOURCE_ID}。")
        print("🔄 尝试改为【随机抽查】全库 2000 张...")
        random.shuffle(all_files)
        check_list = all_files[:2000]
    else:
        print(f"🎯 找到了 {len(target_files)} 张属于 {TARGET_SOURCE_ID} 的切片！开始检查它们...")
        check_list = target_files

    found_rich_data = False

    for f in tqdm(check_list):
        file_path = os.path.join(TARGET_DIR, f)
        try:
            # 读取
            img = Image.open(file_path)
            data = np.array(img)
            unique_ids = np.unique(data)

            # 如果只包含 0 (背景)，跳过
            if len(unique_ids) == 1 and unique_ids[0] == 0:
                continue
            
            # 如果只包含 0 和 1 (背景+船)，跳过 (我们想看点别的)
            if np.all(unique_ids <= 1):
                continue

            # === 发现丰富数据 ===
            print(f"\n🎉 成功！在文件 {f} 中发现多类别！")
            print(f"🔢 像素值: {unique_ids}")
            class_names = [f"{uid}:{CLASSES.get(uid, 'Unknown')}" for uid in unique_ids]
            print(f"🏷️ 对应类别: {class_names}")
            
            found_rich_data = True
            break # 找到一个就行了

        except Exception as e:
            continue

    if not found_rich_data:
        if target_files:
             print(f"\n⚠️ 在 {TARGET_SOURCE_ID} 的切片里也没找到丰富类别？这不科学，请检查之前 check_raw_color 的结果。")
        else:
             print("\n⏳ 随机抽查也没找到，可能脚本目前还在处理前几十张全是船的图。建议耐心等待脚本跑完。")

if __name__ == '__main__':
    verify_specific_data()