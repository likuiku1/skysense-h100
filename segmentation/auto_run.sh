#!/bin/bash

echo "====================================================="
echo "🔥 启动“不死鸟”守护模式：训练崩溃将自动重启"
echo "====================================================="

# 无限循环
while true; do
    # 1. 记录开始时间
    echo "[$(date)] 正在启动训练脚本..."
    
    # 2. 运行你原本的训练脚本
    # 注意：这里调用的是你之前写好的 run_train.sh
    bash run_train.sh
    
    # 3. 获取退出代码
    EXIT_CODE=$?
    
    # 4. 判断状态
    if [ $EXIT_CODE -eq 0 ]; then
        echo "✅ [$(date)] 训练成功完成！脚本退出。"
        break
    else
        echo "❌ [$(date)] 训练意外中断 (Exit Code: $EXIT_CODE)。"
        echo "🔄 显卡可能累了，休息 30 秒后自动重启..."
        
        # 5. 等待 30 秒 (给显卡散热或释放显存的时间)
        sleep 30
    fi
done

# nohup ./auto_run.sh > training.log 2>&1 &
# tail -f training.log
# ps -ef | grep auto_run.sh
# 