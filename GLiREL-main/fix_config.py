import json
import os

# 你的 model_10000 路径
config_path = "/root/GLiREL-main/logs/wiki_zsl/wiki_zsl-2025-12-01__17-54-28/model_10000/config.json"

print(f"🔧 正在修复配置文件: {config_path}")

if not os.path.exists(config_path):
    print("❌ 错误：找不到 config.json 文件！请检查路径。")
else:
    # 读取
    with open(config_path, 'r') as f:
        data = json.load(f)

    # 诊断
    print(f"   当前 model_type: {data.get('model_type', '缺失')}")

    # 修复：强制指定为 deberta-v2 (Deberta V3 本质上是 V2 架构)
    data['model_type'] = 'deberta-v2'

    # 保存
    with open(config_path, 'w') as f:
        json.dump(data, f, indent=2)

    print("✅ 修复完成！已添加 'model_type': 'deberta-v2'")