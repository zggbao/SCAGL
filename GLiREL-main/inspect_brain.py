import torch
from glirel.model import GLiREL
import json

MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"
RELATION_DATA = "/root/GLiREL-main/data/relations_enriched.json"

print("🔍 正在解剖模型大脑...")
model = GLiREL.from_pretrained(MODEL_PATH, local_files_only=True)

# 1. 检查是否存在 knowledge_loader 属性
print(f"\n[检查点 1] 模型是否有 knowledge_loader 属性? {'knowledge_loader' in dir(model)}")

# 2. 尝试调用 _enrich_labels 看看它现在输出了什么
test_label = ["founder"]
try:
    output = model._enrich_labels(test_label)
    print(f"[检查点 2] 输入 'founder' -> 输出: {output}")
    if output == test_label:
        print("   ❌ 警告: 输出与输入相同，说明没有进行语义增强！")
    else:
        print("   ✅ 恭喜: 输出已变化，语义增强正常工作。")
except Exception as e:
    print(f"[检查点 2] 调用报错: {e}")

# 3. 打印模型所有属性，寻找存储定义的地方
print("\n[检查点 3] 模型属性列表 (寻找 dict 类型的属性):")
for attr in dir(model):
    if not attr.startswith("_"):
        val = getattr(model, attr)
        if isinstance(val, dict) and len(val) > 0:
            print(f"   - {attr}: dict, len={len(val)}")