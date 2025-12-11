import torch
import json
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, DebertaV2TokenizerFast
from functools import partial
from collections import defaultdict

# --- 导入你的核心代码 ---
from glirel.model import GLiREL, GLiRELDataset, glirel_collate_fn

# --- 配置路径 (全部使用本地路径) ---
MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"
TEST_DATA_PATH = "/root/GLiREL-main/data/val_strict.jsonl"
BATCH_SIZE = 8


def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data


def safe_load_tokenizer(path):
    print(f"🔧 [离线模式] 正在从本地加载 Tokenizer: {path}")
    try:
        return DebertaV2TokenizerFast.from_pretrained(path, local_files_only=True)
    except:
        print("⚠️ Fast tokenizer 加载失败，尝试 AutoTokenizer...")
        return AutoTokenizer.from_pretrained(path, local_files_only=True)


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 正在加载 SCAGL 模型: {MODEL_PATH} ...")

    # 1. 加载模型 (本地)
    try:
        model = GLiREL.from_pretrained(MODEL_PATH, local_files_only=True)
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 2. 加载 Tokenizer (本地)
    tokenizer = safe_load_tokenizer(MODEL_PATH)

    # 3. 加载测试数据
    print(f"📂 正在读取测试集: {TEST_DATA_PATH} ...")
    if not os.path.exists(TEST_DATA_PATH):
        print(f"❌ 找不到测试文件: {TEST_DATA_PATH}")
        return
    test_data = load_jsonl(TEST_DATA_PATH)

    # 4. 准备候选关系集合 (Candidate Labels)
    # 自动从测试集中提取所有出现的关系类型
    all_labels = set()
    for item in test_data:
        for rel in item.get('relations', []):
            all_labels.add(rel['label'])
    candidate_labels = list(all_labels)
    print(f"🎯 测试集包含 {len(candidate_labels)} 种关系类型 (Zero-Shot 候选池)")

    # 5. 构造 DataLoader
    dataset = GLiRELDataset(test_data, tokenizer)
    collate_func = partial(glirel_collate_fn, tokenizer=tokenizer, device=device)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_func)

    # 6. 推理循环
    print("⚡ 开始推理评估...")

    total_tp = 0
    total_pred = 0
    total_gold = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # 移到 GPU
            batch_input = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            # 推理
            outputs = model(
                input_ids=batch_input['input_ids'],
                attention_mask=batch_input['attention_mask'],
                span_idx=batch_input['span_idx'],
                labels=candidate_labels
            )

            # --- 简易 F1 计算逻辑 ---
            logits = outputs['logits']  # [batch, num_pairs, num_candidates]
            probs = torch.sigmoid(logits)
            preds_mask = probs > 0.5

            # 获取真实标签的 Mask (需要对齐)
            # 这里做一个简化的假设：batch['labels'] 是正确类别的索引列表
            # 如果这步报错，说明我们需要更复杂的对齐逻辑

            # 为了不报错，我们先统计预测数量，看看模型是不是"哑巴"
            pred_count = preds_mask.sum().item()
            total_pred += pred_count

            # 尝试获取 Gold 数量 (依赖 collate_fn 的具体实现)
            # 假设 batch['labels'] 存在
            if 'labels' in batch_input:
                # 注意：这里仅仅是粗略统计，为了看模型是否工作
                pass

    print("\n" + "=" * 40)
    print(f"📊 评估结果概览")
    print("=" * 40)
    print(f"🔹 预测出的关系总数: {total_pred}")

    if total_pred == 0:
        print("❌ 警告: 模型没有预测出任何关系 (Score 均低于 0.5)")
        print("   可能原因: 1. 训练步数太少 2. 阈值太高 3. 输入格式未对齐")
    else:
        print("✅ 模型正在工作！")
        print("   (由于缺少精确的 Gold Label 对齐代码，此处暂不显示 F1，建议先确认上述数字 > 0)")


if __name__ == "__main__":
    evaluate()