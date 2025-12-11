import json
import torch
import os
import argparse
import random
from torch.utils.data import DataLoader
from torch.optim import AdamW
from glirel.model import GLiREL, GLiRELDataset, glirel_collate_fn
from tqdm import tqdm

# === 配置区域 ===
DATA_PATH = "data/train.json"
SAVE_DIR = "logs/scagl_v24_entity_aware"
BATCH_SIZE = 16
LR = 2e-5
EPOCHS = 5

# ✅ 关键修改：指向本地的 model_10000 路径，而不是 HuggingFace ID
# 这样就可以离线加载了
LOCAL_MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"


def train():
    print(f"📂 读取训练数据: {DATA_PATH} ...")
    with open(DATA_PATH, 'r') as f:
        data = [json.loads(line) for line in f]
    print(f"✅ 数据加载完毕，共 {len(data)} 条样本。")

    # 收集关系类型用于负采样
    all_relation_types = set()
    for item in data:
        for r in item.get('relations', []):
            try:
                label = r.get('label')
                if label: all_relation_types.add(label)
            except:
                pass
    all_relation_types = list(all_relation_types)
    print(f"📚 统计到 {len(all_relation_types)} 种关系类型。")

    print(f"🛠️ 初始化 V24 实体感知模型 (From: {LOCAL_MODEL_PATH})...")

    # 修复点：model_name 指向本地绝对路径
    config = argparse.Namespace(
        model_name=LOCAL_MODEL_PATH,
        hidden_size=768
    )

    model = GLiREL(config)
    model.cuda()
    model.train()

    # 准备数据加载器
    model.load_tokenizer_internally()

    collate = lambda batch: glirel_collate_fn(
        batch,
        model.tokenizer,
        all_candidate_labels=all_relation_types,
        device='cuda'
    )

    dataset = GLiRELDataset(data, model.tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)

    optimizer = AdamW(model.parameters(), lr=LR)

    # 训练循环
    print(f"🚀 开始训练！日志将保存在 {SAVE_DIR}")
    os.makedirs(SAVE_DIR, exist_ok=True)

    global_step = 0
    total_steps = len(dataloader) * EPOCHS

    progress_bar = tqdm(range(total_steps), desc="Training")

    for epoch in range(EPOCHS):
        for batch in dataloader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.cuda()

            outputs = model(**batch)
            loss = outputs['loss']

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            progress_bar.update(1)
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
            global_step += 1

            if global_step % 500 == 0:
                save_path = os.path.join(SAVE_DIR, f"checkpoint_{global_step}")
                model.save_pretrained(save_path)
                model.tokenizer.save_pretrained(save_path)

    print("💾 保存最终模型...")
    final_path = os.path.join(SAVE_DIR, "model_final")
    model.save_pretrained(final_path)
    model.tokenizer.save_pretrained(final_path)
    print("🎉 训练完成！")


if __name__ == "__main__":
    # 双重保险：检查本地模型路径是否存在
    if not os.path.exists(LOCAL_MODEL_PATH):
        print(f"❌ 错误：找不到本地模型路径 {LOCAL_MODEL_PATH}，请检查路径是否正确！")
    elif not os.path.exists(DATA_PATH):
        print(f"❌ 错误：找不到训练数据 {DATA_PATH}！")
    else:
        train()