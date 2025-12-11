import torch
import os
import json
import argparse
from transformers import AutoTokenizer, AutoConfig
from glirel.model import GLiREL

# ✅ 路径指向
CHECKPOINT_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"


def test():
    print(f"🚀 正在加载 V24 模型: {CHECKPOINT_PATH} ...")

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ 找不到路径: {CHECKPOINT_PATH}")
        return

    # 1. 加载配置 (离线模式)
    try:
        config = AutoConfig.from_pretrained(CHECKPOINT_PATH, local_files_only=True)
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        return

    # 2. 初始化模型
    model = GLiREL(config)
    model.cuda()
    model.eval()

    # 3. 加载权重 (自动适配格式)
    bin_path = os.path.join(CHECKPOINT_PATH, "pytorch_model.bin")
    safe_path = os.path.join(CHECKPOINT_PATH, "model.safetensors")

    try:
        if os.path.exists(safe_path):
            from safetensors.torch import load_file
            state_dict = load_file(safe_path)
        elif os.path.exists(bin_path):
            state_dict = torch.load(bin_path)
        else:
            print("❌ 没找到权重文件！")
            return
        model.load_state_dict(state_dict, strict=False)
        print("✅ 权重装载完成！")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    # 4. 加载 Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH, local_files_only=True)
        model.tokenizer = tokenizer
    except:
        # 借用备份
        backup_path = "/root/GLiREL-main/logs/wiki_zsl/wiki_zsl-2025-12-01__17-54-28/model_10000"
        tokenizer = AutoTokenizer.from_pretrained(backup_path, local_files_only=True)
        model.tokenizer = tokenizer

    # ==========================================
    # 🎯 核心修复：手动构造精准的 Span Index
    # ==========================================

    # 1. 原始文本与分词
    text_raw = "Steve Jobs founded Apple in 1976."
    # 我们把 P-Code 和 英文名称混合放进去测试，看看它认谁
    candidate_labels = ["P112", "P169", "P19", "P357", "founder", "CEO"]

    print(f"\n📝 输入: {' '.join(text_tokens)}")
    print(f"📍 实体: {ner_spans}")
    print(f"🔍 选项: {candidate_labels}")

    # 2. 手动定位实体 (Hardcoded for Demo)
    # "Steve Jobs" -> 对应 token index 通常是 1, 2
    # "Apple"      -> 对应 token index 通常是 4 (或者是 3, 取决于 founded 分词)

    # 我们用代码动态找一下
    # DeBERTa 的 tokenizer 前面有个 [CLS] (index 0)
    # Steve (1), Jobs (2), founded (3), Apple (4) ...

    head_start, head_end = 1, 2  # Steve Jobs
    tail_start, tail_end = 4, 4  # Apple

    # 打印确认
    print(f"📍 Head Span: {tokens[head_start:head_end + 1]} (Indices: {head_start}-{head_end})")
    print(f"📍 Tail Span: {tokens[tail_start:tail_end + 1]} (Indices: {tail_start}-{tail_end})")

    # 构造 span_idx Tensor: [Batch=1, 2, 2]
    # 格式: [[ [HeadStart, HeadEnd], [TailStart, TailEnd] ]]
    # 注意：我们的 V24 model 用的是 span_idx[:, 0, 0] 取 Start Token
    span_idx = torch.tensor([
        [[head_start, head_end], [tail_start, tail_end]]
    ]).cuda()

    # 3. 构造 Labels (Candidate Relations)
    # 需要先过一遍 Tokenizer 转成 Embedding
    # 这里我们模拟 model._enrich_labels 的逻辑
    enriched_labels = [f"Relation {l}" for l in candidate_labels]  # 简单模拟
    label_inputs = tokenizer(enriched_labels, padding=True, truncation=True, return_tensors="pt").to('cuda')

    # ==========================================
    # 🚀 执行推理 (手动调用 forward 各个部分，为了更可控)
    # ==========================================
    with torch.no_grad():
        # A. 句子特征 + Span Pooling
        # 我们直接调用 model.forward，传入手动构造的 span_idx

        # 还要把 labels 传进去让它计算 label embedding
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=candidate_labels,  # 这里传入 raw strings, model 内部会 enrich
            span_idx=span_idx
        )

        logits = outputs['logits']  # [1, 4]
        scores = torch.sigmoid(logits).cpu().numpy()[0]

    print("\n🎉 V24 修正后预测结果:")
    results = []
    for l, s in zip(candidate_labels, scores):
        results.append({"label": l, "score": float(s)})
    results.sort(key=lambda x: x['score'], reverse=True)
    print(json.dumps(results, indent=2, ensure_ascii=False))

    # 验证
    top1 = results[0]
    top2 = results[1]
    if top1['label'] == 'founder':
        print(f"\n🏆 终于成功了！Top1 是 '{top1['label']}' (分数 {top1['score']:.4f})")
    else:
        print(f"\n⚠️ Top1 是 {top1['label']}，可能需要检查 Token 索引是否对齐。")


if __name__ == "__main__":
    test()