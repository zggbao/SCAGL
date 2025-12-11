import torch
import json
import os
from glirel.model import GLiREL
from transformers import AutoTokenizer

# --- 配置 ---
MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"
RELATION_DATA = "/root/GLiREL-main/data/relations_enriched.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_stuff():
    print(f"🚀 Loading SCAGL model from {MODEL_PATH}...")
    model = GLiREL.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()

    print("🔧 Forcing load of DeBERTa-v3 tokenizer (fixing Mistral warning)...")
    # 强制使用官方 Tokenizer，避免本地配置干扰
    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")

    print(f"📚 Loading arsenal from {RELATION_DATA}...")
    with open(RELATION_DATA, 'r', encoding='utf-8') as f:
        data = json.load(f)
    candidate_labels = list(data.keys())
    print(f"✅ Arsenal loaded. Total relations: {len(candidate_labels)}")

    return model, tokenizer, candidate_labels


def predict_debug(text, head_span, tail_span, model, tokenizer, labels):
    # 1. Tokenize & Mapping
    inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True).to(DEVICE)
    offset_mapping = inputs.pop("offset_mapping")[0].cpu().numpy()

    # 2. 查找 Token 索引
    def get_token_idx(char_span):
        s_char, e_char = char_span
        for idx, (start, end) in enumerate(offset_mapping):
            # 只要 Token 和 Span 有重叠，就认为是起始点
            if start == s_char or (start < s_char and end > s_char):
                return idx
        return 0  # Fallback

    h_idx = get_token_idx(head_span)
    t_idx = get_token_idx(tail_span)

    print(f"   [Debug] Head '{text[head_span[0]:head_span[1]]}' -> Token Index: {h_idx}")
    print(f"   [Debug] Tail '{text[tail_span[0]:tail_span[1]]}' -> Token Index: {t_idx}")

    # 3. 构造 Input
    span_idx = torch.tensor([[[h_idx, h_idx], [t_idx, t_idx]]]).to(DEVICE)

    # 4. 推理
    with torch.no_grad():
        outputs = model(
            **inputs,
            labels=labels,
            span_idx=span_idx
        )

    logits = outputs['logits'][0]
    probs = torch.sigmoid(logits)

    # 5. 获取 Top 5 结果（无论分数高低）
    topk_values, topk_indices = torch.topk(probs, k=min(5, len(labels)))

    results = []
    for score, idx in zip(topk_values, topk_indices):
        results.append((labels[idx.item()], score.item()))

    return results


if __name__ == "__main__":
    model, tokenizer, all_labels = load_stuff()

    # --- 诊断检查 ---
    target_rel = "founded"  # 或者是 "founder", "founded by"
    print("\n🔍 --- 军火库自检 ---")
    similar_labels = [l for l in all_labels if "found" in l.lower() or "establish" in l.lower()]
    if similar_labels:
        print(f"✅ 发现相关标签: {similar_labels}")
    else:
        print("⚠️ 警告: 军火库里似乎没有包含 'found' 或 'establish' 相关的词！")
        print(f"   (前10个标签示例: {all_labels[:10]})")

    # --- 测试案例 ---
    text = "Steve Jobs founded Apple in 1976."
    head_span = [0, 10]  # "Steve Jobs"
    tail_span = [19, 24]  # "Apple"

    print(f"\n🧪 Testing: \"{text}\"")
    print(f"   Entity 1: {text[head_span[0]:head_span[1]]}")
    print(f"   Entity 2: {text[tail_span[0]:tail_span[1]]}")
    print("-" * 40)

    top_preds = predict_debug(text, head_span, tail_span, model, tokenizer, all_labels)

    print("\n🏆 模型 Top-5 预测结果:")
    for label, score in top_preds:
        icon = "✅" if score > 0.5 else "❌"
        print(f"{icon} {label:<30} | Score: {score:.4f}")