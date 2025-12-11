import torch
import json
from glirel.model import GLiREL
from transformers import AutoTokenizer

# 配置路径
MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"
RELATION_DATA = "/root/GLiREL-main/data/relations_enriched.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_stuff():
    print(f"Loading model from {MODEL_PATH}...")
    model = GLiREL.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    print(f"Loading arsenal from {RELATION_DATA}...")
    with open(RELATION_DATA, 'r') as f:
        data = json.load(f)
    candidate_labels = list(data.keys())

    return model, tokenizer, candidate_labels


def predict(text, head_span, tail_span, model, tokenizer, labels):
    """
    text: 原始字符串
    head_span: [start_char, end_char] 实体在原句中的字符偏移量
    tail_span: [start_char, end_char]
    """
    # 1. Tokenize
    inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True).to(DEVICE)
    offset_mapping = inputs.pop("offset_mapping")[0]  # [seq_len, 2]

    # 2. 将字符位置映射为 Token 位置 (用于 span_idx)
    def get_token_idx(char_span):
        s_char, e_char = char_span
        # 简单查找包含起始字符的 token
        token_start = 0
        for idx, (start, end) in enumerate(offset_mapping):
            if start <= s_char and end >= s_char:
                token_start = idx
                break
        return token_start

    h_idx = get_token_idx(head_span)
    t_idx = get_token_idx(tail_span)

    # 构造 span_idx: Shape [Batch=1, 2, 2]
    # 模型取 span_idx[:, 0, 0] 做 Head, span_idx[:, 1, 0] 做 Tail
    # 后面的维度填 0 即可，因为模型只用了 Start Token
    span_idx = torch.tensor([[[h_idx, h_idx], [t_idx, t_idx]]]).to(DEVICE)

    # 3. 推理
    with torch.no_grad():
        outputs = model(
            **inputs,
            labels=labels,  # 传入候选关系
            span_idx=span_idx  # 传入位置张量
        )

    # 4. 解析结果
    logits = outputs['logits'][0]  # Shape: [num_labels]
    probs = torch.sigmoid(logits)

    results = []
    for idx, prob in enumerate(probs):
        if prob > 0.5:  # 阈值
            results.append((labels[idx], prob.item()))

    return results


if __name__ == "__main__":
    model, tokenizer, all_labels = load_stuff()

    # === 测试案例 ===
    text = "Steve Jobs founded Apple in 1976."

    # 假设我们要测试 "Steve Jobs" (0-10) 和 "Apple" (19-24) 的关系
    # 注意：这里用字符索引 (Character Index)
    head_span = [0, 10]  # "Steve Jobs"
    tail_span = [19, 24]  # "Apple"

    print(f"\nText: {text}")
    print(f"Entity 1: {text[head_span[0]:head_span[1]]}")
    print(f"Entity 2: {text[tail_span[0]:tail_span[1]]}")
    print("-" * 30)

    rels = predict(text, head_span, tail_span, model, tokenizer, all_labels)

    for label, score in rels:
        print(f"✅ Found Relation: {label} (Score: {score:.4f})")

    if not rels:
        print("❌ No relation found (Score < 0.5)")