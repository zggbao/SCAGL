import torch
import json
import os
from glirel.model import GLiREL
from transformers import AutoTokenizer, DebertaV2TokenizerFast

# --- 配置 ---
MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"
RELATION_DATA = "/root/GLiREL-main/data/relations_enriched.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_offline():
    print(f"🚀 [离线模式] 正在加载模型: {MODEL_PATH}")

    # 1. 加载模型
    model = GLiREL.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()

    # 2. 尝试加载本地 Tokenizer
    print("🔧 [离线模式] 正在加载 Tokenizer...")
    try:
        # 显式指定 DeBERTa V2 类，减少自动识别错误
        tokenizer = DebertaV2TokenizerFast.from_pretrained(MODEL_PATH)
    except Exception as e:
        print(f"⚠️ DebertaV2TokenizerFast 加载失败: {e}")
        print("尝试 AutoTokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    # --- 诊断：Tokenizer 是否正常工作？---
    test_word = "Apple"
    tokens = tokenizer.tokenize(test_word)
    ids = tokenizer.encode(test_word, add_special_tokens=False)
    print(f"\n🔎 Tokenizer 自检:")
    print(f"   输入: '{test_word}'")
    print(f"   分词结果: {tokens}")
    print(f"   Token IDs: {ids}")

    if len(ids) == 0 or ids[0] == tokenizer.unk_token_id:
        print("❌ 严重警告: Tokenizer 似乎无法识别常见词！模型可能无法工作。")
    else:
        print("✅ Tokenizer 看起来工作正常 (Mistral 警告可忽略)。")

    # 3. 加载军火库
    print(f"📚 加载语义军火库: {RELATION_DATA}")
    with open(RELATION_DATA, 'r', encoding='utf-8') as f:
        data = json.load(f)
    candidate_labels = list(data.keys())

    return model, tokenizer, candidate_labels


def predict_debug(text, head_span, tail_span, model, tokenizer, labels):
    # 1. Tokenize & Mapping
    inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True).to(DEVICE)
    offset_mapping = inputs.pop("offset_mapping")[0].cpu().numpy()

    # 2. 查找 Token 索引
    def get_token_idx(char_span):
        s_char, e_char = char_span
        for idx, (start, end) in enumerate(offset_mapping):
            if start == s_char or (start < s_char and end > s_char):
                return idx
        return 0

    h_idx = get_token_idx(head_span)
    t_idx = get_token_idx(tail_span)

    print(f"   [定位] Head Token: {h_idx}, Tail Token: {t_idx}")

    # 3. 构造 Input
    span_idx = torch.tensor([[[h_idx, h_idx], [t_idx, t_idx]]]).to(DEVICE)

    # 4. 推理
    with torch.no_grad():
        outputs = model(
            **inputs,
            labels=labels,
            span_idx=span_idx
        )

    logits = outputs['logits'][0]  # [num_candidates]
    probs = torch.sigmoid(logits)

    # 5. 强制显示 Top 10
    topk = min(10, len(labels))
    topk_values, topk_indices = torch.topk(probs, k=topk)

    results = []
    for score, idx in zip(topk_values, topk_indices):
        results.append((labels[idx.item()], score.item()))

    return results


if __name__ == "__main__":
    try:
        model, tokenizer, all_labels = load_offline()

        # --- 测试案例 ---
        # 换一个更明显的句子试试
        text = "Steve Jobs founded Apple in 1976."
        head_span = [0, 10]  # "Steve Jobs"
        tail_span = [19, 24]  # "Apple"

        print(f"\n🧪 测试文本: \"{text}\"")
        print(f"   Head: {text[head_span[0]:head_span[1]]}")
        print(f"   Tail: {text[tail_span[0]:tail_span[1]]}")
        print("-" * 40)

        top_preds = predict_debug(text, head_span, tail_span, model, tokenizer, all_labels)

        print("\n🏆 模型 Top-10 预测结果 (按概率排序):")
        for label, score in top_preds:
            # 即使分数低，也打印出来，方便分析
            bar = "█" * int(score * 20)
            print(f"{label:<30} | {score:.4f} | {bar}")

    except Exception as e:
        print(f"\n❌ 发生错误: {e}")