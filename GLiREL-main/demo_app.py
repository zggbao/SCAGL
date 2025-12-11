import torch
import os
import json
import argparse
from transformers import AutoTokenizer, AutoConfig
from glirel.model import GLiREL

# ✅ 路径指向你的 5 Epochs 模型
CHECKPOINT_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"

# 📖 内置常用 Wiki-ZSL 关系字典 (P-Code -> English)
# 既然找不到文件，我们手动维护最核心的，这对 Demo 足够了
ID_MAP = {
    "P112": "founder",
    "P169": "CEO",
    "P357": "subsidiary",
    "P127": "owned by",
    "P19": "born in",
    "P17": "country",
    "P27": "country of citizenship",
    "P569": "date of birth",
    "P570": "date of death",
    "P26": "spouse",
    "P40": "child",
    "P22": "father",
    "P25": "mother",
    "P6": "head of government",
    "P39": "position held",
    "P108": "employer",
    "P69": "educated at",
    "P159": "headquarters location"
}


def load_model():
    print(f"🚀 加载 SCAGL V24 模型...")
    config = AutoConfig.from_pretrained(CHECKPOINT_PATH, local_files_only=True)
    model = GLiREL(config)
    model.cuda().eval()

    # 智能加载权重
    bin_path = os.path.join(CHECKPOINT_PATH, "pytorch_model.bin")
    safe_path = os.path.join(CHECKPOINT_PATH, "model.safetensors")
    if os.path.exists(safe_path):
        from safetensors.torch import load_file
        state_dict = load_file(safe_path)
    else:
        state_dict = torch.load(bin_path)
    model.load_state_dict(state_dict, strict=False)

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH, local_files_only=True)
    model.tokenizer = tokenizer
    return model


def predict(model, text, head_text, tail_text):
    """
    通用预测函数：输入文本和两个实体名，自动识别关系
    """
    # 1. 准备候选标签 (使用所有的 P-Code)
    candidate_labels = list(ID_MAP.keys())

    # 2. 找到实体在 Token 中的位置
    inputs = model.tokenizer(text, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    tokens = model.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # 简易匹配实体位置 (Demo用，实际项目可以用 NER 模型自动找)
    def find_span(entity_text):
        # 简单处理：去空格，匹配 subwords
        # 注意：这只是为了 Demo 的简单实现，并不完美
        ent_tokens = model.tokenizer.tokenize(entity_text)
        # 在 tokens 里滑动窗口查找
        len_ent = len(ent_tokens)
        for i in range(len(tokens) - len_ent + 1):
            # 比较 slice (忽略 tokenizer 可能加的前缀  )
            window = [t.replace(" ", "") for t in tokens[i:i + len_ent]]
            target = [t.replace(" ", "") for t in ent_tokens]
            if window == target:
                return [i, i + len_ent - 1]
        return None

    head_span = find_span(head_text)
    tail_span = find_span(tail_text)

    if not head_span or not tail_span:
        print(f"⚠️ 警告：在文本中找不到实体 '{head_text}' 或 '{tail_text}'")
        return

    # 3. 构造输入 Tensor
    span_idx = torch.tensor([[head_span, tail_span]]).cuda()

    # 4. 推理
    with torch.no_grad():
        outputs = model(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            labels=candidate_labels,
            span_idx=span_idx
        )
        scores = torch.sigmoid(outputs['logits']).cpu().numpy()[0]

    # 5. 格式化结果
    results = []
    for code, score in zip(candidate_labels, scores):
        human_name = ID_MAP.get(code, code)
        results.append({"relation": human_name, "score": float(score), "id": code})

    results.sort(key=lambda x: x['score'], reverse=True)

    # 打印最佳结果
    top1 = results[0]
    print(f"\n📝 文本: {text}")
    print(f"🔗 关系: {head_text} -> {tail_text}")
    print(f"🏆 预测: {top1['relation']} (置信度: {top1['score']:.4f})")
    print(f"   (ID: {top1['id']})")

    return top1


if __name__ == "__main__":
    model = load_model()

    # === 测试案例 1: 创始人 ===
    predict(model, "Steve Jobs founded Apple in 1976.", "Apple", "Steve Jobs")  # 注意方向：Apple by Steve

    # === 测试案例 2: CEO ===
    predict(model, "Tim Cook is the current CEO of Apple.", "Apple", "Tim Cook")  # P169: Org -> Person

    # === 测试案例 3: 出生地 ===
    predict(model, "Barack Obama was born in Hawaii.", "Barack Obama", "Hawaii")  # P19: Person -> Loc

    # === 测试案例 4: 错误方向测试 (验证模型逻辑) ===
    print("\n--- 反向测试 (验证逻辑) ---")
    predict(model, "Steve Jobs founded Apple.", "Steve Jobs", "Apple")  # 应该分很低，因为 P112 定义是反的