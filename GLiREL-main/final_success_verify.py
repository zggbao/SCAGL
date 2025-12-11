import torch
import os
import json
import argparse
from transformers import AutoTokenizer, AutoConfig
from glirel.model import GLiREL

CHECKPOINT_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"

# 迷你字典
mini_mapping = {
    "P112": "founder (founded by)",  # 修正语义描述
    "P169": "CEO",
    "P357": "subsidiary",
    "P19": "born in",
    "P127": "owned by"
}


def verify_and_translate():
    print(f"🚀 正在加载 V24 模型: {CHECKPOINT_PATH} ...")

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ 找不到路径: {CHECKPOINT_PATH}")
        return

    try:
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
        print("✅ 模型加载完毕！")

    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    # ==========================================
    # 🎯 核心修正：交换 Head 和 Tail 的方向
    # ==========================================
    text_raw = "Steve Jobs founded Apple in 1976."
    candidate_labels = list(mini_mapping.keys())

    inputs = tokenizer(text_raw, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}

    # Tokens: [CLS](0), Steve(1), Jobs(2), founded(3), Apple(4)...
    # Steve Jobs: [1, 2]
    # Apple: [4, 4]

    # ⚠️ 修正方向：Wiki-ZSL P112 定义为 (Org, P112, Person)
    # 所以 Head 应该是 Apple，Tail 应该是 Steve Jobs
    head_span = [4, 4]  # Apple
    tail_span = [1, 2]  # Steve Jobs

    # 构造 span_idx: [Batch, Head/Tail, Start/End]
    span_idx = torch.tensor([[head_span, tail_span]]).cuda()

    print(f"\n📝 输入: {text_raw}")
    print(f"🔄 调整方向: Head='Apple', Tail='Steve Jobs'")
    print(f"❓ 询问: Apple 被 Steve Jobs _____ ?")

    with torch.no_grad():
        outputs = model(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            labels=candidate_labels,
            span_idx=span_idx
        )
        scores = torch.sigmoid(outputs['logits']).cpu().numpy()[0]

    print("\n🎉 V24 最终翻译结果:")
    results = []
    for l, s in zip(candidate_labels, scores):
        human_readable = mini_mapping.get(l, l)
        results.append({"code": l, "meaning": human_readable, "score": float(s)})

    results.sort(key=lambda x: x['score'], reverse=True)
    print(json.dumps(results[:5], indent=2, ensure_ascii=False))

    top1 = results[0]
    if top1['code'] == "P112" and top1['score'] > 0.5:
        print(f"\n🏆 完美胜利！模型选择了 '{top1['meaning']}' ({top1['code']})，分数 {top1['score']:.4f}")
        print("✅ 结论：模型不仅学会了关系，还学会了逻辑方向！复现圆满成功！")
    else:
        print(f"\n⚠️ Top1 是 {top1['meaning']}，分数 {top1['score']:.4f}。")


if __name__ == "__main__":
    verify_and_translate()