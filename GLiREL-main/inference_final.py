import torch
import os
import sys
import json
from transformers import AutoConfig, AutoTokenizer

# === 1. 基础配置 (已更新为 model_10000 路径) ===
# ✅ 这里是周一训练成功的 10000 步权重
CHECKPOINT_PATH = "/root/GLiREL-main/logs/wiki_zsl/wiki_zsl-2025-12-01__17-54-28/model_10000"
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import glirel
    from glirel.model import GLiREL, glirel_collate_fn

    # 动态修复 Config
    try:
        config_file = os.path.join(CHECKPOINT_PATH, "config.json")
        if os.path.exists(config_file):
            with open(config_file, "r") as f:
                config_dict = json.load(f)
            model_type = config_dict.get("model_type", "deberta-v2")
            GLiREL.config_class = AutoConfig.for_model(model_type).__class__
        else:
            from transformers import DebertaV2Config

            GLiREL.config_class = DebertaV2Config
    except:
        from transformers import DebertaV2Config

        GLiREL.config_class = DebertaV2Config

except ImportError as e:
    print(f"❌ 无法导入 glirel: {e}")
    sys.exit(1)


# === 2. 核心修复：定义增强与文本增强 ===

def run_inference_fixed():
    print("-" * 50)
    print(f"🚀 启动 SCAGL-V23 最终验证 (Target: model_10000)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 加载模型
    try:
        model = GLiREL.from_pretrained(CHECKPOINT_PATH)
        model.to(device)
        model.eval()

        # 强制加载 Tokenizer
        try:
            model.tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
            print("✅ 模型与 Tokenizer 加载完毕 (Source: Local Checkpoint)")
        except Exception as e:
            print(f"❌ Tokenizer 加载失败，请确认是否已执行 cp 命令复制文件！Err: {e}")
            return

    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return

    # 2. 🛠️【关键修改 A】手动注入详细的语义定义
    custom_definitions = {
        "founder": "A person who establishes an organization or company.",
        "CEO": "The highest-ranking person in a company, typically responsible for managerial decisions.",
        "subsidiary": "A company controlled by a holding company.",
        "born in": "The location or place where a person was born."
    }

    def patched_enrich_labels(labels):
        enriched = []
        for label in labels:
            text = custom_definitions.get(label, f"Relation {label}")
            enriched.append(text)
        return enriched

    model._enrich_labels = patched_enrich_labels
    print("🔧 已注入强语义定义补丁")

    # 3. 🛠️【关键修改 B】文本提示工程
    # 原句: Steve Jobs founded Apple in 1976.
    text_raw = "Steve Jobs founded Apple in 1976 ."
    # 使用增强标记
    text_marked = "<< Steve Jobs >> founded << Apple >> in 1976 ."

    tokenized_text = model.tokenizer.tokenize(text_marked)

    # 这里的 ner 只是为了占位，实际模型因为 V23 的 Bug 只看 CLS
    dummy_ner = [[0, 0, "PERSON"], [0, 0, "ORG"]]

    candidate_labels = ["founder", "subsidiary", "born in", "CEO"]

    print(f"\n📝 原始输入: {text_raw}")
    print(f"✨ 增强输入: {text_marked}")
    print(f"🔍 候选关系: {candidate_labels}")

    # 4. 构造 Batch
    dummy_data = [{
        "tokenized_text": tokenized_text,
        "ner": dummy_ner,
        "relations": []
    }]

    batch = glirel_collate_fn(dummy_data, model.tokenizer, all_candidate_labels=candidate_labels, device=device)
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)

    # 5. 推理与打印
    print("\n⏳ 正在推理...")
    with torch.no_grad():
        outputs = model(**batch)

        if isinstance(outputs, dict):
            logits = outputs.get("logits", list(outputs.values())[0])
        else:
            logits = outputs

        scores = torch.sigmoid(logits).cpu().numpy()[0]
        final_labels = batch['labels']

        print("\n🎉 最终预测结果:")
        results = []
        for label, score in zip(final_labels, scores):
            results.append({"label": label, "score": float(score)})

        # 排序
        results.sort(key=lambda x: x['score'], reverse=True)
        print(json.dumps(results, indent=2, ensure_ascii=False))

        # 验证结果区分度
        top1_score = results[0]['score']
        top1_label = results[0]['label']
        top2_score = results[1]['score']

        if top1_score > 0.5 and (top1_score - top2_score > 0.05):
            print(f"\n✅ 完美成功！模型非常确信地选择了 '{top1_label}' (分数 {top1_score:.4f})")
            print(f"   (比第二名高出 {top1_score - top2_score:.4f})")
        elif top1_score < 0.1:
            print("\n⚠️ 警告: 模型对所有结果都不太确定 (分数都低)。")
        else:
            print("\n⚠️ 警告: 模型有点犹豫，区分度不够大。")


if __name__ == "__main__":
    run_inference_fixed()