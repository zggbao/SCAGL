import torch
import os
import sys
import json
from transformers import AutoConfig, AutoTokenizer

# === 1. 基础路径配置 ===
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# ⚠️ 路径配置
CHECKPOINT_PATH = "/root/GLiREL-main/logs/wiki_zsl/wiki_zsl-2025-12-03__14-33-02/model_9500"
DATA_PATH = os.path.join(current_dir, "data/relations_enriched.json")

# === 2. 导入与 Config 修复 ===
try:
    import glirel
    from glirel.model import GLiREL, glirel_collate_fn

    # Config 修复逻辑
    try:
        config_file = os.path.join(CHECKPOINT_PATH, "config.json")
        if os.path.exists(config_file):
            with open(config_file, "r") as f:
                config_dict = json.load(f)
            model_type = config_dict.get("model_type", "deberta-v2")
            temp_config = AutoConfig.for_model(model_type)
            GLiREL.config_class = temp_config.__class__
        else:
            from transformers import DebertaV2Config

            GLiREL.config_class = DebertaV2Config
    except Exception:
        from transformers import DebertaV2Config

        GLiREL.config_class = DebertaV2Config

except ImportError as e:
    print(f"❌ 无法导入 glirel: {e}")
    sys.exit(1)


# === 3. 核心：调试版推理函数 ===
def predict_debug(model, text_tokens, ner_spans, candidate_labels, device):
    model.eval()

    # 🕵️‍♂️ 诊断 1: 检查 KnowledgeLoader 状态
    print("\n🕵️‍♂️ [诊断 1] 检查语义知识库...")
    if hasattr(model, 'knowledge_loader'):
        try:
            # 随机抽查一个标签的定义
            test_label = candidate_labels[0]
            info = model.knowledge_loader.get_semantic_info(test_label)
            print(f"   ✅ KnowledgeLoader 已加载")
            print(f"   🔎 标签 '{test_label}' 的定义: {str(info)[:100]}...")  # 只打印前100字
        except Exception as e:
            print(f"   ❌ KnowledgeLoader 调用失败: {e}")
    else:
        print("   ⚠️ 模型似乎没有 knowledge_loader 属性")

    # 构造数据
    dummy_data = [{
        "tokenized_text": text_tokens,
        "ner": ner_spans,
        "relations": []
    }]

    # 确保 tokenizer
    if not hasattr(model, 'tokenizer') or model.tokenizer is None:
        raise ValueError("❌ Tokenizer 缺失")

    batch = glirel_collate_fn(dummy_data, model.tokenizer, all_candidate_labels=candidate_labels, device=device)

    # 🕵️‍♂️ 诊断 2: 检查输入 Batch
    print("\n🕵️‍♂️ [诊断 2] 检查输入 Batch...")
    print(f"   Input IDs Shape: {batch['input_ids'].shape}")
    print(f"   Labels (Text): {batch['labels']}")

    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)

    with torch.no_grad():
        outputs = model(**batch)

    return outputs, batch


# === 4. 主流程 ===
def run_inference():
    print("-" * 50)
    print(f"🚀 启动 SCAGL-V23 深度诊断模式...")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        model = GLiREL.from_pretrained(CHECKPOINT_PATH)
        model.to(device)
        print("✅ 权重加载完毕")

        # Tokenizer 加载逻辑 (你的环境应该是方案 A 或 B)
        try:
            model.tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
        except:
            model.tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")

    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return

    # === 5. 准备测试数据 ===
    # Steve Jobs (0-1), Apple (3-3)
    text_tokens = ["Steve", "Jobs", "founded", "Apple", "in", "1976", "."]
    ner_spans = [[0, 1, "PERSON"], [3, 3, "ORG"]]
    candidate_labels = ["founder", "subsidiary", "born in", "CEO"]

    print(f"\n📝 输入: {' '.join(text_tokens)}")
    print(f"📍 实体: {ner_spans}")

    # === 6. 执行预测与诊断 ===
    try:
        outputs, batch = predict_debug(model, text_tokens, ner_spans, candidate_labels, device)

        # 🕵️‍♂️ 诊断 3: 解析输出
        print("\n🕵️‍♂️ [诊断 3] 解析模型输出...")

        logits = None
        if isinstance(outputs, dict):
            print(f"   Output Keys: {outputs.keys()}")
            if "logits" in outputs:
                logits = outputs["logits"]
            elif "rel_scores" in outputs:
                logits = outputs["rel_scores"]
            else:
                logits = list(outputs.values())[0]
        else:
            logits = outputs

        print(f"   Logits Shape: {logits.shape}")
        print(f"   Logits Raw Values (前5个): {logits.flatten()[:5].cpu().numpy()}")

        scores = torch.sigmoid(logits).cpu().numpy()
        print(f"   Sigmoid Scores Shape: {scores.shape}")

        # 尝试匹配
        # 如果 shape 是 [1, num_pairs, num_classes]
        # 我们这里只有 2 个实体，可能产生的 Pair 有:
        # (Steve->Apple), (Apple->Steve) 以及可能的自环
        # 我们假设 Dimension 1 是 Pair 维度

        final_labels = batch['labels']

        print("\n📊 详细分数矩阵:")
        if len(scores.shape) == 2:  # [Batch, Classes] ?
            for i, score in enumerate(scores[0]):
                print(f"   - Class '{final_labels[i]}': {score:.6f}")
        elif len(scores.shape) == 3:  # [Batch, Pairs, Classes]
            num_pairs = scores.shape[1]
            print(f"   发现 {num_pairs} 个实体对 (Pairs)")
            for p in range(num_pairs):
                print(f"   --- Pair {p} ---")
                for c, label in enumerate(final_labels):
                    val = scores[0, p, c]
                    print(f"     Option: {label:12} | Score: {val:.6f}")

    except Exception as e:
        print(f"❌ 推理过程报错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_inference()