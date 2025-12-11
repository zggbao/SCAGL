import torch
import json
import os
from tqdm import tqdm
from transformers import AutoTokenizer, DebertaV2TokenizerFast
from glirel.model import GLiREL

# --- 配置 ---
MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"
TEST_DATA_PATH = "/root/GLiREL-main/data/val_strict.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.3  # 🔥 降级阈值：从 0.5 降到 0.3，适应 Zero-Shot 的不确定性


def load_local_model():
    print(f"🚀 Loading model from: {MODEL_PATH}")
    model = GLiREL.from_pretrained(MODEL_PATH, local_files_only=True)
    model.to(DEVICE)
    model.eval()

    try:
        tokenizer = DebertaV2TokenizerFast.from_pretrained(MODEL_PATH, local_files_only=True)
    except:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

    return model, tokenizer


def evaluate_exact_f1():
    model, tokenizer = load_local_model()

    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    # 收集 Candidate Labels
    all_labels = set()
    for item in data:
        for rel in item.get('relations', []):
            all_labels.add(rel['label'])
    candidate_labels = list(all_labels)
    print(f"🎯 候选关系库: {len(candidate_labels)} 类")

    tp = 0
    fp = 0
    fn = 0

    print(f"⚡ 开始评估 (Threshold={THRESHOLD}, Ignoring Special Tokens)...")

    debug_limit = 5  # 只打印前5个样本的调试信息

    for batch_idx, item in enumerate(tqdm(data, desc="Evaluating")):
        text_tokens = item['tokenized_text']
        text = " ".join(text_tokens)
        ner_list = item['ner']

        # 构建 Gold 集合
        gold_relations = set()
        ner_map = {(tuple(span[:2])): i for i, span in enumerate(ner_list)}
        for rel in item['relations']:
            h_pos = tuple(rel['head']['position'])
            t_pos = tuple(rel['tail']['position'])
            if h_pos in ner_map and t_pos in ner_map:
                gold_relations.add((ner_map[h_pos], ner_map[t_pos], rel['label']))

        if len(ner_list) < 2: continue

        inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True).to(DEVICE)
        offset_mapping = inputs.pop("offset_mapping")[0].cpu().numpy()

        # --- 核心修正：更健壮的 Token 映射逻辑 ---
        raw_token_spans = []
        curr = 0
        for t in text_tokens:
            raw_token_spans.append((curr, curr + len(t)))
            curr += len(t) + 1

        entity_token_indices = []
        for i, span in enumerate(ner_list):
            w_start, w_end, _ = span
            c_start = raw_token_spans[w_start][0]

            t_idx = 0
            found = False
            for bio_idx, (oms, ome) in enumerate(offset_mapping):
                # 🔥 关键：跳过 [CLS], [SEP] 等长度为0或特殊的 token
                if ome - oms == 0: continue
                if bio_idx == 0: continue  # 强制跳过 index 0 (通常是 CLS)

                # 只要 Token 包含实体的起始字符，就命中
                if oms <= c_start and ome > c_start:
                    t_idx = bio_idx
                    found = True
                    break

            # 如果没找到（极其罕见），回退到 1 而不是 0
            if not found: t_idx = 1
            entity_token_indices.append(t_idx)

        # 打印调试信息 (确保不再全是 0)
        if batch_idx < debug_limit:
            print(f"\n[Debug Batch {batch_idx}] Entity Indices: {entity_token_indices}")

        # 生成 Pairs
        span_idxs_list = []
        valid_pair_map = []
        for i in range(len(ner_list)):
            for j in range(len(ner_list)):
                if i == j: continue
                h = entity_token_indices[i]
                t = entity_token_indices[j]
                span_idxs_list.append([[h, h], [t, t]])
                valid_pair_map.append((i, j))

        if not span_idxs_list: continue

        span_idx_batch = torch.tensor(span_idxs_list).to(DEVICE)
        num_pairs = span_idx_batch.shape[0]

        # 扩展输入
        input_ids_expanded = inputs['input_ids'].expand(num_pairs, -1)
        attention_mask_expanded = inputs['attention_mask'].expand(num_pairs, -1)

        # 推理
        mini_batch = 32
        all_probs = []
        with torch.no_grad():
            for k in range(0, num_pairs, mini_batch):
                out = model(
                    input_ids=input_ids_expanded[k: k + mini_batch],
                    attention_mask=attention_mask_expanded[k: k + mini_batch],
                    labels=candidate_labels,
                    span_idx=span_idx_batch[k: k + mini_batch]
                )
                all_probs.append(torch.sigmoid(out['logits']))

        full_probs = torch.cat(all_probs, dim=0)

        # 结算
        pred_set = set()
        for k, (h_idx, t_idx) in enumerate(valid_pair_map):
            pair_probs = full_probs[k]

            # 策略：除了阈值，也可以取 Top-1
            # 这里使用简单的 Threshold 过滤
            pred_indices = (pair_probs > THRESHOLD).nonzero(as_tuple=False).view(-1)

            for pid in pred_indices:
                pred_label = candidate_labels[pid.item()]
                pred_set.add((h_idx, t_idx, pred_label))

        # 集合运算
        tp += len(pred_set.intersection(gold_relations))
        fp += len(pred_set - gold_relations)
        fn += len(gold_relations - pred_set)

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    print("\n" + "=" * 40)
    print(f"🏆 SCAGL 最终成绩单 (Threshold={THRESHOLD})")
    print("=" * 40)
    print(f"✅ Precision: {precision:.4f}")
    print(f"✅ Recall:    {recall:.4f}")
    print(f"🔥 F1 Score:  {f1:.4f}")
    print("-" * 40)
    print(f"TP: {tp} (正确预测)")
    print(f"FP: {fp} (误报)")
    print(f"FN: {fn} (漏报)")
    print("=" * 40)


if __name__ == "__main__":
    evaluate_exact_f1()