import torch
import json
import os
from tqdm import tqdm
from transformers import AutoTokenizer, DebertaV2TokenizerFast
from glirel.model import GLiREL

# --- 调优配置 ---
MODEL_PATH = "/root/GLiREL-main/logs/scagl_v24_entity_aware/model_final"
TEST_DATA_PATH = "/root/GLiREL-main/data/val_strict.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 🔥 策略调整：提高门槛，且只取第一
THRESHOLD = 0.75  # 建议尝试 0.5, 0.6, 0.7
TOP_K = 1  # 强制一对实体只预测 1 个关系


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


def evaluate_optimized():
    model, tokenizer = load_local_model()

    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    all_labels = set()
    for item in data:
        for rel in item.get('relations', []):
            all_labels.add(rel['label'])
    candidate_labels = list(all_labels)
    print(f"🎯 候选池: {len(candidate_labels)} 类 | 阈值: {THRESHOLD} | Top-K: {TOP_K}")

    tp = 0
    fp = 0
    fn = 0

    print("⚡ 开始优化评估...")

    for item in tqdm(data, desc="Evaluating"):
        text_tokens = item['tokenized_text']
        text = " ".join(text_tokens)
        ner_list = item['ner']

        # 1. 构建 Gold Set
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

        # 2. Token Mapping (沿用之前修复好的逻辑)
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
                if ome - oms == 0: continue
                if bio_idx == 0: continue
                if oms <= c_start and ome > c_start:
                    t_idx = bio_idx
                    found = True
                    break
            if not found: t_idx = 1
            entity_token_indices.append(t_idx)

        # 3. 构造 Pairs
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

        # 4. 推理
        input_ids_expanded = inputs['input_ids'].expand(num_pairs, -1)
        attention_mask_expanded = inputs['attention_mask'].expand(num_pairs, -1)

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

        # 5. 结算 (优化版：Top-1 Strategy)
        pred_set = set()
        for k, (h_idx, t_idx) in enumerate(valid_pair_map):
            pair_probs = full_probs[k]

            # 🔥 核心改动：只取最高分，且必须超过阈值
            max_score, max_idx = torch.max(pair_probs, dim=0)

            if max_score > THRESHOLD:
                pred_label = candidate_labels[max_idx.item()]
                pred_set.add((h_idx, t_idx, pred_label))
            # 否则视作 "No Relation" (不添加到预测集)

        tp += len(pred_set.intersection(gold_relations))
        fp += len(pred_set - gold_relations)
        fn += len(gold_relations - pred_set)

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    print("\n" + "=" * 40)
    print(f"🏆 SCAGL 优化版成绩单 (Thr={THRESHOLD}, Top-1)")
    print("=" * 40)
    print(f"✅ Precision: {precision:.4f}  <-- 期待这里大幅提升")
    print(f"✅ Recall:    {recall:.4f}")
    print(f"🔥 F1 Score:  {f1:.4f}")
    print("-" * 40)
    print(f"TP: {tp}, FP: {fp}, FN: {fn}")
    print("=" * 40)


if __name__ == "__main__":
    evaluate_optimized()