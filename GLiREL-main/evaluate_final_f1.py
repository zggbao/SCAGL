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
THRESHOLD = 0.5  # 置信度阈值


def load_local_model():
    print(f"🚀 Loading model from: {MODEL_PATH}")
    model = GLiREL.from_pretrained(MODEL_PATH, local_files_only=True)
    model.to(DEVICE)
    model.eval()

    print("🔧 Loading tokenizer...")
    try:
        tokenizer = DebertaV2TokenizerFast.from_pretrained(MODEL_PATH, local_files_only=True)
    except:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

    return model, tokenizer


def evaluate_exact_f1():
    model, tokenizer = load_local_model()

    # 1. 读取数据
    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    # 2. 收集 Candidate Labels
    all_labels = set()
    for item in data:
        for rel in item.get('relations', []):
            all_labels.add(rel['label'])
    candidate_labels = list(all_labels)
    print(f"🎯 Candidate Relations Pool: {len(candidate_labels)} types")

    # 3. 统计变量
    tp = 0
    fp = 0
    fn = 0

    print("⚡ Starting Exact F1 Evaluation (Pair-wise Batching)...")

    # 逐条推理
    for item in tqdm(data, desc="Evaluating"):
        text_tokens = item['tokenized_text']
        text = " ".join(text_tokens)
        ner_list = item['ner']

        # 建立 Gold Relations 集合
        gold_relations = set()
        ner_map = {(tuple(span[:2])): i for i, span in enumerate(ner_list)}

        for rel in item['relations']:
            h_pos = tuple(rel['head']['position'])
            t_pos = tuple(rel['tail']['position'])
            if h_pos in ner_map and t_pos in ner_map:
                gold_relations.add((ner_map[h_pos], ner_map[t_pos], rel['label']))

        if len(ner_list) < 2:
            continue

        # --- 构造模型输入 ---
        inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True).to(DEVICE)
        offset_mapping = inputs.pop("offset_mapping")[0].cpu().numpy()

        # 预计算 Token Spans
        raw_token_spans = []
        curr = 0
        for t in text_tokens:
            raw_token_spans.append((curr, curr + len(t)))
            curr += len(t) + 1

        entity_token_indices = []
        for i, span in enumerate(ner_list):
            w_start, w_end, _ = span
            c_start = raw_token_spans[w_start][0]

            # Find in BERT tokens
            t_idx = 0
            for bio_idx, (oms, ome) in enumerate(offset_mapping):
                if oms == c_start:
                    t_idx = bio_idx
                    break
            entity_token_indices.append(t_idx)

        # 生成 Pairs
        span_idxs_list = []
        valid_pair_map = []

        for i in range(len(ner_list)):
            for j in range(len(ner_list)):
                if i == j: continue
                h_token = entity_token_indices[i]
                t_token = entity_token_indices[j]

                # 关键修正：每个 Pair 作为一个独立的 Batch Item
                # 格式：[[h, h], [t, t]]
                span_idxs_list.append([[h_token, h_token], [t_token, t_token]])
                valid_pair_map.append((i, j))

        if not span_idxs_list:
            continue

        # 转换为 Tensor [Num_Pairs, 2, 2]
        # 注意：这里我们不再 unsqueeze(0) 增加 batch 维度
        # 而是直接把 Num_Pairs 当作 Batch Size
        span_idx_batch = torch.tensor(span_idxs_list).to(DEVICE)
        num_pairs = span_idx_batch.shape[0]

        # 扩展 Input IDs 以匹配 Pairs 数量
        # [1, Seq_Len] -> [Num_Pairs, Seq_Len]
        input_ids_expanded = inputs['input_ids'].expand(num_pairs, -1)
        attention_mask_expanded = inputs['attention_mask'].expand(num_pairs, -1)

        # --- 模型推理 (Mini-batching 防止显存溢出) ---
        mini_batch_size = 32  # 调整此值以适应显存

        all_probs = []

        with torch.no_grad():
            for k in range(0, num_pairs, mini_batch_size):
                b_span = span_idx_batch[k: k + mini_batch_size]
                b_input_ids = input_ids_expanded[k: k + mini_batch_size]
                b_att_mask = attention_mask_expanded[k: k + mini_batch_size]

                outputs = model(
                    input_ids=b_input_ids,
                    attention_mask=b_att_mask,
                    labels=candidate_labels,
                    span_idx=b_span
                )
                # logits: [Batch, Num_Candidates] (因为 Batch=Pairs)
                logits = outputs['logits']
                probs = torch.sigmoid(logits)
                all_probs.append(probs)

        # 合并所有 Mini-batch 结果
        full_probs = torch.cat(all_probs, dim=0)  # [Total_Pairs, Num_Candidates]

        # --- 结算分数 ---
        pred_set = set()

        # 遍历每个 Pair 的预测结果
        for k, (h_idx, t_idx) in enumerate(valid_pair_map):
            pair_probs = full_probs[k]
            pred_indices = (pair_probs > THRESHOLD).nonzero(as_tuple=False).view(-1)

            for pid in pred_indices:
                pred_label = candidate_labels[pid.item()]
                pred_set.add((h_idx, t_idx, pred_label))

        # 集合运算
        tp += len(pred_set.intersection(gold_relations))
        fp += len(pred_set - gold_relations)
        fn += len(gold_relations - pred_set)

    # 4. 最终计算
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    print("\n" + "=" * 40)
    print("🏆 SCAGL V24 最终评估结果")
    print("=" * 40)
    print(f"✅ Precision: {precision:.4f}")
    print(f"✅ Recall:    {recall:.4f}")
    print(f"🔥 F1 Score:  {f1:.4f}")
    print("-" * 40)
    print(f"Tp: {tp}, Fp: {fp}, Fn: {fn}")
    print("=" * 40)


if __name__ == "__main__":
    evaluate_exact_f1()