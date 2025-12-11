import json
from tqdm import tqdm


def convert_wikizsl_fixed(input_file, output_file):
    print(f"正在读取原始数据: {input_file} ...")

    with open(input_file, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            print("JSON 解析失败，尝试按行读取 (JSONL)...")
            f.seek(0)
            data = [json.loads(line) for line in f]

    converted_data = []
    success_count = 0

    for doc in tqdm(data, desc="Converting"):
        # 1. 获取文本
        if 'tokens' not in doc:
            continue
        tokenized_text = doc['tokens']

        # 2. 处理实体 (NER)
        ner_list = []
        entity_id_to_mentions = {}

        if 'vertexSet' in doc:
            # 遍历每一个实体条目
            for entity_idx, entity_item in enumerate(doc['vertexSet']):
                current_entity_spans = []

                # --- 关键修复开始：判断是 列表(Nested) 还是 字典(Flat) ---
                mentions_to_process = []
                if isinstance(entity_item, list):
                    # 标准 DocRED: 这是一个 mention 列表
                    mentions_to_process = entity_item
                elif isinstance(entity_item, dict):
                    # 你的数据: 这是一个单一的实体字典
                    mentions_to_process = [entity_item]
                else:
                    continue
                # ----------------------------------------------------

                for mention in mentions_to_process:
                    # 确保是字典
                    if not isinstance(mention, dict): continue

                    if 'tokenpositions' in mention:
                        pos = mention['tokenpositions']
                        if not pos: continue

                        start = pos[0]
                        end = pos[-1]  # [start, end]

                        # 获取类型
                        label = mention.get('type', 'ENTITY')

                        ner_list.append([start, end, label])
                        current_entity_spans.append([start, end])

                # 记录该实体ID对应的所有 mention 位置，供关系抽取使用
                entity_id_to_mentions[entity_idx] = current_entity_spans

        # 3. 处理关系 (edgeSet)
        relations_list = []
        raw_relations = doc.get('edgeSet', [])

        for rel in raw_relations:
            # 兼容各种 key 写法
            head_idx = rel.get('h', rel.get('left', rel.get('head')))
            tail_idx = rel.get('t', rel.get('right', rel.get('tail')))
            label_id = rel.get('r', rel.get('kbID', rel.get('relation')))

            if head_idx is not None and tail_idx is not None and label_id is not None:
                # 确保索引是整数
                try:
                    head_idx = int(head_idx)
                    tail_idx = int(tail_idx)
                except:
                    continue

                if head_idx in entity_id_to_mentions and tail_idx in entity_id_to_mentions:
                    h_spans = entity_id_to_mentions[head_idx]
                    t_spans = entity_id_to_mentions[tail_idx]

                    if h_spans and t_spans:
                        relations_list.append({
                            "head": h_spans[0],  # 取第一个 mention
                            "tail": t_spans[0],
                            "label": str(label_id)
                        })

        # 4. 组装
        if len(tokenized_text) > 0 and (len(ner_list) > 0 or len(relations_list) > 0):
            converted_doc = {
                "tokenized_text": tokenized_text,
                "ner": ner_list,
                "relations": relations_list
            }
            converted_data.append(converted_doc)
            success_count += 1

    print(f"转换完成！成功处理样本数: {success_count}/{len(data)}")
    print(f"结果已保存至: {output_file}")

    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in converted_data:
            f.write(json.dumps(entry) + '\n')


# --- 配置 ---
INPUT_FILE = "wiki_all.json"
OUTPUT_FILE = "glirel_final_train.jsonl"

if __name__ == "__main__":
    convert_wikizsl_fixed(INPUT_FILE, OUTPUT_FILE)