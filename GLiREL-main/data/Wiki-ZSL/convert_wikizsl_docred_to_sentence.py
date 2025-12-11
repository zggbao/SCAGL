import json
from pathlib import Path

INPUT = "/root/GLiREL-main/data/Wiki-ZSL/processed/wiki_sentences.json"
OUTPUT = "/root/GLiREL-main/data/Wiki-ZSL/wiki_sentence_level.json"

Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)

with open(INPUT, "r", encoding="utf-8") as f:
    data = json.load(f)

converted = []
print(f"Loaded {len(data)} sentence-level instances, start converting...")

for i, item in enumerate(data):
    tokens = item["tokens"]

    # h 实体
    h_name, h_qid, h_spans = item["h"]
    # t 实体
    t_name, t_qid, t_spans = item["t"]
    rel = item["relation"]

    # 按 GLiREL 的标准输出格式
    converted.append({
        "tokens": tokens,
        "h": {
            "name": h_name,
            "id": h_qid,
            "pos": h_spans
        },
        "t": {
            "name": t_name,
            "id": t_qid,
            "pos": t_spans
        },
        "relation": rel
    })

    if i % 5000 == 0:
        print(f"Processed {i} instances...")

print(f"Total converted: {len(converted)}")

with open(OUTPUT, "w", encoding="utf-8") as fw:
    json.dump(converted, fw, ensure_ascii=False)

print(f"Saved sentence-level dataset to {OUTPUT}")
