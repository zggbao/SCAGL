import json
import random
from pathlib import Path

DATA_PATH = "/root/GLiREL-main/data/Wiki-ZSL/wiki_sentence_level.json"
OUTPUT_ROOT = "/root/GLiREL-main/data/Wiki-ZSL/splits"

UNSEEN_SIZES = [5, 10, 15]
SEEDS = [0, 1, 2, 3, 4]     # 5个seed 与 GLiREL 论文一致


def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def group_by_relation(data):
    """按 relation 聚合样本：{rel_id: [instances]}"""
    rel_dict = {}
    for item in data:
        rel = item["relation"]
        rel_dict.setdefault(rel, []).append(item)
    return rel_dict


def split_seen_unseen(relations, unseen_relations):
    """将关系集合分为 seen 与 unseen"""
    seen = [r for r in relations if r not in unseen_relations]
    unseen = unseen_relations
    return seen, unseen


def save_split(path, train, dev, test):
    path.mkdir(parents=True, exist_ok=True)

    with open(path / "train.jsonl", "w", encoding="utf-8") as f:
        for item in train:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(path / "dev.jsonl", "w", encoding="utf-8") as f:
        for item in dev:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(path / "test.jsonl", "w", encoding="utf-8") as f:
        for item in test:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def split_data(data):
    rel_dict = group_by_relation(data)
    all_relations = list(rel_dict.keys())

    print(f"总关系数: {len(all_relations)}")
    print(f"总样本数: {len(data)}")

    for m in UNSEEN_SIZES:
        for seed in SEEDS:
            random.seed(seed)

            # 选择 m 个 unseen relations
            unseen_rel = random.sample(all_relations, m)
            seen_rel = [r for r in all_relations if r not in unseen_rel]

            # 收集数据
            train = []
            dev = []
            test = []

            # seen = 训练 + dev
            for r in seen_rel:
                items = rel_dict[r]
                random.shuffle(items)
                k = max(1, int(0.1 * len(items)))  # 10% 做 dev，不会过少
                dev.extend(items[:k])
                train.extend(items[k:])

            # unseen = test
            for r in unseen_rel:
                test.extend(rel_dict[r])

            # 输出目录
            out_path = Path(OUTPUT_ROOT) / f"unseen_{m}_seed_{seed}"
            save_split(out_path, train, dev, test)

            print(f"[OK] unseen={m}, seed={seed}, train={len(train)}, dev={len(dev)}, test={len(test)}")


if __name__ == "__main__":
    data = load_data()
    split_data(data)
    print("全部划分完成！输出在：", OUTPUT_ROOT)
