import json
import random
import os

class KnowledgeLoader:
    def __init__(self, json_path):
        """
        初始化加载语义增强包
        """
        self.data = {}
        if os.path.exists(json_path):
            print(f"📚 正在加载语义知识库: {json_path}")
            with open(json_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
            print(f"✅ 加载完成，包含 {len(self.data)} 个关系。")
        else:
            print(f"⚠️ 警告: 找不到 {json_path}，将不使用语义增强！")

    def get_semantic_info(self, label_pid_or_name):
        """
        根据 ID 或 名字 获取语义信息
        返回字典: {'name': ..., 'definition': ..., ...}
        """
        # 1. 尝试直接匹配
        info = self.data.get(label_pid_or_name)

        # 2. 如果没找到，尝试遍历 value 里的 name (反向查找)
        if not info:
            for pid, content in self.data.items():
                if content['name'] == label_pid_or_name:
                    info = content
                    break

        # 3. ★★★ 修复点：如果还是没找到，返回一个保底的字典，而不是字符串 ★★★
        if not info:
            return {
                "name": label_pid_or_name,
                "definition": f"Relation {label_pid_or_name}", # 简单的默认定义
                "example": "",
                "negatives": []
            }

        # 4. 提取定义
        definition = info.get('definition', '')

        # 5. 提取例句
        examples_raw = info.get('examples', [])
        clean_examples = []
        for ex in examples_raw:
            if isinstance(ex, str):
                clean_examples.append(ex)
            elif isinstance(ex, dict) and 'example' in ex:
                clean_examples.append(ex['example'])

        selected_example = random.choice(clean_examples) if clean_examples else ""

        # 6. 提取负例
        negatives_raw = info.get('negatives', [])
        clean_negatives = []
        for neg in negatives_raw:
            if isinstance(neg, str):
                clean_negatives.append(neg)
            elif isinstance(neg, dict) and 'negative' in neg:
                clean_negatives.append(neg['negative'])

        return {
            "name": info.get('name', label_pid_or_name),
            "definition": definition,
            "example": selected_example,
            "negatives": clean_negatives
        }
