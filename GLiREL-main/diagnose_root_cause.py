import torch
import os
import sys
import inspect
from transformers import AutoTokenizer, AutoConfig

# === 路径配置 ===
CHECKPOINT_PATH = "/root/GLiREL-main/logs/wiki_zsl/wiki_zsl-2025-12-03__14-33-02/model_9500"
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def diagnose():
    print("🏥 开始 SCAGL 深度体检...")

    # === 1. 检查 Tokenizer 是否正常 (排查致盲原因) ===
    print("\n🔬 [检查 1] Tokenizer 听力测试...")
    try:
        # 尝试加载你的本地 Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)

        t1 = tokenizer("founder")['input_ids']
        t2 = tokenizer("CEO")['input_ids']

        print(f"   单词 'founder' -> ID: {t1}")
        print(f"   单词 'CEO'     -> ID: {t2}")

        if t1 == t2:
            print("   ⚠️ 严重警报: Tokenizer 对不同单词输出了相同的 ID！模型已致盲！")
            print("   👉 原因: 可能是 spm.model 版本不对，或 sentencepiece 库未安装。")
        else:
            print("   ✅ Tokenizer 听力正常 (能区分不同单词)。")

    except Exception as e:
        print(f"   ❌ Tokenizer 加载失败: {e}")

    # === 2. 检查语义知识库 (排查数据源) ===
    print("\n🔬 [检查 2] 语义数据质量检查...")
    try:
        import glirel
        from glirel.model import GLiREL
        from glirel.knowledge_loader import KnowledgeLoader

        # 临时修复 Config 以便加载类
        class DummyConfig:
            model_type = "deberta-v2"

        GLiREL.config_class = DummyConfig

        # 加载 Loader
        loader = KnowledgeLoader("data/relations_enriched.json")
        info_founder = loader.get_semantic_info("founder")
        info_ceo = loader.get_semantic_info("CEO")

        print(f"   'founder' 定义: {info_founder.get('definition', 'NULL')}")
        print(f"   'CEO'     定义: {info_ceo.get('definition', 'NULL')}")

        if info_founder['definition'] == info_ceo['definition']:
            print("   ⚠️ 严重警报: 不同标签的定义完全一样！模型无法通过语义区分。")
        else:
            print("   ✅ 语义定义正常 (内容不同)。")

    except Exception as e:
        print(f"   ❌ 检查失败: {e}")

    # === 3. 提取 forward 源码 (排查逻辑 Bug) ===
    print("\n🔬 [检查 3] 读取 forward 核心逻辑...")
    try:
        from glirel.model import GLiREL
        # 使用 inspect 库直接读取你硬盘上的 model.py 源码
        source = inspect.getsource(GLiREL.forward)
        print("-" * 20 + " forward 源码 " + "-" * 20)
        print(source)  # 打印源码
        print("-" * 50)
    except Exception as e:
        print(f"   ❌ 无法读取源码: {e}")


if __name__ == "__main__":
    diagnose()