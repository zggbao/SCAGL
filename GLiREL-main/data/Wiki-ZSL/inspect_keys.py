import json

# 读取你的文件
with open('wiki_all.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 获取第一条数据
first_item = data[0]

print("=== 第一条数据的字段 (Keys) ===")
print(list(first_item.keys()))

print("\n=== 尝试寻找文本字段 ===")
if 'tokens' in first_item:
    print(f"找到 'tokens'! 类型是: {type(first_item['tokens'])}")
    print(f"前5个token: {first_item['tokens'][:5]}")
elif 'text' in first_item:
    print(f"找到 'text'! 类型是: {type(first_item['text'])}")

print("\n=== 尝试寻找关系字段 ===")
if 'edgeSet' in first_item:
    print("找到 'edgeSet' (可能是 labels 的替代)!")
elif 'labels' in first_item:
    print("找到 'labels'!")