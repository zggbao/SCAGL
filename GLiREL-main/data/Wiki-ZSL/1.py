import json

path = "/root/GLiREL-main/data/Wiki-ZSL/wiki_all.json"

with open(path, "r", encoding="utf8") as f:
    data = json.load(f)

print("Type of item:", type(data[0]))
print("Keys:", data[0].keys())

print("\nvertexSet sample:")
print(data[0]["vertexSet"][:3])   # 打印前三个实体

print("\nFirst entity info:")
print(type(data[0]["vertexSet"][0]))   # 查看是 list? dict? string?
print(data[0]["vertexSet"][0])
