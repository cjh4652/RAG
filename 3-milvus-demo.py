# A.基础代码
from pymilvus import MilvusClient
# 指定Milvus Lite数据库文件路径和名称，注意：本地路径必须以.db结尾
client = MilvusClient("./milvus.db")
# # B.添加向量数据集合
# client.create_collection(
#     collection_name="docs",
#     dimension=4,
# )
# data = [
#     {"id": 1, "vector": [0.1, 0.2, 0.3, 0.4], "text": "python tutorial", "category": "tech"},
#     {"id": 2, "vector": [0.2, 0.1, 0.4, 0.3], "text": "machine learning", "category": "ai"},
#     {"id": 3, "vector": [0.9, 0.1, 0.1, 0.1], "text": "travel notes", "category": "life"},
# ]
# client.insert("docs", data)
# # C.检索数据：向量相似度搜索
# if client.has_collection("docs"):
#     client.load_collection("docs")
#     results = client.search(
#         collection_name="docs",
#         data=[[0.1, 0.2, 0.3, 0.4]], #必须是二维的
#         limit=2,
#         filter="category in ['tech', 'ai']",
#         output_fields=["text", "category"],
#     )
#     print(results)
# else:
#     print("没有找到名为docs的集合")
# D.查询数据：标量字段（元数据）过滤
if client.has_collection("docs"):
    client.load_collection("docs")
    rows = client.query(
        collection_name="docs",
        filter="category == 'life' or category == 'ai'",
        output_fields=["text"],
    )
    print(rows)

client.close()