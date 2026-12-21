# A.基础代码
import chromadb
from sentence_transformers import SentenceTransformer
# 1. 初始化客户端，并指定数据持久化路径
client = chromadb.PersistentClient(path="./chdb")
# 2. 创建一个数据集（Collection），相当于传统数据库中的“表”
collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"}  # 指定相似度计算方法为余弦相似度
)
# 3. 准备一个嵌入模型，用于将文本转换为向量
embed_model= SentenceTransformer("/Users/will/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5")
# # B.添加向量数据
# # 1.准备文档数据
# documents = [
#     "Chroma是一个开源的向量数据库。",
#     "它专为AI应用设计，提供高效的相似性搜索。",
#     "LlamaIndex可以与Chroma无缝集成。"
# ]
# # 2.准备元数据（用于过滤），以及其他必要信息
# metadatas = [
#     {"source": "docs", "topic": "chroma"},
#     {"source": "docs", "topic": "chroma"},
#     {"source": "tutorial", "topic": "llamaindex"}
# ]
# ids = ["doc1", "doc2", "doc3"]
# # 3.生成文本的向量嵌入
# embeddings = embed_model.encode(documents).tolist()
# # 4.将数据添加到集合中
# collection.add(
#     ids=ids,
#     documents=documents,
#     embeddings=embeddings,
#     metadatas=metadatas
# )
# C.检索数据
# 搜索与“向量数据库”最相近的文档
query_text = "向量数据库"
query_embedding = embed_model.encode([query_text]).tolist()
results = collection.query(
    query_embeddings=query_embedding,
    n_results=2,  # 返回前2个最相似的结果
    # where={"topic": "chroma"}  # 可选，根据元数据进行过滤
)
for doc, score in zip(results['documents'][0], results['distances'][0]):
    print(f"文档: {doc}\n相似度得分: {1 - score}\n")  # 距离转相似度
# # D.更新数据
# # 更新 id 为 "doc2" 的文档内容
# new_text = "Chroma是一个开发者友好的向量数据库。"
# new_embedding = embed_model.encode([new_text]).tolist()
# collection.update(
#     ids=["doc2"],
#     documents=[new_text],
#     embeddings=new_embedding
# )
# # E.删除数据
# # 根据 id 删除文档
# collection.delete(ids=["doc2"])
# # F.获取数据
# # 获取特定 id 的文档
# items = collection.get(ids=["doc1", "doc3"])