# ========== 1. 国内镜像配置（解决 huggingface 超时）==========
import os
# 关键：设置国内镜像，必须在导入 sentence_transformers 前执行
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

# ========== 2. 导入库 ==========
import chromadb
from sentence_transformers import SentenceTransformer

# ========== 3. 初始化 Chroma 持久化客户端 ==========
# 数据会保存在当前目录的 ./chroma_db 文件夹，重启不丢失
client = chromadb.PersistentClient(path="./chroma_db")

# 创建/获取集合（类比数据库表），指定余弦相似度
collection = client.get_or_create_collection(
    name="class_demo_docs",
    metadata={"hnsw:space": "cosine"}  # 余弦相似度
)

# ========== 4. 加载中文嵌入模型（国内镜像自动下载）==========
# 首次运行自动从镜像下载 BGE 小模型（中文友好，约100MB）
embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
print("✅ 嵌入模型加载完成")

# ========== 5. 数据存储：文档、元数据、ID ==========
# 示例文档（课堂示例风格）
documents = [
    "黑神话：悟空是一款以西游记为背景的国产单机动作游戏，画面精美，玩法硬核。",
    "云冈石窟位于山西省大同市，是中国三大石窟之一，拥有千年佛教艺术历史。",
    "Chroma 是轻量级开源向量数据库，支持本地持久化，适合快速搭建 RAG 应用。",
    "向量数据库通过向量相似度检索实现语义搜索，是大模型知识库的核心组件。"
]

# 元数据（用于过滤查询）
metadatas = [
    {"category": "game", "source": "class_example"},
    {"category": "scenic", "source": "class_example"},
    {"category": "tech", "source": "class_example"},
    {"category": "tech", "source": "class_example"}
]

# 唯一ID（必须唯一）
ids = ["doc_001", "doc_002", "doc_003", "doc_004"]

# 生成向量
embeddings = embed_model.encode(documents).tolist()

# 存入 Chroma
collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)
print("✅ 数据存储完成，共存入 {} 条文档".format(len(documents)))

# ========== 6. 数据查询 1：语义相似度查询（核心）==========
print("\n===== 语义相似度查询（查询：介绍一下黑神话悟空）=====")
query_text = "介绍一下黑神话悟空"
query_emb = embed_model.encode([query_text]).tolist()

# 检索 top-2 最相似
results = collection.query(
    query_embeddings=query_emb,
    n_results=2,
    include=["documents", "metadatas", "distances"]
)

# 打印结果
for i in range(len(results["documents"][0])):
    print(f"\n【结果 {i+1}】")
    print(f"文档内容：{results['documents'][0][i]}")
    print(f"元数据：{results['metadatas'][0][i]}")
    print(f"相似度：{1 - results['distances'][0][i]:.4f}")

# ========== 7. 数据查询 2：元数据过滤查询（按类别筛选）==========
print("\n===== 元数据过滤查询（仅查 tech 分类）=====")
filter_results = collection.query(
    query_embeddings=query_emb,
    n_results=3,
    where={"category": "tech"}  # 过滤条件
)

for i in range(len(filter_results["documents"][0])):
    print(f"文档：{filter_results['documents'][0][i]}")
    print(f"相似度：{1 - filter_results['distances'][0][i]:.4f}\n")

# ========== 8. 拓展：按ID精准查询、更新、删除（课堂扩展）==========
print("===== 按ID精准查询（doc_002）=====")
get_result = collection.get(ids=["doc_002"])
print(f"ID: doc_002 内容：{get_result['documents'][0]}")

# 更新文档
new_content = "云冈石窟坐落于山西大同，是世界文化遗产，佛教石窟艺术的杰出代表。"
new_emb = embed_model.encode([new_content]).tolist()
collection.update(
    ids=["doc_002"],
    documents=[new_content],
    embeddings=new_emb
)
print("\n✅ 已更新 doc_002 文档")

# 删除文档（示例，注释掉避免误删）
# collection.delete(ids=["doc_004"])
# print("\n✅ 已删除 doc_004 文档")

print("\n🎉 所有功能执行完毕！")
