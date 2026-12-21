from llama_index.core import SimpleDirectoryReader, Settings, load_index_from_storage, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import VectorStoreIndex
# # 1.加载文档
# documents = SimpleDirectoryReader(
#     input_files=["./file/wiki.txt"]
# ).load_data()
# print(f"成功加载 {len(documents)} 个文档")
# 2. 设置嵌入模型
embed_model = HuggingFaceEmbedding(
    model_name="/Users/will/.cache/modelscope/hub/models/BAAI/bge-small-zh-v1___5",
    device="mps",
)
Settings.embed_model=embed_model

# # 3.创建索引
# index = VectorStoreIndex.from_documents(documents)
# # print(vars(index))
# nodes=index.index_struct.nodes_dict
# for node in nodes:
#     print(node)
#     print("*"*30)


# from llama_index.core.node_parser import SentenceSplitter
# # 默认chunk_size是1024，chunk_overlap是20
# text_splitter = SentenceSplitter(chunk_size=512, chunk_overlap=10)
# nodes = text_splitter.get_nodes_from_documents(documents)
# # 从节点(nodes)中生成索引
# index= VectorStoreIndex(nodes)
# nodes = index.index_struct.nodes_dict
# for node in nodes:
#     print(node)
#     # print("*" * 30)
# index.storage_context.persist(persist_dir="saved")

from llama_index.llms.ollama import Ollama
llm = Ollama(
    model="deepseek-v2:latest",
    request_timeout=300.0
)
# 1. 从存储目录重建存储上下文
storage_context = StorageContext.from_defaults(
    persist_dir="./saved"
)
index = load_index_from_storage(storage_context)
query_engine2 = index.as_query_engine( llm=llm )
print(query_engine2.query("介绍一下黑神话悟空"))
