from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama
# 1.设置嵌入模型：同前，代码略
embed_model = HuggingFaceEmbeddings(
model_name="/Users/will/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5",
    model_kwargs={'device': 'mps'},
    encode_kwargs={'normalize_embeddings': True}
)
# 2.设置生成模型：同前，代码略
llm = ChatOllama(
    model="deepseek-v2:latest",  # Ollama使用的模型名称
    temperature=0.7,        # 控制输出的随机性
    max_tokens=2048       # 最大输出长度
)
# 3.读取文档：同前，代码略
loader = TextLoader("file/云冈石窟.txt")
documents = loader.load()
# 4.文档分块：同前，代码略
separators = ["\n\n", "。", "，", " "]
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=20,
    separators=separators
)
chunks = text_splitter.split_documents(documents)

# 5.创建向量存储
vector_store = InMemoryVectorStore(embed_model)
vector_store.add_documents(chunks)
# 6.生成提取器
retriever=vector_store.as_retriever()
# 7.将提取器和LLM连接，形成QA链
qa_chain = RetrievalQA.from_chain_type(
	llm=llm,
	retriever=retriever
)
# 8.提问与回答
question = "云冈石窟在哪里"
answer = qa_chain.invoke(question)
print(answer)