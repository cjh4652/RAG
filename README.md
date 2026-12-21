# RAG 检索增强生成示例

本项目是一组 RAG（检索增强生成）学习示例。它演示如何加载和切分文本、生成向量、检索相关内容，并在部分示例中结合本地大语言模型回答问题。各脚本分别探索不同的框架和向量存储方式，并非一个完整的 Web 应用。

## 主要内容

项目涵盖文档索引与检索问答、中文文本向量化、相似度检索与元数据过滤，并对比内存向量存储、Milvus Lite 和 Chroma 的使用方式。

## 技术栈

Python、LlamaIndex、LangChain、Sentence Transformers、Chroma、Milvus Lite 和 Ollama。

## 项目结构

| 文件 | 说明 |
| --- | --- |
| `1-llama-index.py` | LlamaIndex 文档索引、持久化与 Ollama 问答示例 |
| `2-lang-memory.py` | LangChain 文档切分、内存向量检索与问答示例 |
| `3-milvus-demo.py` | Milvus Lite 集合、向量检索和过滤查询示例 |
| `4-chroma-demo.py` | Chroma 本地持久化、向量查询和数据操作示例 |
| `chroma_rag_demo.py` | 中文文本向量化、Chroma 存储、相似度检索与元数据过滤示例 |
| `file/` | 示例文本资料 |

## 运行示例

在项目根目录中准备 Python 环境。以 Chroma 检索示例为例，安装所需依赖并运行：

```bash
pip install chromadb sentence-transformers
python chroma_rag_demo.py
```

首次运行会通过脚本中指定的 Hugging Face 镜像下载 `BAAI/bge-small-zh-v1.5` 模型，并将 Chroma 数据保存到 `./chroma_db`。该示例演示检索，不调用大语言模型。

其他脚本需按各自导入安装 LlamaIndex、LangChain、pymilvus 等依赖。问答示例使用 Ollama 的 `deepseek-v2:latest`，需先准备相应服务和模型。

部分脚本写有原环境的绝对模型路径或 `mps` 设备设置，运行前请按本机环境调整。`1-llama-index.py` 读取已保存的索引；Milvus 和 Chroma 基础示例中的建库、写入代码部分处于注释状态，需按需初始化数据后再查询。本仓库不包含这些本地数据库或索引。

## 许可证

本项目原创代码以 MIT 许可证发布，详见 [LICENSE](LICENSE)。第三方材料（包括第三方模型和数据）请遵循各自的许可或授权，本项目不对其重新授权。
