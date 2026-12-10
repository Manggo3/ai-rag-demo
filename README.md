<div align="center">

# AI RAG Demo · 智能文档问答

**基于检索增强生成（RAG）的轻量级文档知识问答应用**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF)
![Streamlit](https://img.shields.io/badge/Streamlit-Web-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Deployment-2496ED?logo=docker&logoColor=white)

[项目简介](#项目简介) · [技术架构](#技术架构) · [快速开始](#快速开始) · [部署](#docker-部署)

</div>

---

## 项目简介

本项目实现从文档解析、文本切分、向量索引、语义检索到大模型回答生成的完整 RAG 流程，提供 Streamlit Web 交互页面和命令行测试入口，适用于文档知识问答原型与 RAG 技术验证。

| 核心功能 | 实现 |
| :--- | :--- |
| 文档上传与解析 | PDF、TXT、Markdown |
| 文本切分 | RecursiveCharacterTextSplitter |
| 向量化 | 本地 Hugging Face / BGE 或 OpenAI 兼容 Embedding |
| 向量检索 | FAISS，支持相似度检索与 MMR |
| 回答生成 | OpenAI 兼容聊天模型，基于检索上下文回答 |
| 可解释展示 | 展示检索文本片段，辅助核查答案 |
| 交互与部署 | Streamlit Web、CLI、Docker |

## 技术架构

```mermaid
flowchart TD
    A["PDF / TXT / Markdown"] --> B["文档解析"]
    B --> C["文本切分"]
    C --> D["本地或远程 Embedding"]
    D --> E[("FAISS 向量索引")]
    Q["用户问题"] --> F["语义检索 / MMR"]
    E --> F
    F --> G["检索上下文 + Prompt"]
    Q --> G
    G --> H["OpenAI 兼容 LLM"]
    H --> I["回答"]
    F --> J["检索片段展示"]
```

回答提示要求模型优先依据检索上下文，并在信息不足时说明不确定性；这一约束不保证消除幻觉。

## 快速开始

推荐 Python 3.10+。

```bash
git clone https://github.com/Manggo3/ai-rag-demo.git
cd ai-rag-demo
conda create -n ai-rag-demo python=3.10 -y
conda activate ai-rag-demo
pip install -r requirements.txt
```

### 配置模型

在项目根目录创建 `.env`（不要提交实际密钥）。

OpenAI 配置示例：

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

或选择 SiliconFlow 兼容接口：

```dotenv
SILICONFLOW_API_KEY=your_api_key
SILICONFLOW_BASE_URL=your_base_url
SILICONFLOW_CHAT_MODEL=your_chat_model
EMBEDDING_MODEL=your_supported_embedding_model
```

模型名称及访问权限以实际供应商配置为准。首次加载本地嵌入模型可能需要下载权重。

### Web 文档问答

```bash
streamlit run streamlit_app.py
```

访问 [http://localhost:8501](http://localhost:8501)，上传文档，等待构建索引，再输入问题并查看答案和检索片段。

### CLI 测试

```bash
python test_app.py
```

CLI 默认读取 `data/test.pdf`，可替换为自己的测试文件；输入 `exit` 退出。

### 本地与远程嵌入

| 配置项 | 默认值及用途 |
| :--- | :--- |
| `USE_LOCAL_EMBEDDING` | 1，CLI 默认本地嵌入；0 切换远程 |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` |
| `USE_LOCAL_EMBEDDING_WEB` | 0，Web 默认远程；1 切换本地 |
| `LOCAL_EMBEDDING_MODEL_WEB` | `BAAI/bge-small-zh-v1.5` |
| `OPENAI_EMBEDDING_MODEL` / `EMBEDDING_MODEL` | 远程向量模型名称 |

以上可直接配置在 `.env`。Web 对指定的远程模型不可用错误提供本地回退机制。本地嵌入仅表示向量化在本地执行，回答生成仍需调用所配置的大模型接口。

## Docker 部署

```bash
docker build -t ai-rag-demo .
docker run --rm -p 8501:8501 --env-file .env ai-rag-demo
```

镜像基于 Python 3.11，默认启动 Streamlit Web 服务。

## 项目结构

```text
ai-rag-demo/
├── data/
│   └── test.pdf
├── src/
│   ├── loader.py        # 文档解析
│   ├── splitter.py      # 文本切分
│   ├── vector_store.py  # 向量索引与检索
│   └── qa_chain.py      # 基于上下文的回答生成
├── streamlit_app.py     # Web 应用
├── test_app.py          # CLI 测试入口
├── requirements.txt
└── Dockerfile
```

## 常见问题

| 问题 | 建议 |
| :--- | :--- |
| Model does not exist | 检查模型名称或使用本地 Embedding |
| No extractable text found | 扫描 PDF 需要先进行 OCR，当前解析器不包含 OCR |
| ModuleNotFoundError | 激活正确环境并安装依赖 |
| 回答缺少依据 | 检查原文及检索片段，调整问题或切分检索策略 |

## 数据与使用边界

本项目是 RAG 工程示例，当前未宣称具备生产级多租户、权限管理或持续知识库能力。远程 Embedding 会发送文档文本，聊天模型接口会接收检索上下文和问题；请勿上传无授权的个人或商业敏感信息。真实 API 密钥应保存在本地环境变量中。

---

<div align="center">

**Retrieval · Augmentation · Generation**

</div>
