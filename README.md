# AI RAG Demo

一个可运行的 RAG（Retrieval-Augmented Generation）示例项目，包含两个入口：
- `test_app.py`：命令行本地测试（固定读取 `data/test.pdf`）
- `streamlit_app.py`：Web 页面文档问答（上传、解析、切分、检索、回答）

## 1. 项目结构

```text
ai-rag-demo/
├─ data/
│  └─ test.pdf
├─ src/
│  ├─ loader.py        # 文档解析
│  ├─ splitter.py      # 文本切分
│  ├─ vector_store.py  # 向量化与检索
│  └─ qa_chain.py      # 基于上下文生成回答
├─ test_app.py         # 本地 PDF CLI 测试入口
├─ streamlit_app.py    # Streamlit Web 入口
├─ requirements.txt
└─ Dockerfile
```

## 2. 环境准备

推荐 Python 3.10+。

### 2.1 Conda 创建环境

```bash
conda create -n ai-rag-demo python=3.10 -y
conda activate ai-rag-demo
```

### 2.2 安装依赖

```bash
pip install -r requirements.txt
```

## 3. 环境变量配置

在项目根目录创建 `.env`，至少提供一组 OpenAI 兼容配置。

### 方案 A：OpenAI

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### 方案 B：SiliconFlow（OpenAI 兼容接口）

```env
SILICONFLOW_API_KEY=your_api_key
SILICONFLOW_BASE_URL=your_base_url
SILICONFLOW_CHAT_MODEL=your_chat_model
EMBEDDING_MODEL=text-embedding-3-small
```

## 4. 两个入口的嵌入策略（你问的重点）

1. `test_app.py`
- 默认使用本地嵌入模型：`BAAI/bge-small-zh-v1.5`（中文检索更稳）
- 目的：避免远端 embedding 模型不兼容导致 400 报错
- 如需改成远端嵌入：

```bash
set USE_LOCAL_EMBEDDING=0
python test_app.py
```

如需自定义本地模型：

```bash
set LOCAL_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
python test_app.py
```

2. `streamlit_app.py`
- 默认使用远端嵌入（`OpenAIEmbeddings`）
- 模型读取：`OPENAI_EMBEDDING_MODEL` 或 `EMBEDDING_MODEL`
- 适合线上/统一 API 配置场景
- 若远端返回 `Model does not exist`，会自动回退到本地嵌入
- 可强制 Web 直接使用本地嵌入：

```bash
set USE_LOCAL_EMBEDDING_WEB=1
set LOCAL_EMBEDDING_MODEL_WEB=BAAI/bge-small-zh-v1.5
streamlit run streamlit_app.py
```

## 5. 运行方式

### 5.1 CLI（本地测试 PDF）

```bash
python test_app.py
```

### 5.2 Web（上传文档问答）

```bash
streamlit run streamlit_app.py
```

默认地址通常为 `http://localhost:8501`。

## 6. 流程与技术

1. 文档上传（仅 Web）
- 方法：`st.file_uploader(...)`
- 技术：Streamlit

2. 文档解析
- PDF：`pypdf.PdfReader` + `page.extract_text()`
- TXT/MD：`decode("utf-8", errors="ignore")`
- 代码：`src/loader.py`

3. 文本切分
- 方法：`RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)`
- 技术：`langchain-text-splitters`
- 代码：`src/splitter.py`

4. 向量化与索引构建
- 本地嵌入：`HuggingFaceEmbeddings`
- 远端嵌入：`OpenAIEmbeddings`
- 索引：`FAISS.from_texts(...)`
- 技术：`langchain-huggingface` / `langchain-openai` / `faiss-cpu`
- 代码：`src/vector_store.py`

5. 检索
- 方法：`similarity_search(question, k=3)`
- 技术：FAISS 相似度检索

6. 回答生成
- 方法：`ChatOpenAI` + 检索上下文拼接
- 代码：`src/qa_chain.py`

## 7. Docker（Web）

```bash
docker build -t ai-rag-demo .
docker run --rm -p 8501:8501 --env-file .env ai-rag-demo
```

## 8. 常见问题

1. `Model does not exist`（400）
- 说明远端 embedding 模型名不可用。
- CLI 可先用默认本地嵌入跑通；Web 请检查 `OPENAI_EMBEDDING_MODEL` / `EMBEDDING_MODEL` 是否为服务端支持的模型名。

2. `No extractable text found`
- PDF 可能是扫描件（图片），需要 OCR。

3. `ModuleNotFoundError`
- 确认已激活正确环境并执行 `pip install -r requirements.txt`。
