import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL")
SILICONFLOW_CHAT_MODEL = os.getenv("SILICONFLOW_CHAT_MODEL")

if not SILICONFLOW_API_KEY:
    raise ValueError("没有读取到 SILICONFLOW_API_KEY，请检查 .env 文件")

if not SILICONFLOW_CHAT_MODEL:
    raise ValueError("没有读取到 SILICONFLOW_CHAT_MODEL，请检查 .env 文件")

pdf_path = "data/test.pdf"
if not os.path.exists(pdf_path):
    raise ValueError(f"PDF 文件不存在：{os.path.abspath(pdf_path)}")

# 1. 读取 PDF
loader = PyPDFLoader(pdf_path)
docs = loader.load()
print(f"成功读取文档，共 {len(docs)} 页")

# 2. 切分文本
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(docs)
print(f"切分完成，共 {len(chunks)} 个文本块")

# 3. 本地 embedding
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. 构建向量库
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("向量库构建完成")

# 5. SiliconFlow 聊天模型
llm = ChatOpenAI(
    model=SILICONFLOW_CHAT_MODEL,
    api_key=SILICONFLOW_API_KEY,
    base_url=SILICONFLOW_BASE_URL,
    temperature=0
)

# 6. 交互问答
while True:
    question = input("\n请输入你的问题（输入 exit 退出）：").strip()
    if question.lower() == "exit":
        break

    retrieved_docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""
你是一个基于知识库回答问题的助手。
请严格根据下面提供的文档内容回答问题。
如果文档中没有明确答案，就回答：我无法从提供的文档中找到明确答案。

文档内容：
{context}

问题：
{question}
"""

    response = llm.invoke(prompt)
    print("\n回答：")
    print(response.content)