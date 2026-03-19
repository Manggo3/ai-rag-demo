import os

import streamlit as st
from dotenv import load_dotenv

from src.loader import load_text_from_file
from src.qa_chain import answer_question
from src.splitter import split_text
from src.vector_store import build_vector_store, search_similar_chunks

load_dotenv()


def get_chat_model_config() -> tuple[str | None, str | None, str]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or os.getenv("SILICONFLOW_BASE_URL")
    model = (
        os.getenv("OPENAI_CHAT_MODEL")
        or os.getenv("SILICONFLOW_CHAT_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "gpt-3.5-turbo"
    )
    return api_key, base_url, model


def get_embedding_config() -> tuple[str | None, str | None, str]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or os.getenv("SILICONFLOW_BASE_URL")
    model = os.getenv("OPENAI_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small"
    return api_key, base_url, model


def reset_chat() -> None:
    st.session_state.messages = []


st.set_page_config(page_title="AI RAG Demo", page_icon="📄", layout="wide")
st.title("📄 AI RAG Demo")
st.caption("上传文档后，基于文档内容进行简单问答。")

chat_api_key, chat_base_url, chat_model = get_chat_model_config()
embedding_api_key, embedding_base_url, embedding_model = get_embedding_config()

with st.sidebar:
    st.subheader("配置状态")
    st.write(f"Chat Model: `{chat_model}`")
    st.write(f"Embedding Model: `{embedding_model}`")
    st.write(f"API Key: {'已配置' if chat_api_key else '未配置'}")
    st.write(f"Base URL: `{chat_base_url or '默认'}`")
    st.divider()
    st.markdown("支持上传 `pdf` / `txt` / `md` 文件。")
    if st.button("清空对话"):
        reset_chat()
        st.rerun()

if not chat_api_key:
    st.error("未检测到 API Key，请在 `.env` 中配置 `OPENAI_API_KEY` 或 `SILICONFLOW_API_KEY`。")
    st.stop()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_file_name" not in st.session_state:
    st.session_state.current_file_name = None

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

uploaded_file = st.file_uploader("上传知识文档", type=["pdf", "txt", "md"])

if uploaded_file is not None and st.session_state.current_file_name != uploaded_file.name:
    with st.spinner("正在解析文档并构建向量索引..."):
        try:
            text = load_text_from_file(uploaded_file)
            chunks = split_text(text)
            vector_store = build_vector_store(
                chunks,
                api_key=embedding_api_key,
                base_url=embedding_base_url,
                model=embedding_model,
            )

            st.session_state.vector_store = vector_store
            st.session_state.current_file_name = uploaded_file.name
            st.session_state.chunk_count = len(chunks)
            st.session_state.messages = []
            st.success(f"文档已加载：{uploaded_file.name}，共切分为 {len(chunks)} 个片段。")
        except Exception as exc:
            st.session_state.vector_store = None
            st.error(f"文档处理失败：{exc}")
            st.stop()

if st.session_state.current_file_name:
    st.info(
        f"当前文档：{st.session_state.current_file_name} | "
        f"文本片段数：{st.session_state.chunk_count}"
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("参考片段"):
                for index, source in enumerate(message["sources"], start=1):
                    st.markdown(f"**片段 {index}**")
                    st.write(source)

question = st.chat_input("请输入你的问题")

if question:
    if st.session_state.vector_store is None:
        st.warning("请先上传文档。")
    else:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("正在生成回答..."):
                try:
                    docs = search_similar_chunks(st.session_state.vector_store, question, k=3)
                    answer = answer_question(
                        question=question,
                        docs=docs,
                        api_key=chat_api_key,
                        base_url=chat_base_url,
                        model=chat_model,
                    )
                    sources = [doc.page_content for doc in docs]
                    st.markdown(answer)
                    with st.expander("参考片段"):
                        for index, source in enumerate(sources, start=1):
                            st.markdown(f"**片段 {index}**")
                            st.write(source)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )
                except Exception as exc:
                    error_message = f"生成回答失败：{exc}"
                    st.error(error_message)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_message,
                        }
                    )
