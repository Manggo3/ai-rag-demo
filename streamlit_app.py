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
        or "gpt-4o-mini"
    )
    return api_key, base_url, model


def get_embedding_model_config() -> tuple[str | None, str | None, str]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or os.getenv("SILICONFLOW_BASE_URL")
    model = os.getenv("OPENAI_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small"
    return api_key, base_url, model


def use_local_embedding_for_web() -> bool:
    flag = os.getenv("USE_LOCAL_EMBEDDING_WEB", "0").strip().lower()
    return flag in {"1", "true", "yes"}


def get_local_embedding_model_for_web() -> str:
    return os.getenv("LOCAL_EMBEDDING_MODEL_WEB", "BAAI/bge-small-zh-v1.5")


def init_session_state() -> None:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_file_name" not in st.session_state:
        st.session_state.current_file_name = None
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "embedding_mode" not in st.session_state:
        st.session_state.embedding_mode = "unknown"


def reset_chat() -> None:
    st.session_state.messages = []


def process_uploaded_file(uploaded_file, embedding_api_key: str | None, embedding_base_url: str | None, embedding_model: str):
    text = load_text_from_file(uploaded_file)
    if not text.strip():
        raise ValueError("No extractable text found in the uploaded file.")

    chunks = split_text(text)
    prefer_local = use_local_embedding_for_web()
    local_model = get_local_embedding_model_for_web()

    if prefer_local:
        vector_store = build_vector_store(
            chunks,
            use_local_embedding=True,
            local_embedding_model=local_model,
        )
        return vector_store, chunks, "local"

    try:
        vector_store = build_vector_store(
            chunks,
            api_key=embedding_api_key,
            base_url=embedding_base_url,
            model=embedding_model,
            use_local_embedding=False,
        )
        return vector_store, chunks, "remote"
    except Exception as exc:
        if "Model does not exist" in str(exc):
            vector_store = build_vector_store(
                chunks,
                use_local_embedding=True,
                local_embedding_model=local_model,
            )
            return vector_store, chunks, "local_fallback"
        raise


def render_sources(docs) -> None:
    with st.expander("Retrieved Sources", expanded=False):
        for index, doc in enumerate(docs, start=1):
            st.markdown(f"**Source Chunk {index}**")
            st.write(doc.page_content)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
          --bg: #f4f7fb;
          --panel: #ffffff;
          --text: #0f172a;
          --muted: #4b5563;
          --line: #dbe3ef;
          --brand: #0f4c81;
          --brand-soft: #e8f1fb;
          --ok: #0f766e;
          --warn: #b45309;
        }

        .stApp {
          font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
          background:
            radial-gradient(circle at 0% 0%, #e9f3ff 0%, transparent 35%),
            radial-gradient(circle at 100% 0%, #eef8f4 0%, transparent 35%),
            var(--bg);
          color: var(--text);
        }

        [data-testid="stSidebar"] {
          background: linear-gradient(180deg, #0f1b2d 0%, #14263e 100%);
          border-right: 1px solid #203556;
        }

        [data-testid="stSidebar"] * {
          color: #e7eef9 !important;
        }

        .hero {
          background: linear-gradient(120deg, #0f4c81 0%, #1d6ea6 65%, #2c8bc7 100%);
          border: 1px solid #2f81bb;
          border-radius: 16px;
          padding: 22px 24px;
          color: #f8fbff;
          box-shadow: 0 14px 28px rgba(15, 76, 129, 0.22);
          margin-bottom: 12px;
        }

        .hero h1 {
          margin: 0;
          font-family: "Space Grotesk", "IBM Plex Sans", sans-serif;
          font-size: 34px;
          font-weight: 700;
          letter-spacing: 0.2px;
        }

        .hero p {
          margin: 8px 0 0 0;
          color: #d8ecff;
          font-size: 15px;
        }

        .status-strip {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 12px;
          padding: 10px 12px;
          margin-bottom: 10px;
          color: var(--muted);
        }

        .kpi-card {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 12px;
          padding: 12px 14px;
          min-height: 92px;
          box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
        }

        .kpi-label {
          color: #5b6b82;
          font-size: 12px;
          margin-bottom: 6px;
          text-transform: uppercase;
          letter-spacing: 0.5px;
        }

        .kpi-value {
          color: #0f172a;
          font-weight: 700;
          font-size: 17px;
          word-break: break-word;
        }

        .stChatMessage {
          border-radius: 12px;
          border: 1px solid var(--line);
          background: #fcfdff;
          box-shadow: 0 4px 14px rgba(15, 23, 42, 0.03);
        }

        .stChatMessage [data-testid="stMarkdownContainer"] p {
          line-height: 1.75;
        }

        .stFileUploader {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 12px;
          padding: 8px 10px;
        }

        .stTextInput input, .stChatInput input {
          border-radius: 12px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def mode_label(mode: str) -> str:
    mapping = {
        "remote": "Remote Embedding",
        "local": "Local Embedding",
        "local_fallback": "Local Fallback",
        "unknown": "Not Initialized",
    }
    return mapping.get(mode, mode)


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>RAG Knowledge Assistant</h1>
          <p>Upload documents, retrieve trusted context, and answer with transparent citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(chat_model: str, embedding_model: str) -> None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Current Document</div>
              <div class="kpi-value">{st.session_state.current_file_name or "No file loaded"}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Knowledge Chunks</div>
              <div class="kpi-value">{st.session_state.chunk_count}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Runtime</div>
              <div class="kpi-value">{mode_label(st.session_state.embedding_mode)} | {chat_model}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(f"Embedding model: `{embedding_model}`")


def render_sidebar(chat_api_key: str | None, chat_model: str, embedding_model: str, chat_base_url: str | None) -> None:
    with st.sidebar:
        st.markdown("### Workspace")
        st.markdown(f"**Chat Model**  \n`{chat_model}`")
        st.markdown(f"**Embedding Model**  \n`{embedding_model}`")
        st.markdown(f"**Embedding Mode**  \n`{mode_label(st.session_state.embedding_mode)}`")
        st.markdown(f"**API Key**  \n`{'Loaded' if chat_api_key else 'Missing'}`")
        st.markdown(f"**Base URL**  \n`{chat_base_url or 'Default'}`")
        st.divider()
        st.markdown("### Data Input")
        st.caption("Supported: `pdf`, `txt`, `md`")
        if st.button("Reset Conversation", use_container_width=True):
            reset_chat()
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="RAG Knowledge Assistant", page_icon=":material/hub:", layout="wide")
    init_session_state()
    inject_styles()

    chat_api_key, chat_base_url, chat_model = get_chat_model_config()
    embedding_api_key, embedding_base_url, embedding_model = get_embedding_model_config()

    render_sidebar(
        chat_api_key=chat_api_key,
        chat_model=chat_model,
        embedding_model=embedding_model,
        chat_base_url=chat_base_url,
    )

    render_hero()
    render_kpis(chat_model=chat_model, embedding_model=embedding_model)

    if not chat_api_key:
        st.error("Missing API key. Please set OPENAI_API_KEY or SILICONFLOW_API_KEY in .env.")
        st.stop()

    st.markdown('<div class="status-strip">Step 1: Upload and index your document.</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Knowledge Source", type=["pdf", "txt", "md"], label_visibility="collapsed")

    if uploaded_file is not None and st.session_state.current_file_name != uploaded_file.name:
        with st.spinner("Parsing file, splitting content, and building vector index..."):
            try:
                vector_store, chunks, embedding_mode = process_uploaded_file(
                    uploaded_file,
                    embedding_api_key=embedding_api_key,
                    embedding_base_url=embedding_base_url,
                    embedding_model=embedding_model,
                )
                st.session_state.vector_store = vector_store
                st.session_state.current_file_name = uploaded_file.name
                st.session_state.chunk_count = len(chunks)
                st.session_state.embedding_mode = embedding_mode
                st.session_state.messages = []
                st.success(f"Indexed `{uploaded_file.name}` into {len(chunks)} chunks.")
                if embedding_mode == "local_fallback":
                    st.warning("Remote embedding is unavailable. Switched to local embedding automatically.")
                st.rerun()
            except Exception as exc:
                st.session_state.vector_store = None
                st.error(f"Failed to process file: {exc}")
                st.stop()

    if st.session_state.current_file_name:
        st.markdown(
            f"""
            <div class="status-strip">
              Step 2: Ask questions grounded in your document. Active source:
              <b>{st.session_state.current_file_name}</b> ({st.session_state.chunk_count} chunks)
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Upload a document to start retrieval-augmented Q&A.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    question = st.chat_input("Ask a grounded question, for example: summarize education background with key dates")
    if not question:
        return

    if st.session_state.vector_store is None:
        st.warning("Please upload and process a document first.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence and generating answer..."):
            try:
                docs = search_similar_chunks(st.session_state.vector_store, question, k=5, use_mmr=True)
                answer = answer_question(
                    question=question,
                    docs=docs,
                    api_key=chat_api_key,
                    base_url=chat_base_url,
                    model=chat_model,
                )
                st.markdown(answer)
                render_sources(docs)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": docs,
                    }
                )
            except Exception as exc:
                error_message = f"Failed to answer question: {exc}"
                st.error(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})


if __name__ == "__main__":
    main()
