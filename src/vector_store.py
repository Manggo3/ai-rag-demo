import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


def build_vector_store(
    chunks: list[str],
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
):
    embedding = OpenAIEmbeddings(
        api_key=api_key or os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY"),
        base_url=base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or os.getenv("SILICONFLOW_BASE_URL"),
        model=model or os.getenv("OPENAI_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small",
    )

    vector_store = FAISS.from_texts(chunks, embedding)
    return vector_store


def search_similar_chunks(vector_store, question: str, k: int = 3):
    return vector_store.similarity_search(question, k=k)
