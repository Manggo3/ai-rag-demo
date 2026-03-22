import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


def build_vector_store(
    chunks: list[str],
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    use_local_embedding: bool = False,
    local_embedding_model: str = "BAAI/bge-small-zh-v1.5",
):
    if use_local_embedding:
        embedding = HuggingFaceEmbeddings(
            model_name=local_embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or os.getenv("SILICONFLOW_BASE_URL")
        resolved_model = model or os.getenv("OPENAI_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small"

        embedding = OpenAIEmbeddings(
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            model=resolved_model,
        )

    vector_store = FAISS.from_texts(chunks, embedding)
    return vector_store


def search_similar_chunks(vector_store, question: str, k: int = 5, use_mmr: bool = True):
    if use_mmr:
        fetch_k = max(20, k * 4)
        return vector_store.max_marginal_relevance_search(question, k=k, fetch_k=fetch_k)
    return vector_store.similarity_search(question, k=k)
