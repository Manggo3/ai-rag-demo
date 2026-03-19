import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


def build_vector_store(chunks: list[str]):
    embedding = OpenAIEmbeddings(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.getenv("OPENAI_MODEL"),
    )

    vector_store = FAISS.from_texts(chunks, embedding)
    return vector_store


def search_similar_chunks(vector_store, question: str, k: int = 3):
    return vector_store.similarity_search(question, k=k)