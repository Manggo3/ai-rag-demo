import os

from dotenv import load_dotenv

from src.qa_chain import answer_question
from src.splitter import split_text
from src.vector_store import build_vector_store, search_similar_chunks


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


def get_embedding_config() -> tuple[str | None, str | None, str]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or os.getenv("SILICONFLOW_BASE_URL")
    model = os.getenv("OPENAI_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small"
    return api_key, base_url, model


def use_local_embedding() -> bool:
    # Default to local embeddings in CLI mode to avoid provider model mismatch.
    flag = os.getenv("USE_LOCAL_EMBEDDING", "1").strip().lower()
    return flag not in {"0", "false", "no"}


def get_local_embedding_model() -> str:
    return os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")


def load_local_pdf_as_text(path: str) -> str:
    # Reuse loader path by creating a binary file-like object with a .name attribute.
    from io import BytesIO

    from src.loader import load_text_from_file

    with open(path, "rb") as f:
        data = f.read()

    file_obj = BytesIO(data)
    file_obj.name = os.path.basename(path)
    return load_text_from_file(file_obj)


def main() -> None:
    load_dotenv()

    chat_api_key, chat_base_url, chat_model = get_chat_model_config()
    embedding_api_key, embedding_base_url, embedding_model = get_embedding_config()

    if not chat_api_key:
        raise ValueError(
            "Missing API key. Please set OPENAI_API_KEY or SILICONFLOW_API_KEY in .env."
        )

    pdf_path = os.path.join("data", "test.pdf")
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Local test PDF not found: {os.path.abspath(pdf_path)}")

    print(f"[1/4] Loading local PDF: {pdf_path}")
    text = load_local_pdf_as_text(pdf_path)
    if not text.strip():
        raise ValueError("No extractable text found in data/test.pdf.")

    print("[2/4] Splitting text into chunks...")
    chunks = split_text(text)
    print(f"Built {len(chunks)} chunks.")

    print("[3/4] Building vector store...")
    local_embedding = use_local_embedding()
    local_embedding_model = get_local_embedding_model()
    vector_store = build_vector_store(
        chunks,
        api_key=embedding_api_key,
        base_url=embedding_base_url,
        model=embedding_model,
        use_local_embedding=local_embedding,
        local_embedding_model=local_embedding_model,
    )

    print(
        f"[4/4] Ready. Chat model={chat_model}, embedding mode={'local' if local_embedding else 'remote'} "
        f"(local model={local_embedding_model}, remote model={embedding_model}). "
        "Type your question, or 'exit' to quit."
    )

    while True:
        question = input("\nQuestion> ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        docs = search_similar_chunks(vector_store, question, k=5, use_mmr=True)
        answer = answer_question(
            question=question,
            docs=docs,
            api_key=chat_api_key,
            base_url=chat_base_url,
            model=chat_model,
        )

        print("\nAnswer:")
        print(answer)

        print("\nRetrieved context:")
        for i, doc in enumerate(docs, start=1):
            snippet = doc.page_content.replace("\n", " ").strip()
            if len(snippet) > 220:
                snippet = f"{snippet[:220]}..."
            print(f"[{i}] {snippet}")


if __name__ == "__main__":
    main()
