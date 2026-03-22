from langchain_openai import ChatOpenAI


def answer_question(question: str, docs, api_key: str, model: str, base_url: str | None = None) -> str:
    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""You are a helpful RAG assistant.
Answer the user's question using only the retrieved context below.
If the context is insufficient, say you are not sure and explain what is missing.
Keep the answer clear and concise.
Treat close synonyms as valid matches (for example: education background, school, major, degree, study period).
Answer in the same language as the user's question.

Retrieved context:
{context}

Question:
{question}
"""

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )
    return llm.invoke(prompt).content
