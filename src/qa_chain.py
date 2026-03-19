from langchain_openai import ChatOpenAI


def answer_question(question: str, docs, api_key: str, model: str, base_url: str | None = None) -> str:
    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
你是一个基于知识库回答问题的助手。
请严格根据提供的文档片段回答问题，不要编造答案。
如果文档中没有足够信息，请明确回复：我无法从提供的文档中找到明确答案。

文档片段：
{context}

问题：
{question}
"""

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )
    return llm.invoke(prompt).content
