import streamlit as st
from src.loader import load_text_from_file
from src.splitter import split_text

st.set_page_config(page_title="AI RAG Demo", page_icon="🤖", layout="wide")

st.title("🤖 本地知识库 AI 问答助手")
st.write("这是一个用于面试演示的最小可用 RAG 应用。")

uploaded_file = st.file_uploader("上传一个文档", type=["txt", "md", "pdf"])
question = st.text_input("请输入你的问题")

if uploaded_file:
    st.success(f"已上传文件：{uploaded_file.name}")

    try:
        content = load_text_from_file(uploaded_file)

        st.subheader("文档内容预览")
        st.text_area("内容", content[:3000], height=220)

        chunks = split_text(content)

        st.subheader("切分结果")
        st.write(f"共切分为 **{len(chunks)}** 个文本片段。")

        if chunks:
            selected_index = st.number_input(
                "查看第几个片段",
                min_value=1,
                max_value=len(chunks),
                value=1,
                step=1,
            )
            st.text_area(
                "文本片段内容",
                chunks[selected_index - 1],
                height=220,
            )

    except Exception as e:
        st.error(f"文件处理失败：{e}")

if question:
    st.info(f"你的问题是：{question}")