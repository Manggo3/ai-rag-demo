import streamlit as st

st.set_page_config(page_title="AI RAG Demo", page_icon="🤖", layout="wide")

st.title("🤖 本地知识库 AI 问答助手")
st.write("这是一个用于面试演示的最小可用 RAG 应用。")

uploaded_file = st.file_uploader("上传一个文档", type=["txt", "md", "pdf"])
question = st.text_input("请输入你的问题")

if uploaded_file:
    st.success(f"已上传文件：{uploaded_file.name}")

if question:
    st.info(f"你的问题是：{question}")