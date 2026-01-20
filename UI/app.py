import sys
import os
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from retrieval.full_retrieval_pipeline import retrieve
from ui_config import APP_TITLE

st.set_page_config(page_title=APP_TITLE, page_icon="💊", layout="centered")

with st.sidebar:
    uploaded_image = st.file_uploader(
        "Upload drug image (optional)",
        type=["jpg", "jpeg", "png"]
    )
    top_k = st.slider("Top-K Results", 1, 10, 5)

if "history" not in st.session_state:
    st.session_state.history = []

if "uploaded_image_path" not in st.session_state:
    st.session_state.uploaded_image_path = None

if uploaded_image:
    upload_dir = os.path.join(PROJECT_ROOT, "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    path = os.path.join(upload_dir, uploaded_image.name)
    with open(path, "wb") as f:
        f.write(uploaded_image.getbuffer())
    st.session_state.uploaded_image_path = path

query = st.chat_input("Ask a drug-related question...")

if query:
    image_path = st.session_state.uploaded_image_path

    results = retrieve(
        query,
        image_path=image_path,
        top_k=top_k
    )

    st.session_state.history.append(
        {"query": query, "results": results}
    )

    # 🔥 RESET IMAGE AFTER ONE USE
    st.session_state.uploaded_image_path = None

for item in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(item["query"])
    with st.chat_message("assistant"):
        for intent, docs in item["results"].items():
            st.markdown(f"### {intent.capitalize()}")
            for d in docs:
                st.markdown(d["text"])