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
    
    # Display mode toggle
    display_mode = st.radio(
        "Display Mode",
        ["By Sub-Query", "By Intent"],
        index=0,
        help="Choose how to group the results"
    )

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

    st.session_state.history.append({
        "query": query, 
        "results": results,
        "display_mode": display_mode
    })

    # 🔥 RESET IMAGE AFTER ONE USE
    st.session_state.uploaded_image_path = None

for item in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(item["query"])
    
    with st.chat_message("assistant"):
        results = item["results"]
        mode = item.get("display_mode", "By Sub-Query")
        
        # Check if we have sub-query structured results
        if "sub_queries" in results and results["sub_queries"]:
            
            if mode == "By Sub-Query":
                # =============================================
                # NEW: Display grouped by sub-query
                # =============================================
                for sq_result in results["sub_queries"]:
                    sub_query = sq_result.get("sub_query", "")
                    drug = sq_result.get("drug", "")
                    intent = sq_result.get("intent", "")
                    docs = sq_result.get("docs", [])
                    
                    # Sub-query header with styling
                    st.markdown(f"### 📋 {sub_query}")
                    st.caption(f"🎯 Intent: `{intent}` | 💊 Drug: `{drug}`")
                    
                    if docs:
                        for i, doc in enumerate(docs, 1):
                            with st.expander(f"Result {i}", expanded=(i == 1)):
                                st.markdown(doc.get("text", "No text available"))
                    else:
                        st.info("No results found for this sub-query.")
                    
                    st.divider()
            else:
                # =============================================
                # Legacy: Display grouped by intent
                # =============================================
                for key, value in results.items():
                    if key == "sub_queries" or key == "error":
                        continue
                    if isinstance(value, list) and value:
                        st.markdown(f"### {key.replace('_', ' ').title()}")
                        for doc in value:
                            st.markdown(doc.get("text", "No text available"))
        
        elif "error" in results:
            st.warning(results["error"])
        
        else:
            # Fallback for old-style results (backward compatibility)
            for intent, docs in results.items():
                if isinstance(docs, list):
                    st.markdown(f"### {intent.replace('_', ' ').title()}")
                    for d in docs:
                        st.markdown(d.get("text", "No text available"))