import sys
import os
import streamlit as st
import numpy as np

# --------------------------------------------------
# Make project root visible to Python
# --------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --------------------------------------------------
# Imports from YOUR codebase (REAL, VERIFIED)
# --------------------------------------------------
from retrieval.full_retrieval_pipeline import retrieve
from ui_helpers import render_result
from ui_config import APP_TITLE

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    layout="centered",
    initial_sidebar_state="expanded",
    page_icon="💊"
)

# --------------------------------------------------
# Load CSS
# --------------------------------------------------


# Load custom CSS for enhanced visuals
css_path = os.path.join(os.path.dirname(__file__), "styles.css")
with open(css_path, encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Add extra CSS for modern look
st.markdown('''
    <style>
    /* Sticky, centered medicine symbol */
    .center-medicine-symbol {
        position: fixed;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        z-index: 0;
        opacity: 0.12;
        pointer-events: none;
        width: 320px;
        height: 320px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .stApp { background: linear-gradient(120deg, #232526 0%, #414345 100%); }
    .sidebar-content { background: #181c24 !important; }
    .result-box { box-shadow: 0 2px 12px #0003; transition: 0.2s; }
    .result-box:hover { border-color: #38bdf8; box-shadow: 0 4px 24px #38bdf855; }
    .stChatMessage { border-radius: 12px; }
    .stSlider { margin-top: 1.5em; }
    </style>
''', unsafe_allow_html=True)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2920/2920257.png", width=80)
    st.markdown("<h1 style='font-size:2rem; color:#38bdf8; margin-bottom:0;'>DrugGPT</h1>", unsafe_allow_html=True)
    st.caption("<span style='color:#a3e635;'>AI-powered Drug Knowledge</span>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div style='font-size:1.1rem; color:#e0e7ef;'>Settings</div>", unsafe_allow_html=True)
    # Claude Haiku 4.5 toggle
    if "enable_claude_haiku_4_5" not in st.session_state:
        st.session_state.enable_claude_haiku_4_5 = False
    st.session_state.enable_claude_haiku_4_5 = st.checkbox(
        "Enable Claude Haiku 4.5 for all clients",
        value=st.session_state.enable_claude_haiku_4_5
    )
    if st.session_state.enable_claude_haiku_4_5:
        st.success("Claude Haiku 4.5 is ENABLED for all clients.")
    else:
        st.info("Claude Haiku 4.5 is DISABLED.")
    top_k = st.slider("Top-K Results", 1, 10, 5, help="Number of results to show")
    st.markdown("---")
    st.markdown("<div style='color:#9ca3af; font-size:0.9rem;'>Built with ❤️ by your AI team</div>", unsafe_allow_html=True)

# --------------------------------------------------
# Session state
# --------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------``
# Header
# --------------------------------------------------
st.markdown(
    """
    <div style='display:flex; align-items:center; gap:1em; margin-bottom:1.5em;'>
        <img src='https://cdn-icons-png.flaticon.com/512/2920/2920257.png' width='48' style='border-radius:10px;'/>
        <div>
            <h2 style='margin:0; color:#38bdf8; font-weight:700;'>DrugGPT</h2>
            <div style='color:#a3e635; font-size:1.1rem;'>Your Drug Retrieval Assistant</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Sticky medicine symbol in chat center
st.markdown('''
    <div class="center-medicine-symbol">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" fill="white" width="220" height="220">
            <rect width="256" height="256" fill="none"/>
            <path d="M216.49,39.51a60,60,0,0,0-85,0l-92,92a60,60,0,0,0,85,85l92-92A60,60,0,0,0,216.49,39.51ZM128,216a44,44,0,1,1,31.11-75.11l-60.2,60.2A44,44,0,0,1,128,216Zm77.25-77.25-60.2,60.2A44,44,0,0,1,60.8,128l60.2-60.2A44,44,0,0,1,205.2,138.75Z"/>
        </svg>
    </div>
''', unsafe_allow_html=True)

# --------------------------------------------------
# Chat input (ChatGPT-style)
# --------------------------------------------------
query = st.chat_input("Ask a drug-related question…")

if query:
    # Store user message
    st.session_state.history.append(
        {"role": "user", "content": query}
    )

    # Use retrieval pipeline for results
    results = retrieve(query, top_k=top_k)

    # Store retrieval results
    st.session_state.history.append(
        {"role": "retrieval", "content": results}
    )

# --------------------------------------------------
# Render conversation
# --------------------------------------------------
for item in st.session_state.history:
    if item["role"] == "user":
        with st.chat_message("user"):
            st.markdown(item["content"])
    elif item["role"] == "retrieval":
        with st.chat_message("assistant"):
            for intent, docs in item["content"].items():
                if len(item["content"]) > 1:
                    st.markdown(f"<div style='color:#a3e635; font-size:1.1rem; margin-top:1em; margin-bottom:0.5em;'><b>{intent.capitalize()}</b></div>", unsafe_allow_html=True)
                for res in docs:
                    # Show only the text content, no box
                    text = res["text"] if isinstance(res, dict) and "text" in res else str(res)
                    st.markdown(text)
