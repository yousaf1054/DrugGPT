import streamlit as st

def render_result(index: int, result: dict):
    doc = result["doc"]
    score = result["score"]

    text = doc.get("text", "")
    intent = doc.get("intent", "unknown")
    source = doc.get("source", "N/A")
    drug = doc.get("drug", "")

    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-header">
                <span class="result-index">#{index}</span>
                <span class="result-score">Score: {score:.3f}</span>
                <span class="result-intent">{intent.upper()}</span>
            </div>
            <div class="result-text">{text}</div>
            <div class="result-source">
                Drug: {drug} | Source: {source}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
