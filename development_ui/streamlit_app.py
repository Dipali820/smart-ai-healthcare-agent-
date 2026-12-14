"""Optional Streamlit development UI for the healthcare assistant API.

Run: streamlit run development_ui/streamlit_app.py
Set API_BASE_URL if the backend is not on http://localhost:8000.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Healthcare Assistant (dev)", page_icon="🩺", layout="wide")
st.title("🩺 AI Healthcare Assistant — development UI")
st.caption(
    "Educational information only. Not a diagnosis or prescription. "
    "In an emergency in India call 112."
)

with st.sidebar:
    st.subheader("Backend")
    try:
        health = httpx.get(f"{API}/health", timeout=10).json()
        st.success(f"{health['status']} · LLM: {health['llm_provider']}")
        st.write(f"Chunks: {health['vector_store']['chunks']} · RSS: {health['resources']['process_rss_mb']} MB")
    except httpx.HTTPError as exc:
        st.error(f"Backend unreachable: {exc}")

    st.subheader("Documents")
    try:
        docs = httpx.get(f"{API}/api/documents", timeout=10).json()
        for doc in docs["documents"]:
            st.write(f"• {doc['title']} ({doc['chunks']} chunks) `{doc['document_id']}`")
    except httpx.HTTPError:
        st.write("Unavailable")

    uploaded = st.file_uploader("Ingest PDF", type=["pdf"])
    admin_token = st.text_input("Admin token (if configured)", type="password")
    if uploaded and st.button("Ingest"):
        headers = {"X-Admin-Token": admin_token} if admin_token else {}
        r = httpx.post(
            f"{API}/api/documents/ingest",
            files={"files": (uploaded.name, uploaded.getvalue(), "application/pdf")},
            headers=headers,
            timeout=600,
        )
        st.json(r.json())

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

question = st.chat_input("Ask a health question…")
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Agents working…"):
            try:
                r = httpx.post(f"{API}/api/chat", json={"message": question}, timeout=120)
                r.raise_for_status()
                data = r.json()
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
                st.stop()
        if data["response_type"] == "emergency":
            st.error(data["answer"])
        else:
            st.markdown(data["answer"])
        if data["sources"]:
            with st.expander(f"Sources ({len(data['sources'])})"):
                for s in data["sources"]:
                    st.markdown(f"**[{s['id']}] {s['title']}** — p.{s['page']} · score {s['score']:.2f}")
                    st.caption(s["excerpt"])
        with st.expander("Agent trace & validation"):
            st.json({"trace": data["agent_trace"], "validation": data["validation"], "total_ms": data["total_ms"]})
        st.session_state.history.append(("assistant", data["answer"]))
