import os
from pathlib import Path

import streamlit as st

from src.config import settings
from src.ingestion import build_index
from src.pipeline import RAGPipeline

st.set_page_config(page_title="Advanced RAG", page_icon="📚", layout="wide")
st.title("📚 Advanced RAG Assistant")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF / TXT / MD / CSV", accept_multiple_files=True)
    if uploads:
        Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (Path(settings.data_dir) / f.name).write_bytes(f.getbuffer())
        st.success(f"Saved {len(uploads)} file(s).")
    if st.button("Rebuild index"):
        with st.spinner("Indexing documents..."):
            try:
                count = build_index()
                st.session_state.pop("pipeline", None)
                st.success(f"Indexed {count} chunks.")
            except Exception as exc:
                st.error(str(exc))
    st.header("Pipeline options")
    use_rewrite = st.toggle("Query rewriting (multi-query)", value=True)
    use_rerank = st.toggle("Cross-encoder reranking", value=True)

if not Path(settings.storage_dir, "faiss.index").exists():
    st.info("No index found. Upload documents and click **Rebuild index**.")
    st.stop()

if "pipeline" not in st.session_state:
    with st.spinner("Loading models..."):
        st.session_state.pipeline = RAGPipeline()

for msg in st.session_state.get("messages", []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(msg["sources"], 1):
                    page = f", page {s['page']}" if "page" in s else ""
                    st.markdown(f"**[{i}] {s['source']}{page}**\n\n{s['text'][:500]}...")
                if msg.get("queries"):
                    st.caption("Queries used: " + " | ".join(msg["queries"]))

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.setdefault("messages", []).append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            result = st.session_state.pipeline.answer(question, use_rewrite, use_rerank)
        st.markdown(result["answer"])
        with st.expander("Sources"):
            for i, s in enumerate(result["sources"], 1):
                page = f", page {s['page']}" if "page" in s else ""
                st.markdown(f"**[{i}] {s['source']}{page}**\n\n{s['text'][:500]}...")
            st.caption("Queries used: " + " | ".join(result["queries"]))
    st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                      "sources": result["sources"], "queries": result["queries"]})
