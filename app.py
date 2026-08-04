"""
Streamlit chatbot for the University Services RAG project.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


st.set_page_config(
    page_title="University Services RAG Chatbot",
    page_icon="U",
    layout="wide",
    initial_sidebar_state="expanded",
)


SUGGESTIONS = [
    "Hoc phi tai RMIT Vietnam duoc thanh toan nhu the nao?",
    "Dieu kien xin hoc bong Academic Achievement la gi?",
    "Truong co ho tro cho o cho sinh vien khong?",
    "Lam sao de dat phong hoc nhom o thu vien?",
    "Cach dang ky hoc phan qua myRMIT nhu the nao?",
]


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None


def llm_status() -> tuple[str, str]:
    if os.getenv("OPENROUTER_API_KEY"):
        return "OpenRouter", os.getenv("OPENROUTER_MODEL", "openrouter/auto")
    if os.getenv("OPENAI_API_KEY"):
        return "OpenAI", os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return "Not configured", "Set OPENROUTER_API_KEY or OPENAI_API_KEY"


def build_query_with_history(query: str, history_turns: int = 3) -> str:
    """Add recent conversation turns so follow-up questions have context."""
    previous = st.session_state.messages[-history_turns * 2 :]
    if not previous:
        return query

    lines = ["Recent conversation:"]
    for message in previous:
        role = "User" if message["role"] == "user" else "Assistant"
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")

    lines.extend(["", f"Current question: {query}"])
    return "\n".join(lines)


def source_title(source: dict[str, Any], index: int) -> str:
    metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    name = (
        source.get("citation_label")
        or metadata.get("source")
        or metadata.get("title")
        or metadata.get("file_name")
        or metadata.get("filename")
        or f"Document {index}"
    )
    return str(name)


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return

    with st.expander(f"Nguon tham khao ({len(sources)} chunks)", expanded=False):
        for i, source in enumerate(sources, 1):
            metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
            doc_type = metadata.get("type") or metadata.get("doc_type") or "unknown"
            score = source.get("score")
            score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"

            st.markdown(f"**{i}. {source_title(source, i)}**")
            st.caption(f"type: {doc_type} | score: {score_text}")
            content = str(source.get("content", "")).strip()
            st.code(content[:900] + ("..." if len(content) > 900 else ""), language="text")


def answer_query(query: str, top_k: int, use_history: bool) -> dict[str, Any]:
    from src.task10_generation import generate_with_citation

    effective_query = build_query_with_history(query) if use_history else query
    return generate_with_citation(effective_query, top_k=top_k)


def render_sidebar() -> tuple[int, bool]:
    with st.sidebar:
        st.title("University Services RAG")
        st.caption("Chatbot hoi dap ve hoc phi, hoc bong, cho o, thu vien va dang ky hoc phan.")

        st.divider()
        st.subheader("Cau hoi goi y")
        for i, suggestion in enumerate(SUGGESTIONS, 1):
            if st.button(suggestion, use_container_width=True, key=f"suggestion_{i}"):
                st.session_state.pending_query = suggestion

        st.divider()
        st.subheader("Thiet lap")
        top_k = st.slider("So chunks dua vao LLM", min_value=1, max_value=10, value=5)
        use_history = st.toggle("Dung lich su hoi thoai cho follow-up", value=True)

        provider, model = llm_status()
        st.caption(f"LLM: {provider}")
        st.caption(f"Model: {model}")

        if st.button("Xoa lich su chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_query = None
            st.rerun()

        st.divider()
        st.caption("Pipeline: Task 9 retrieval -> Task 10 generation with citation")

    return top_k, use_history


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))
                meta = message.get("meta", {})
                if meta:
                    st.caption(
                        f"retrieval={meta.get('retrieval_source', 'none')} | "
                        f"llm={meta.get('llm_provider', 'none')}:{meta.get('llm_model', 'none')}"
                    )


def main() -> None:
    init_state()
    top_k, use_history = render_sidebar()

    st.title("University Services RAG Chatbot")
    st.caption("Hoi dap dua tren tai lieu chinh sach va dich vu dai hoc, co citation va nguon tham khao.")

    render_history()

    user_input = st.chat_input("Nhap cau hoi ve chinh sach hoac dich vu dai hoc...")
    query = st.session_state.pending_query or user_input

    if not query:
        return

    st.session_state.pending_query = None
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Dang truy van tai lieu va sinh cau tra loi..."):
            try:
                response = answer_query(query, top_k=top_k, use_history=use_history)
                answer = response.get("answer") or "Khong co cau tra loi."
                sources = response.get("sources", [])
                meta = {
                    "retrieval_source": response.get("retrieval_source", "none"),
                    "llm_provider": response.get("llm_provider", "none"),
                    "llm_model": response.get("llm_model", "none"),
                }
            except Exception as exc:
                answer = f"Loi khi chay chatbot: {exc}"
                sources = []
                meta = {"retrieval_source": "error", "llm_provider": "none", "llm_model": "none"}

        st.markdown(answer)
        render_sources(sources)
        st.caption(
            f"retrieval={meta['retrieval_source']} | "
            f"llm={meta['llm_provider']}:{meta['llm_model']}"
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "meta": meta,
        }
    )


if __name__ == "__main__":
    main()
