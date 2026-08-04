"""
Streamlit chatbot for the University Services RAG project.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Any

# Fix PyTorch/OpenMP hard crash on Windows in Streamlit
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["DISABLE_TQDM"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass

import streamlit as st
from dotenv import load_dotenv


load_dotenv()


def warmup_models() -> None:
    """Pre-load RAG models into global singletons with stdout/stderr redirected."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        from src.task4_chunking_indexing import get_embedding_model, get_collection
        from src.task6_lexical_search import init_corpus_and_index
        from src.task7_reranking import _get_cross_encoder

        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass

        get_embedding_model()
        _get_cross_encoder()
        try:
            get_collection()
        except Exception:
            pass
        init_corpus_and_index()
    except Exception:
        pass
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))



st.set_page_config(
    page_title="University Services RAG Chatbot",
    page_icon="U",
    layout="wide",
    initial_sidebar_state="expanded",
)


SUGGESTIONS = [
    "Đại học Công nghệ (ĐHQGHN) tuyển sinh năm 2026 có những phương thức nào?",
    "Điểm IELTS 6.5 được quy đổi thành bao nhiêu điểm môn tiếng Anh?",
    "Điều kiện để sinh viên được nhận học bổng khuyến khích học tập là gì?",
    "Học bổng tài trợ từ các tổ chức được ưu tiên phân bổ như thế nào?",
    "Quy định về xử lý hành vi đạo văn trong liêm chính học thuật?",
    "Hội đồng xử lý vi phạm liêm chính học thuật bao gồm những thành viên nào?",
    "Mức học bổng cấp cho một sinh viên xuất sắc là bao nhiêu?",
    "Đoàn sinh viên tham quan Hàn Quốc đã đến những tổ chức quốc tế nào?",
    "Sinh viên học được gì từ chuyến tham quan Trung tâm R&D của POSCO?",
    "Bài giảng về lãnh đạo và phát triển bền vững do giảng viên trường nào giảng dạy?",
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

    with st.expander(f"Nguồn tham khảo ({len(sources)} đoạn)", expanded=False):
        for i, source in enumerate(sources, 1):
            metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
            doc_type = metadata.get("type") or metadata.get("doc_type") or "unknown"
            
            # Format scores
            s_sem = f"{source.get('semantic_score', 0):.4f}" if 'semantic_score' in source else "N/A"
            s_lex = f"{source.get('lexical_score', 0):.4f}" if 'lexical_score' in source else "N/A"
            s_rrf = f"{source.get('rrf_score', 0):.4f}" if 'rrf_score' in source else "N/A"
            s_final = f"{source.get('final_score', source.get('score', 0)):.4f}"
            
            score_text = f"🎯 Rerank: {s_final} | Semantic: {s_sem} | Lexical: {s_lex} | RRF: {s_rrf}"

            st.markdown(f"**{i}. {source_title(source, i)}**")
            st.caption(f"Loại tài liệu: {doc_type} | {score_text}")
            content = str(source.get("content", "")).strip()
            st.code(content[:900] + ("..." if len(content) > 900 else ""), language="text")


def answer_query(
    query: str, 
    top_k: int, 
    use_history: bool, 
    temperature: float, 
    use_semantic: bool, 
    use_lexical: bool, 
    use_reranking: bool, 
    status_container
) -> dict[str, Any]:
    from src.task10_generation import generate_with_citation

    effective_query = build_query_with_history(query) if use_history else query
    
    def log_cb(msg: str):
        try:
            status_container.write(f"🔄 {msg}")
        except Exception:
            pass
        
    return generate_with_citation(
        effective_query, 
        top_k=top_k, 
        temperature=temperature,
        use_semantic=use_semantic,
        use_lexical=use_lexical,
        use_reranking=use_reranking,
        log_cb=log_cb
    )


def render_sidebar() -> tuple[int, bool, float, bool, bool, bool]:
    with st.sidebar:
        st.title("University Services RAG")
        st.caption("Chatbot hỏi đáp về học phí, học bổng, chỗ ở, thư viện và đăng ký học phần.")

        st.divider()
        st.subheader("Câu hỏi gợi ý")
        for i, suggestion in enumerate(SUGGESTIONS, 1):
            if st.button(suggestion, use_container_width=True, key=f"suggestion_{i}"):
                st.session_state.pending_query = suggestion

        st.divider()
        st.subheader("Thiết lập")
        top_k = st.slider("Số đoạn tài liệu đưa vào LLM", min_value=1, max_value=10, value=5)
        temperature = st.slider("Độ sáng tạo (Temperature)", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
        use_history = st.toggle("Dùng lịch sử hội thoại cho câu hỏi tiếp nối", value=True)
        
        st.divider()
        st.subheader("Pipeline Cấu hình")
        use_semantic = st.toggle("Bật Semantic Search", value=True)
        use_lexical = st.toggle("Bật Lexical Search", value=True)
        use_reranking = st.toggle("Bật Reranking (RRF)", value=True)

        provider, model = llm_status()
        st.caption(f"LLM: {provider}")
        st.caption(f"Model: {model}")

        if st.button("Xóa lịch sử chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_query = None
            st.rerun()

        st.divider()
        st.caption("Pipeline: Task 9 retrieval -> Task 10 generation with citation")

    return top_k, use_history, temperature, use_semantic, use_lexical, use_reranking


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
    if "rag_warmed_up" not in st.session_state:
        with st.spinner("Đang nạp mô hình RAG vào bộ nhớ..."):
            warmup_models()
        st.session_state.rag_warmed_up = True

    top_k, use_history, temperature, use_semantic, use_lexical, use_reranking = render_sidebar()

    st.title("Chatbot RAG Dịch Vụ Đại Học")
    st.caption("Hỏi đáp dựa trên tài liệu chính sách và dịch vụ đại học, có citation và nguồn tham khảo.")

    render_history()

    user_input = st.chat_input("Nhập câu hỏi về chính sách hoặc dịch vụ đại học...")
    query = st.session_state.pending_query or user_input

    if not query:
        return

    st.session_state.pending_query = None
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.status("Đang truy vấn tài liệu và sinh câu trả lời...", expanded=True) as status:
            try:
                response = answer_query(
                    query, 
                    top_k=top_k, 
                    use_history=use_history, 
                    temperature=temperature, 
                    use_semantic=use_semantic,
                    use_lexical=use_lexical,
                    use_reranking=use_reranking,
                    status_container=status
                )
                answer = response.get("answer") or "Không có câu trả lời."
                sources = response.get("sources", [])
                meta = {
                    "retrieval_source": response.get("retrieval_source", "none"),
                    "llm_provider": response.get("llm_provider", "none"),
                    "llm_model": response.get("llm_model", "none"),
                }
                status.update(label="Hoàn tất xử lý!", state="complete", expanded=False)
            except Exception as exc:
                import traceback
                error_trace = traceback.format_exc()
                answer = f"Lỗi khi chạy chatbot: {exc}\n\n```python\n{error_trace}\n```"
                sources = []
                meta = {"retrieval_source": "error", "llm_provider": "none", "llm_model": "none"}
                status.update(label="Đã xảy ra lỗi!", state="error")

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
