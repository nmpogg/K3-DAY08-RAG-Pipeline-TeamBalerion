"""
Task 10 - Generation with citations.

This module is intentionally usable before Task 9 is finished:
    - pass context_chunks directly for isolated testing, or
    - omit context_chunks and it will try to call src.task9_retrieval_pipeline.retrieve.

LLM provider is selected from environment variables:
    - OPENROUTER_API_KEY uses OpenRouter's OpenAI-compatible endpoint
    - OPENAI_API_KEY uses the OpenAI endpoint
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()


# =============================================================================
# CONFIGURATION
# =============================================================================

# top_k: use 5 chunks by default. This is usually enough evidence for a focused
# answer while keeping the prompt short enough to reduce "lost in the middle".
TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# top_p: 0.9 keeps wording flexible without making a citation-heavy RAG answer
# too random.
TOP_P = float(os.getenv("LLM_TOP_P", "0.9"))

# temperature: low value because RAG answers should be factual and grounded.
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# Keep completion short by default for lab/demo usage and cheap smoke tests.
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "700"))

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# Keep model configurable because OpenRouter and OpenAI use different model IDs.
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL") or os.getenv(
    "LLM_MODEL", "openai/gpt-4o-mini"
)
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL", "gpt-4o-mini")

NOT_VERIFIED_MESSAGE = (
<<<<<<< HEAD
    "Tôi không thể xác minh thông tin này từ nguồn dữ liệu hiện có."
=======
    "Tôi không thể xác minh thông tin này từ nguồn hiện có."
>>>>>>> 65d12cf37f84f7d8fc3848e1352d0675a12d86a9
)


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """Bạn là trợ lý AI tiếng Việt, chuyên giải đáp thắc mắc về các
dịch vụ và chính sách của trường đại học như học phí, học bổng, ký túc xá,
dịch vụ thư viện và đăng ký môn học.

<<<<<<< HEAD
Quy tắc:
1. CHỈ sử dụng thông tin từ ngữ cảnh được cung cấp. Tuyệt đối không tự bịa đặt thông tin.
2. Mỗi thông tin thực tế được đưa ra phải kèm theo trích dẫn nguồn sử dụng các nhãn
   trong ngữ cảnh được cung cấp, ví dụ: [Document 1: hoc-phi].
3. Nếu ngữ cảnh không có đủ thông tin để trả lời câu hỏi, hãy trả lời chính xác câu sau:
   "Tôi không thể xác minh thông tin này từ nguồn dữ liệu hiện có."
4. Trả lời bằng tiếng Việt với các đoạn văn rõ ràng, súc tích.
5. Không sử dụng kiến thức bên ngoài hệ thống."""
=======
Rules:
1. Use only the provided context. Do not invent facts.
2. Every factual claim must include an inline citation using the source labels
   shown in the context, for example [Document 1: tuition-fees-rmit].
3. If the context does not contain enough evidence, answer exactly:
   "Tôi không thể xác minh thông tin này từ nguồn hiện có."
4. Answer in Vietnamese with clear, concise paragraphs.
5. Do not use external knowledge."""
>>>>>>> 65d12cf37f84f7d8fc3848e1352d0675a12d86a9


# =============================================================================
# DOCUMENT REORDERING
# =============================================================================

def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """
    Reorder chunks to reduce the "lost in the middle" effect.

    Input is expected to be sorted by relevance descending:
        [1, 2, 3, 4, 5]

    Output keeps the best chunk first and moves the second-best chunk near the
    end, where LLMs also tend to pay more attention:
        [1, 3, 5, 4, 2]
    """
    if len(chunks) <= 2:
        return list(chunks)

    front = chunks[::2]
    back = chunks[1::2]
    return front + back[::-1]


# =============================================================================
# CONTEXT FORMATTING
# =============================================================================

def _metadata(chunk: dict) -> dict:
    metadata = chunk.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _source_name(chunk: dict, index: int) -> str:
    metadata = _metadata(chunk)
    source = (
        metadata.get("source")
        or metadata.get("file_name")
        or metadata.get("filename")
        or metadata.get("title")
        or chunk.get("source_name")
        or chunk.get("source")
        or f"Source {index}"
    )
    source = str(source).replace("\\", "/").split("/")[-1]
    if "." in source:
        source = source.rsplit(".", 1)[0]
    return source


def _source_date(chunk: dict) -> str | None:
    metadata = _metadata(chunk)
    value = (
        metadata.get("date")
        or metadata.get("year")
        or metadata.get("date_crawled")
        or metadata.get("crawled")
    )
    return str(value) if value else None


def format_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a prompt context with stable citation labels.

    Each chunk becomes:
        [Document i: source | date | score | type]
        content
    """
    context_parts: list[str] = []

    for i, chunk in enumerate(chunks, 1):
        metadata = _metadata(chunk)
        source = _source_name(chunk, i)
        date = _source_date(chunk)
        doc_type = metadata.get("type") or metadata.get("doc_type")
        score = chunk.get("score")
        content = str(chunk.get("content", "")).strip()

        label_parts = [f"Document {i}: {source}"]
        if date:
            label_parts.append(str(date))
        if doc_type:
            label_parts.append(f"type={doc_type}")
        if isinstance(score, (int, float)):
            label_parts.append(f"score={score:.3f}")

        context_parts.append(f"[{' | '.join(label_parts)}]\n{content}")

    return "\n\n---\n\n".join(context_parts)


def _citation_sources(chunks: list[dict]) -> list[dict]:
    sources: list[dict] = []
    for i, chunk in enumerate(chunks, 1):
        copied = dict(chunk)
        copied["citation_label"] = f"Document {i}: {_source_name(chunk, i)}"
        sources.append(copied)
    return sources


# =============================================================================
# LLM CLIENT
# =============================================================================

def _get_openai_client():
    """Return (client, model, provider) using env-based provider selection."""
    from openai import OpenAI

    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_key:
        client = OpenAI(api_key=openrouter_key, base_url=OPENROUTER_BASE_URL)
        return client, OPENROUTER_MODEL, "openrouter"

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        client = OpenAI(api_key=openai_key)
        return client, OPENAI_MODEL, "openai"

    raise RuntimeError(
        "Missing API key. Set OPENROUTER_API_KEY or OPENAI_API_KEY in .env."
    )


def _call_llm(system_prompt: str, user_message: str, temperature: float = TEMPERATURE) -> tuple[str, str, str]:
    client, model, provider = _get_openai_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=temperature,
        top_p=TOP_P,
        max_tokens=MAX_TOKENS,
    )
    answer = response.choices[0].message.content or ""
    return answer.strip(), provider, model


# =============================================================================
# GENERATION
# =============================================================================

def _retrieve_context(query: str, top_k: int, log_cb=None) -> list[dict]:
    try:
        from .task9_retrieval_pipeline import retrieve
    except ImportError:
        from src.task9_retrieval_pipeline import retrieve

    return retrieve(query, top_k=top_k, log_cb=log_cb)


def generate_with_citation(
    query: str,
    top_k: int = TOP_K,
    context_chunks: list[dict] | None = None,
    log_cb=None,
    temperature: float = TEMPERATURE,
) -> dict[str, Any]:
    """
    End-to-end RAG generation with citations.

    Args:
        query: User question.
        top_k: Number of chunks to retrieve when context_chunks is not provided.
        context_chunks: Optional chunks supplied by caller. This allows Task 10
            to be tested before Task 9 retrieval is implemented.
        log_cb: Optional callback for UI logging.
        temperature: LLM generation temperature.

    Returns:
        {
            "answer": str,
            "sources": list[dict],
            "retrieval_source": str,
            "llm_provider": str,
            "llm_model": str,
        }
    """
    if log_cb: log_cb(f"Bắt đầu quy trình RAG cho câu hỏi: '{query}'")

    if context_chunks is None:
        try:
            chunks = _retrieve_context(query, top_k=top_k, log_cb=log_cb)
        except NotImplementedError:
            chunks = []
    else:
        chunks = list(context_chunks)

    if not chunks:
        if log_cb: log_cb("Không tìm thấy ngữ cảnh nào, trả về câu trả lời mặc định.")
        return {
            "answer": NOT_VERIFIED_MESSAGE,
            "sources": [],
            "retrieval_source": "none",
            "llm_provider": "none",
            "llm_model": "none",
        }

    chunks = chunks[:top_k]
    reordered = reorder_for_llm(chunks)
    context = format_context(reordered)

    user_message = f"""Context:
{context}

---

Question:
{query}

Answer with citations using only the context above."""

    if log_cb: log_cb(f"Đang sinh câu trả lời với LLM (temperature={temperature})...")
    answer, provider, model = _call_llm(SYSTEM_PROMPT, user_message, temperature=temperature)
    
    if log_cb: log_cb("Đã nhận được câu trả lời từ LLM!")

    return {
        "answer": answer,
        "sources": _citation_sources(reordered),
        "retrieval_source": chunks[0].get("source", "hybrid") if chunks else "none",
        "llm_provider": provider,
        "llm_model": model,
    }


if __name__ == "__main__":
    test_queries = [
        "Học phí tại RMIT Vietnam là bao nhiêu?",
        "Làm sao để đặt phòng học nhóm ở thư viện?",
        "Sinh viên quốc tế có những học bổng nào?",
    ]

    for q in test_queries:
        print(f"\n{'=' * 70}")
        print(f"Q: {q}")
        print("=" * 70)
        result = generate_with_citation(q)
        print(f"\nA: {result['answer']}")
        print(
            f"\n[Sources: {len(result['sources'])} chunks | "
            f"via {result['retrieval_source']} | "
            f"llm={result['llm_provider']}:{result['llm_model']}]"
        )
