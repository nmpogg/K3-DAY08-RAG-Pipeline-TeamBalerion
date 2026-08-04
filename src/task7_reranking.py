"""
Task 7 — Reranking Module.

Phương pháp được chọn: Cross-Encoder (primary) + RRF + MMR (bonus)

Cross-Encoder:
    - Model: cross-encoder/ms-marco-MiniLM-L-6-v2
    - Tại sao: nhẹ (22MB), chạy local không cần API key, hỗ trợ cả tiếng Anh
      và tiếng Việt qua fine-tune MS MARCO, score dạng sigmoid [0,1]
    - Cơ chế: nhận (query, document) pair → MiniLM encoder → linear head → score
      Khác bi-encoder (Task 5): cross-encoder thấy CÙNG LÚC cả query lẫn doc
      nên hiểu ngữ nghĩa sâu hơn, nhưng chậm hơn O(n) với n candidates

RRF (Reciprocal Rank Fusion — Cormack et al. 2009):
    - Gộp nhiều ranked list: score(d) = Σ 1/(k + rank_r(d)), k=60
    - Không cần embedding, không cần model — chỉ dùng thứ hạng
    - Cảnh báo: điểm RRF KHÔNG phản ánh relevance thật, không dùng để fallback

MMR (Maximal Marginal Relevance):
    - Cân bằng relevance và diversity
    - MMR(d) = λ·sim(q,d) - (1-λ)·max_sim(d, selected)
"""

from __future__ import annotations

import math
from typing import Optional

# Cross-encoder model (singleton cache)
_cross_encoder_model = None
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_cross_encoder():
    """Load cross-encoder model một lần, cache để tái sử dụng."""
    global _cross_encoder_model
    if _cross_encoder_model is None:
        import os
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass
        from sentence_transformers import CrossEncoder
        _cross_encoder_model = CrossEncoder(
            CROSS_ENCODER_MODEL,
            max_length=512,
        )
    return _cross_encoder_model


def rerank_cross_encoder(
    query: str, candidates: list[dict], top_k: int = 5
) -> list[dict]:
    """
    Rerank candidates sử dụng cross-encoder model (local, không cần API key).

    Model: cross-encoder/ms-marco-MiniLM-L-6-v2
    - Input: list[(query, doc)] pairs
    - Output: relevance score dạng sigmoid [0, 1] cho mỗi pair
    - Chính xác hơn bi-encoder vì xử lý query+doc cùng lúc trong 1 pass

    Args:
        query: Câu truy vấn
        candidates: List of {'content': str, 'score': float, 'metadata': dict}
        top_k: Số lượng kết quả sau rerank

    Returns:
        List of top_k candidates, re-scored và sorted by rerank_score descending.
        Mỗi item có thêm key 'rerank_score' (original 'score' được giữ nguyên).
    """
    if not candidates:
        return []

    top_k = min(top_k, len(candidates))
    model = _get_cross_encoder()

    # Tạo pairs (query, content) cho từng candidate
    pairs = [(query, c["content"]) for c in candidates]

    # Score: mảng float, sigmoid-normalized [0, 1]
    scores = model.predict(pairs, apply_softmax=False)

    # Gắn rerank_score, giữ nguyên score gốc từ retrieval
    scored = []
    for candidate, raw_score in zip(candidates, scores):
        item = candidate.copy()
        # Sigmoid để normalize về [0, 1]
        item["rerank_score"] = round(float(1 / (1 + math.exp(-float(raw_score)))), 4)
        item["score"] = item["rerank_score"]  # override score để dùng nhất quán
        scored.append(item)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity giữa 2 vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """
    Maximal Marginal Relevance — chọn candidates vừa relevant vừa diverse.

    MMR(d) = λ · sim(query, d) - (1-λ) · max(sim(d, selected_docs))

    Args:
        query_embedding: Vector embedding của query (từ Task 4 model)
        candidates: List of {'content': str, 'score': float, 'embedding': list, 'metadata': dict}
        top_k: Số lượng kết quả
        lambda_param: λ=1.0 → pure relevance; λ=0.0 → pure diversity; 0.7 là default tốt

    Returns:
        List of top_k candidates selected by MMR, mỗi item có 'score' = MMR score.
    """
    if not candidates:
        return []

    # Cần embedding trong mỗi candidate; fallback dùng score gốc nếu không có
    has_embeddings = all("embedding" in c for c in candidates)
    if not has_embeddings:
        # Fallback: sort by score, không có diversity penalty
        return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)[:top_k]

    selected_indices: list[int] = []
    remaining_indices = list(range(len(candidates)))

    for _ in range(min(top_k, len(candidates))):
        best_idx: Optional[int] = None
        best_score = float("-inf")

        for idx in remaining_indices:
            relevance = _cosine_sim(query_embedding, candidates[idx]["embedding"])

            if selected_indices:
                max_sim = max(
                    _cosine_sim(candidates[idx]["embedding"], candidates[s]["embedding"])
                    for s in selected_indices
                )
            else:
                max_sim = 0.0

            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is not None:
            item = candidates[best_idx].copy()
            item["score"] = round(best_score, 4)
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)

    return [
        {**candidates[i], "score": round(
            lambda_param * _cosine_sim(query_embedding, candidates[i]["embedding"])
            - (1 - lambda_param) * (
                max((_cosine_sim(candidates[i]["embedding"], candidates[j]["embedding"])
                     for j in selected_indices if j != i), default=0.0)
            ), 4
        )}
        for i in selected_indices
    ]


def rerank_rrf(
    ranked_lists: list[list[dict]], top_k: int = 5, k: int = 60
) -> list[dict]:
    """
    Reciprocal Rank Fusion — gộp kết quả từ nhiều ranker (Cormack et al. 2009).

    RRF(d) = Σ_r 1 / (k + rank_r(d))

    Tại sao k=60: từ paper gốc, k=60 tối ưu cho nhiều bộ benchmark.
    Cảnh báo: score RRF KHÔNG phản ánh mức độ liên quan thật —
    top-1 luôn xấp xỉ 1/(k+1) ≈ 0.0164, không dùng để quyết định fallback.

    Args:
        ranked_lists: List of ranked result lists, mỗi list từ 1 retriever
        top_k: Số lượng kết quả cuối cùng
        k: Smoothing constant (default=60)

    Returns:
        List of top_k candidates sorted by RRF score descending.
    """
    if not ranked_lists:
        return []

    rrf_scores: dict[str, float] = {}
    content_map: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            key = item["content"]
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            # Giữ item với score cao nhất từ retrieval gốc
            if key not in content_map or item.get("score", 0) > content_map[key].get("score", 0):
                content_map[key] = item

    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for content, rrf_score in sorted_items[:top_k]:
        item = content_map[content].copy()
        item["score"] = round(rrf_score, 6)
        item["rrf_score"] = round(rrf_score, 6)
        results.append(item)

    return results


# =============================================================================
# Main rerank interface
# =============================================================================

def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "cross_encoder",  # "cross_encoder" | "mmr" | "rrf"
) -> list[dict]:
    """
    Unified reranking interface.

    Args:
        query: Câu truy vấn
        candidates: Danh sách candidates từ retrieval
        top_k: Số lượng kết quả sau rerank
        method: "cross_encoder" (default) | "mmr" | "rrf"

    Returns:
        List of top_k reranked candidates.
    """
    if not candidates:
        return []

    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    elif method == "mmr":
        # Cần query_embedding — embed query trước rồi gọi rerank_mmr trực tiếp
        from src.task4_chunking_indexing import get_embedding_model
        model = get_embedding_model()
        q_emb = model.encode(query, normalize_embeddings=True).tolist()
        return rerank_mmr(q_emb, candidates, top_k)
    elif method == "rrf":
        # RRF cần nhiều ranked lists — gọi rerank_rrf trực tiếp với nhiều lists
        return rerank_rrf([candidates], top_k)
    else:
        raise ValueError(f"Unknown rerank method: {method}. Chọn: cross_encoder | mmr | rrf")


if __name__ == "__main__":
    dummy_candidates = [
        {"content": "Học phí được nộp theo kỳ học, có thể trả theo tháng.", "score": 0.75, "metadata": {"source": "Hoc-bong.md"}},
        {"content": "Học bổng khuyến khích học tập dành cho sinh viên xuất sắc.", "score": 0.60, "metadata": {"source": "Hoc-bong.md"}},
        {"content": "Phòng thư viện mở cửa từ 7h đến 22h các ngày trong tuần.", "score": 0.50, "metadata": {"source": "article_01.md"}},
        {"content": "Quy định nộp học phí trễ hạn sẽ bị tính lãi phạt.", "score": 0.45, "metadata": {"source": "Hoc-bong.md"}},
        {"content": "Sinh viên được miễn học phí nếu thuộc diện chính sách.", "score": 0.40, "metadata": {"source": "Hoc-bong.md"}},
    ]

    query = "học phí và chính sách miễn giảm"
    print(f"Query: {query}\n")

    print("=== Cross-Encoder ===")
    results = rerank(query, dummy_candidates, top_k=3, method="cross_encoder")
    for r in results:
        print(f"  [{r['score']:.4f}] {r['content'][:80]}")

    print("\n=== RRF (single list) ===")
    results_rrf = rerank(query, dummy_candidates, top_k=3, method="rrf")
    for r in results_rrf:
        print(f"  [{r['score']:.6f}] {r['content'][:80]}")



