"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4

Tối ưu:
    - Singleton model (load 1 lần, dùng nhiều lần)
    - Normalize score từ cosine distance → similarity [0, 1]
    - Guard: query rỗng, collection chưa index → trả list rỗng thay vì crash
    - Lọc kết quả score thấp (threshold tùy chỉnh)
"""

from __future__ import annotations

# Score threshold: bỏ qua kết quả quá kém (cosine similarity < ngưỡng này)
MIN_SCORE_THRESHOLD = 0.0  # Đặt > 0 (vd 0.3) để lọc noise


def semantic_search(query: str, top_k: int = 10, min_score: float = MIN_SCORE_THRESHOLD) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity (dense retrieval).

    Args:
        query:     Câu truy vấn (tiếng Việt hoặc tiếng Anh)
        top_k:     Số lượng kết quả tối đa trả về
        min_score: Ngưỡng score tối thiểu (cosine similarity, [0, 1])

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score ∈ [0, 1]
            'metadata': dict     # source, type, chunk_index, filepath
        }
        Sorted by score descending.

    Raises:
        Không raise — trả về [] nếu chưa index hoặc query rỗng.
    """
    # Guard: query rỗng
    if not query or not query.strip():
        return []

    # Guard: top_k hợp lệ
    top_k = max(1, top_k)

    try:
        from src.task4_chunking_indexing import get_collection, get_embedding_model
    except ImportError:
        # Fallback khi chạy trực tiếp (không qua package)
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from src.task4_chunking_indexing import get_collection, get_embedding_model

    # Bước 1: Embed query bằng cùng model đã dùng ở Task 4 (cached singleton)
    model = get_embedding_model()
    query_vector = model.encode(query.strip(), normalize_embeddings=True).tolist()

    # Bước 2: Query ChromaDB với cosine distance
    try:
        collection = get_collection()
    except Exception:
        # Collection chưa tồn tại → chưa chạy Task 4
        return []

    n_results = min(top_k, collection.count())
    if n_results == 0:
        return []

    raw = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    # Bước 3: Chuyển cosine distance → similarity score, lọc và sort
    output = []
    for doc, meta, dist in zip(
        raw["documents"][0],
        raw["metadatas"][0],
        raw["distances"][0],
    ):
        # ChromaDB cosine distance ∈ [0, 2]; similarity = 1 - dist (với normalized vectors)
        score = round(max(0.0, 1.0 - dist), 4)
        if score < min_score:
            continue
        output.append({
            "content": doc,
            "score": score,
            "metadata": meta,
        })

    # Đảm bảo sorted descending (ChromaDB thường đã sort nhưng để chắc chắn)
    output.sort(key=lambda x: x["score"], reverse=True)
    return output[:top_k]


if __name__ == "__main__":
    test_queries = [
        "học bổng khuyến khích học tập",
        "quy chế thi tốt nghiệp",
        "Hamburg trao đổi văn hóa học sinh",
        "tuition fee payment",
    ]

    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {q}")
        results = semantic_search(q, top_k=3)
        if not results:
            print("  (Không có kết quả — hãy chạy Task 4 trước)")
        for i, r in enumerate(results, 1):
            src = r["metadata"].get("source", "?")
            print(f"  [{i}] score={r['score']:.4f} | {src}")
            print(f"       {r['content'][:120].strip()}...")

