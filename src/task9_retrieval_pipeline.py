"""
Task 9 — Retrieval Pipeline Hoàn Chỉnh.

Kết hợp semantic search + lexical search + reranking + PageIndex fallback
thành một pipeline thống nhất.

Logic:
    1. Chạy semantic_search + lexical_search song song
    2. Merge kết quả (RRF hoặc weighted fusion)
    3. Rerank
    4. Nếu top result score < threshold → fallback sang PageIndex
    5. Return top_k results

⚠️ BẪY THƯỜNG GẶP — đọc kỹ trước khi code:
    Nếu bạn dùng điểm RRF đã fuse (Task 7) để so với score_threshold, bạn sẽ gặp bug
    thật: RRF max score luôn ≈ 1/(k+1) ≈ 0.0164 (k=60) BẤT KỂ nội dung có liên quan
    hay không. Nếu đặt threshold thấp (như 0.005) để "hợp" với thang điểm RRF, thực
    chất KHÔNG câu hỏi nào đủ thấp để trigger fallback nữa — kể cả query hoàn toàn vô
    nghĩa vẫn trả về kết quả "hybrid" (rác) thay vì fallback đúng như thiết kế.

    Cách sửa đúng: giữ điểm cosine similarity GỐC của semantic_search (trước khi qua
    RRF) làm căn cứ quyết định fallback, tách biệt khỏi điểm RRF dùng để sắp xếp kết
    quả cuối cùng. Calibrate threshold bằng cách tự đo: chạy vài câu hỏi chắc chắn
    liên quan và vài câu chắc chắn lạc đề/rác qua semantic_search, xem khoảng cách
    điểm số giữa hai nhóm rồi chọn ngưỡng nằm giữa.
"""

from .task5_semantic_search import semantic_search
from .task6_lexical_search import lexical_search
from .task7_reranking import rerank, rerank_rrf
from .task8_pageindex_vectorless import pageindex_search


# =============================================================================
# CONFIGURATION
# =============================================================================

# TODO: Calibrate threshold này bằng cách tự đo điểm cosine của semantic_search
# cho câu hỏi liên quan vs câu hỏi lạc đề (xem ghi chú ở trên) — ĐỪNG copy nguyên
# giá trị mẫu, mỗi corpus/embedding model sẽ cho khoảng điểm khác nhau.
SCORE_THRESHOLD = 0.1   # Nếu best score (cosine gốc) < threshold → fallback PageIndex
DEFAULT_TOP_K = 5
RERANK_METHOD = "cross_encoder"  # "cross_encoder" | "mmr" | "rrf"


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
    use_semantic: bool = True,
    use_lexical: bool = True,
    log_cb=None
) -> list[dict]:
    """
    Retrieval pipeline hoàn chỉnh với fallback logic.

    Pipeline:
        Query
          ├→ Semantic Search → dense_results (giữ điểm cosine gốc)
          ├→ Lexical Search  → sparse_results
          │
          ├→ Merge (RRF) → merged_results
          ├→ Rerank → reranked_results
          │
          └→ If dense_results[0]["score"] < threshold:
                └→ PageIndex Vectorless → fallback_results

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả cuối cùng
        score_threshold: Ngưỡng điểm cosine gốc tối thiểu (KHÔNG phải điểm RRF)
        use_reranking: Có áp dụng reranking hay không
        log_cb: Hàm callback để ghi log (tùy chọn)

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    if log_cb: log_cb("Đang thực hiện Semantic Search và Lexical Search...")
    # Step 1: Song song chạy semantic + lexical
    # Lấy top_k * 2 để có dư dả candidate cho reranking
    fetch_k = top_k * 2
    dense_results = semantic_search(query, top_k=fetch_k) if use_semantic else []
    sparse_results = lexical_search(query, top_k=fetch_k) if use_lexical else []

    if log_cb: log_cb(f"Đã tìm thấy {len(dense_results)} kết quả semantic và {len(sparse_results)} kết quả lexical.")
    if log_cb: log_cb("Đang gộp kết quả từ Semantic và Lexical...")
    # Step 2: Hợp nhất (Merge) đơn giản (loại bỏ trùng lặp)
    # Create lookups to preserve original scores for UI
    dense_map = {c["content"]: c["score"] for c in dense_results}
    sparse_map = {c["content"]: c["score"] for c in sparse_results}

    merged_dict = {}
    for item in dense_results + sparse_results:
        content = item["content"]
        if content not in merged_dict:
            merged_dict[content] = item.copy()

    merged = list(merged_dict.values())

    for item in merged:
        item["source"] = "hybrid"
        item["semantic_score"] = dense_map.get(item["content"], 0.0)
        item["lexical_score"] = sparse_map.get(item["content"], 0.0)

    # Step 3: Rerank
    if use_reranking and merged:
        if log_cb: log_cb(f"Đang chấm điểm lại (rerank) bằng mô hình {RERANK_METHOD}...")
        final_results = rerank(query, merged, top_k=top_k, method=RERANK_METHOD)
        for item in final_results:
            item["final_score"] = item["score"]
    else:
        final_results = merged[:top_k]
        for item in final_results:
            item["final_score"] = item["score"]

    # Step 4: Fallback logic - ĐÁNH GIÁ THEO ĐIỂM DENSE (COSINE) GỐC
    # Tại sao không dùng best_score = final_results[0]["score"]?
    # Vì nếu use_reranking=True và method=RRF, điểm đó đã bị biến dạng thành 1/61 (~0.016)
    # nên so với score_threshold (vd 0.3) thì luôn bé hơn, dẫn đến TẤT CẢ các câu
    # đều bị rơi vào fallback PageIndex.
    best_dense_score = dense_results[0]["score"] if dense_results else 0.0

    if best_dense_score < score_threshold:
        msg = f"[!] Điểm Semantic cao nhất ({best_dense_score:.3f}) < ngưỡng ({score_threshold}). Đang Fallback sang PageIndex..."
        print(f"  {msg}")
        if log_cb: log_cb(msg)
        
        fallback = pageindex_search(query, top_k=top_k)
        if fallback:
            if log_cb: log_cb("Đã lấy được kết quả từ PageIndex.")
            return fallback
        # Nếu fallback cũng không ra gì, đành trả về kết quả hybrid rác
        if log_cb: log_cb("[!] PageIndex không trả về kết quả. Tiếp tục dùng kết quả RAG cơ bản.")
        print("  [!] PageIndex fallback returned empty, returning hybrid results.")

    if log_cb: log_cb(f"Hoàn tất truy xuất. Chọn được {len(final_results[:top_k])} chunks phù hợp nhất.")
    return final_results[:top_k]


if __name__ == "__main__":
    test_queries = [
        "What is the tuition fee at RMIT Vietnam?",
        "How do I book a library study room?",
        "What scholarships are available for international students?",
        "xyzabc123nonsense",  # Query không có kết quả → test fallback
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 60)
        results = retrieve(q, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['score']:.3f}] [{r['source']}] {r['content'][:80]}...")
