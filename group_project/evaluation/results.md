# RAG Evaluation Results

## Framework sử dụng

Framework: **RAGAS**

- Generated at: 2026-08-04T15:04:07
- Dataset size: 23 cases
- top_k: 5

---

## Overall Scores

| Metric | Config A (hybrid + rerank) | Config B (dense-only) | Delta A-B |
|--------|-----------------------------|------------------------|-----------|
| faithfulness | 0.783 | 0.763 | 0.020 |
| answer_relevancy | n/a | n/a | n/a |
| context_recall | 0.864 | 0.689 | 0.175 |
| context_precision | 0.599 | 0.516 | 0.083 |
| **Average** | **0.749** | **0.656** | **0.093** |

---

## A/B Comparison Analysis

**Config A:** Task 9 retrieval pipeline gồm semantic search, lexical search, RRF/rerank và fallback, sau đó dùng Task 10 để generate answer có citation.

**Config B:** Dense-only baseline dùng Task 5 `semantic_search()` để lấy context, sau đó dùng cùng Task 10 để generate answer có citation.

**Kết luận:** So sánh dựa trên điểm trung bình RAGAS và bảng metric phía trên. Config có điểm average cao hơn là cấu hình retrieval/generation tốt hơn trên golden dataset hiện tại.

---

## Worst Performers (Bottom 3 - Config A)

| # | Case ID | Question | Faithfulness | Relevance | Recall | Precision | Failure Stage | Root Cause |
|---|---------|----------|--------------|-----------|--------|-----------|---------------|------------|
| 1 | admission_008 | Tổng chỉ tiêu tuyển sinh đại học chính quy năm 2026 của Trường ĐHCN là bao nhiêu và địa điểm đào tạo ở đâu? | 0.250 | n/a | 0.000 | 0.000 | generation/evaluation | Low RAGAS score; inspect context and answer. |
| 2 | admission_009 | Chỉ tiêu năm 2026 của các mã CN1, CN9 và CN12 lần lượt là bao nhiêu? | 0.000 | n/a | 1.000 | 0.200 | generation/evaluation | Low RAGAS score; inspect context and answer. |
| 3 | integrity_002 | Quy định nghiêm cấm những hành vi đạo văn nào? | 0.800 | n/a | 0.333 | 0.700 | generation/evaluation | Low RAGAS score; inspect context and answer. |

---

## Recommendations

### Cải tiến 1
**Action:** Hoàn thiện Task 4-9 để Config A thực sự chạy hybrid retrieval, reranking và fallback thay vì trả context rỗng.
**Expected impact:** Tăng context recall và context precision.

### Cải tiến 2
**Action:** Chuẩn hóa metadata `source`, `type`, `chunk_index` khi indexing để citation trong Task 10 ổn định hơn.
**Expected impact:** Tăng faithfulness và khả năng kiểm tra nguồn.

### Cải tiến 3
**Action:** Chạy lại `python -m group_project.evaluation.eval_pipeline` sau khi cập nhật dữ liệu/index và so sánh full 22 test cases.
**Expected impact:** Báo cáo phản ánh đúng chất lượng pipeline thay vì trạng thái implementation tạm thời.
