# RAG Evaluation Results

## Framework sử dụng

Framework: **RAGAS**

Script chạy evaluation: `group_project/evaluation/eval_pipeline.py`

```powershell
python -m group_project.evaluation.eval_pipeline
```

Chạy nhanh subset 5 câu:

```powershell
python -m group_project.evaluation.eval_pipeline --limit 5
```

---

## Overall Scores

> Chạy script để tự động điền bảng điểm thật từ RAGAS.

| Metric | Config A (hybrid + rerank) | Config B (dense-only) | Delta A-B |
|--------|-----------------------------|------------------------|-----------|
| faithfulness | pending | pending | pending |
| answer_relevancy | pending | pending | pending |
| context_recall | pending | pending | pending |
| context_precision | pending | pending | pending |
| **Average** | **pending** | **pending** | **pending** |

---

## A/B Comparison Analysis

**Config A:** Task 9 retrieval pipeline gồm semantic search, lexical search, RRF/rerank và fallback, sau đó dùng Task 10 để generate answer có citation.

**Config B:** Dense-only baseline dùng Task 5 `semantic_search()` để lấy context, sau đó dùng cùng Task 10 để generate answer có citation.

**Kết luận:** Sau khi chạy script, cấu hình có average RAGAS cao hơn là cấu hình tốt hơn trên golden dataset hiện tại.

---

## Worst Performers (Bottom 3)

> Chạy script để tự động điền 3 case có điểm thấp nhất.

| # | Case ID | Question | Faithfulness | Relevance | Recall | Precision | Failure Stage | Root Cause |
|---|---------|----------|--------------|-----------|--------|-----------|---------------|------------|
| 1 | pending | pending | pending | pending | pending | pending | pending | pending |
| 2 | pending | pending | pending | pending | pending | pending | pending | pending |
| 3 | pending | pending | pending | pending | pending | pending | pending | pending |

---

## Recommendations

### Cải tiến 1
**Action:** Hoàn thiện Task 4-9 trước khi chạy full evaluation.
**Expected impact:** Tăng context recall và context precision.

### Cải tiến 2
**Action:** Chuẩn hóa metadata `source`, `type`, `chunk_index` khi indexing.
**Expected impact:** Citation ổn định hơn và dễ debug case fail.

### Cải tiến 3
**Action:** Chạy `--limit 5` trước để kiểm tra API/dependency, sau đó chạy full dataset.
**Expected impact:** Tránh tốn quota LLM khi pipeline còn lỗi.
