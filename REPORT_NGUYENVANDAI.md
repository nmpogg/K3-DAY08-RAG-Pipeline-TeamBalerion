# Báo Cáo Cá Nhân - Bài Tập Nhóm RAG Pipeline (Day 08)

**Họ và tên:** Nguyễn Văn Đại
**Vai trò trong nhóm:** Data Collection & Search Engineer
**Mã số sinh viên:** 2A202601245

---

## 1. Vai Trò và Đóng Góp Cá Nhân

- [x] Hoàn thành Checkpoint 1 (Task 1): Xây dựng kịch bản thu thập dữ liệu tự động các văn bản pháp lý, quy chế đào tạo, chuẩn hóa định dạng và lưu trữ vào thư mục `data/landing/legal`.
- [x] Hoàn thành Checkpoint 2 (Task 6): Xây dựng module Lexical Search sử dụng thuật toán BM25 (thông qua thư viện `rank-bm25`). BM25 giúp tìm kiếm từ khóa chính xác dựa trên TF-IDF, đặc biệt hữu ích khi xử lý các từ vựng đặc thù, tên riêng mà mô hình Semantic Search có thể bỏ sót.
- [x] Tham gia tích hợp code vào luồng Hybrid Search tổng của dự án, tối ưu hóa quá trình tính điểm từ khóa.

---

## 2. Các Quyết Định Kỹ Thuật (Technical Decisions)

### 2.1. Tối ưu Lexical Search (BM25)
- **Công cụ:** `rank-bm25`
- **Lý do:** BM25 xử lý rất tốt các truy vấn chứa mã môn học, tên riêng hoặc thuật ngữ pháp lý chính xác (ví dụ: "chỉ tiêu CN1", "RMIT Vietnam"). Việc kết hợp BM25 (Task 6) và Semantic Search (Task 5) tạo ra Hybrid Search (Task 9) bù trừ khiếm khuyết cho nhau, tránh hiện tượng Hallucination khi thiếu keyword quan trọng.

### 2.2. Thu thập dữ liệu pháp lý (Legal Data)
- **Lý do:** Ưu tiên thu thập các văn bản quy định, học phí, học bổng để đảm bảo Chatbot có đủ nguồn tham chiếu khi sinh viên đặt các câu hỏi liên quan đến quyền lợi sát sườn.

---

## 3. Tóm Tắt Kết Quả Đánh Giá (A/B Testing)

Sau khi tinh chỉnh thuật toán, nhóm đã thực hiện đánh giá A/B Testing trên 23 test cases:

| Metric | Config A (Hybrid + Rerank) | Config B (Dense-only) | Delta A-B |
|--------|-----------------------------|------------------------|-----------|
| **Faithfulness** | 0.783 | 0.763 | +0.020 |
| **Context Recall** | 0.864 | 0.689 | +0.175 |
| **Context Precision**| 0.599 | 0.516 | +0.083 |
| **Average Score** | **0.749** | **0.656** | **+0.093** |

*Lưu ý: Chỉ số `answer_relevancy` bị vô hiệu hóa an toàn do giới hạn của OpenRouter API.*

**Kết luận đánh giá:** Hybrid Search (tích hợp Task 6 BM25 của mình) kết hợp Reranking (Cấu hình A) cho điểm Context Recall cao vượt trội (0.864) so với chỉ dùng Dense Search (0.689). Điều này minh chứng việc tìm kiếm từ khóa đóng vai trò mấu chốt để không bỏ lọt các tài liệu chứa đáp án cụ thể.

---

## 4. Tự Đánh Giá và Bài Học Rút Ra

- Hiểu rõ cơ chế hoạt động của TF-IDF và BM25 trong Information Retrieval.
- Biết cách thu thập và làm sạch dữ liệu ban đầu để chuẩn bị cho RAG.
- Học được cách làm việc nhóm qua Git và ráp nối các Module (Task 6 với Task 9) một cách trơn tru.
