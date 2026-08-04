# Báo Cáo Cá Nhân - Bài Tập Nhóm RAG Pipeline (Day 08)

**Họ và tên:** Ngô Minh Phong
**Vai trò trong nhóm:** Core Retrieval & Pipeline Architect
**Mã số sinh viên:** 2A202602025

---

## 1. Vai Trò và Đóng Góp Cá Nhân

- [x] Hoàn thành Checkpoint 2 (Task 4 & 5): Chịu trách nhiệm thiết kế chiến lược Chunking (`RecursiveCharacterTextSplitter`), cấu hình Embedding Model, khởi tạo ChromaDB Vector Store và viết hàm Semantic Search để truy xuất thông tin dựa trên vector similarity.
- [x] Hoàn thành Checkpoint 3 (Task 7): Tích hợp Reranking thông qua Cross-Encoder và thuật toán Reciprocal Rank Fusion (RRF) để kết hợp điểm số của Dense Search và Sparse Search.
- [x] Hoàn thành Checkpoint 4 (Task 9): Đóng vai trò tổng công trình sư, ghép nối Semantic Search (Task 5), Lexical Search (Task 6), Reranking (Task 7) và Fallback (Task 8) thành một RAG Pipeline thống nhất, hoạt động trơn tru.

---

## 2. Các Quyết Định Kỹ Thuật (Technical Decisions)

### 2.1. Đổi Embedding Model chuyên dụng cho tiếng Việt
- **Model sử dụng:** `keepitreal/vietnamese-sbert` (768 dimensions) thay cho model mặc định `all-MiniLM-L6-v2`.
- **Lý do:** Model mặc định chủ yếu được train bằng tiếng Anh. Chuyển sang `vietnamese-sbert` giúp hệ thống bắt được ngữ nghĩa chính xác hơn hẳn với các văn bản tiếng Việt của ĐH Quốc Gia, giải quyết dứt điểm tình trạng Context Recall = 0.

### 2.2. Chiến Lược Chunking
- **Phương pháp:** `RecursiveCharacterTextSplitter` (`CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 150`).
- **Lý do:** Giữ lại đủ không gian chứa ngữ cảnh pháp lý, đồng thời độ overlap 150 characters giúp thông tin không bị cắt ngang giữa chừng.

### 2.3. Hợp nhất bằng RRF (Reciprocal Rank Fusion)
- **Lý do:** Mình cấu hình hệ thống kết hợp điểm theo phương pháp RRF thay vì cộng tuyến tính. RRF không phụ thuộc vào thang đo điểm của Vector Search và BM25, chỉ dựa trên thứ hạng (Rank), giúp cho việc kết hợp (Hybrid) trở nên công bằng và mang lại kết quả đa dạng nhất.

---

## 3. Tóm Tắt Kết Quả Đánh Giá (A/B Testing)

Đánh giá Pipeline bằng RAGAS framework trên 23 test cases:

| Metric | Config A (Hybrid + Rerank) | Config B (Dense-only) | Delta A-B |
|--------|-----------------------------|------------------------|-----------|
| **Faithfulness** | 0.783 | 0.763 | +0.020 |
| **Context Recall** | 0.864 | 0.689 | +0.175 |
| **Context Precision**| 0.599 | 0.516 | +0.083 |
| **Average Score** | **0.749** | **0.656** | **+0.093** |

*Lưu ý: Chỉ số `answer_relevancy` bị vô hiệu hóa an toàn do giới hạn API.*

**Kết luận đánh giá:** Cấu hình A (do mình ráp nối tổng thể ở Task 9) cho thấy sự vượt trội toàn diện so với Cấu hình B (chỉ dùng Dense Search), đặc biệt là Context Recall tăng thêm 17.5%. Sự đánh đổi nhỏ về độ trễ xử lý hoàn toàn xứng đáng với độ chính xác đạt được.

---

## 4. Tự Đánh Giá và Bài Học Rút Ra

- Nắm vững kiến trúc RAG nâng cao (Hybrid Search, RRF, Cross-encoder, Fallback mechanism).
- Rèn luyện kỹ năng kết nối các module phần mềm do nhiều người viết thành một Data Pipeline hoàn chỉnh, xử lý xung đột logic.
- Hiểu được sự khác biệt rất lớn giữa Embedding Model Tiếng Anh và Tiếng Việt trong bài toán thực tế.
