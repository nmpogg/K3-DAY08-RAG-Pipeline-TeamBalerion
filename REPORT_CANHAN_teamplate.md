# Báo Cáo Cá Nhân - Bài Tập Nhóm RAG Pipeline (Day 08)

**Họ và tên:** [Điền họ tên của bạn]
**Vai trò trong nhóm:** [Ví dụ: RAG Engineer, Project Manager, Data Engineer, Evaluation Engineer...]
**Mã số sinh viên (nếu có):** [Điền MSSV]

---

## 1. Vai Trò và Đóng Góp Cá Nhân
*(Mô tả chi tiết những công việc bạn đã thực hiện hoặc đóng góp trong bài Lab này)*

- [ ] Hoàn thành Checkpoint [X]: [Mô tả công việc đã làm, ví dụ: "Setup môi trường, xử lý Markdown, viết kịch bản Semantic Search..."]
- [ ] Tham gia fix bug và tối ưu Pipeline (Ví dụ: "Tham gia xử lý Rate Limit của OpenRouter API, tối ưu Fallback search")
- [ ] [Ghi thêm các công việc khác nếu có...]

---

## 2. Các Quyết Định Kỹ Thuật (Technical Decisions)
*(Giải thích các thiết kế hoặc tùy chỉnh đặc biệt mà nhóm hoặc bạn đã quyết định)*

### 2.1. Embedding Model
- **Model sử dụng:** `keepitreal/vietnamese-sbert` (768 dimensions) thay cho model mặc định `all-MiniLM-L6-v2`.
- **Lý do:** Model mặc định có kích thước nhỏ và chủ yếu được train bằng tiếng Anh, khiến khả năng truy xuất dữ liệu (Retrieval) kém với tài liệu tiếng Việt. Chuyển sang `vietnamese-sbert` chuyên dụng cho tiếng Việt giúp thuật toán bắt được ngữ nghĩa chính xác hơn hẳn, tránh được tình trạng Context Recall = 0 ở một số trường hợp khó.

### 2.2. Chiến Lược Chunking
- **Phương pháp:** `RecursiveCharacterTextSplitter`
- **Thông số:** `CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 150`
- **Lý do:** Giữ lại đủ không gian để chứa trọn vẹn ngữ cảnh của các điều luật/thông tin tuyển sinh, đồng thời đảm bảo nội dung không bị cắt ngang giữa chừng gây mất nghĩa.

### 2.3. Pipeline Truy Xuất (Retrieval)
- Sử dụng Hybrid Search: Chạy song song Semantic Search (Dense) và Lexical Search (BM25 - Sparse).
- Trộn và đánh giá lại điểm số (Rerank) thông qua Reciprocal Rank Fusion (RRF).
- Fallback an toàn: Có thiết lập ngưỡng `SCORE_THRESHOLD = 0.2`, nếu câu hỏi quá lạ và điểm semantic thấp, hệ thống tự động rơi về vectorless PageIndex search (Task 8) để hạn chế Hallucination.

---

## 3. Tóm Tắt Kết Quả Đánh Giá (A/B Testing)
*(Báo cáo kết quả đánh giá bằng RAGAS framework)*

Sau khi tinh chỉnh thuật toán, nhóm đã thực hiện đánh giá A/B Testing trên 23 test cases (Golden Dataset):

| Metric | Config A (Hybrid + Rerank) | Config B (Dense-only) | Delta A-B |
|--------|-----------------------------|------------------------|-----------|
| **Faithfulness** | 0.783 | 0.763 | +0.020 |
| **Context Recall** | 0.864 | 0.689 | +0.175 |
| **Context Precision**| 0.599 | 0.516 | +0.083 |
| **Average Score** | **0.749** | **0.656** | **+0.093** |

*Lưu ý: Chỉ số `answer_relevancy` bị vô hiệu hóa an toàn do giới hạn của OpenRouter (RAGAS mặc định yêu cầu OpenAI Embeddings cho metric này).*

**Kết luận đánh giá:** Cấu hình A (Hybrid + Reranking) cho thấy sự vượt trội toàn diện so với Cấu hình B (chỉ dùng Dense Search), đặc biệt là sự gia tăng mạnh mẽ của **Context Recall** (tăng thêm 17.5%). Điều này chứng tỏ sự kết hợp đa mô hình và việc thay đổi Embedding Model tiếng Việt đã giúp hệ thống cung cấp nguyên liệu văn bản chính xác hơn rất nhiều cho LLM xử lý.

---

## 4. Tự Đánh Giá và Bài Học Rút Ra
*(Trình bày ngắn gọn những gì bạn học được qua bài Lab này)*

- Hiểu rõ quy trình phân tách tài liệu (Document parsing & Chunking).
- Nắm vững kiến trúc RAG nâng cao (Hybrid Search, RRF, Cross-encoder, Fallback mechanism).
- Biết cách sử dụng thư viện RAGAS để định lượng chất lượng của RAG Pipeline thay vì chỉ "cảm tính".
- [Thêm bài học của riêng bạn...]
