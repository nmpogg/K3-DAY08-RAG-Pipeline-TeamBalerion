# Báo Cáo Cá Nhân - Bài Tập Nhóm RAG Pipeline (Day 08)

**Họ và tên:** Trần Hoàng Vũ
**Vai trò trong nhóm:** Data Collection & Fallback System Engineer
**Mã số sinh viên:** 2A202602000

---

## 1. Vai Trò và Đóng Góp Cá Nhân

- [x] Hoàn thành Checkpoint 1 (Task 2): Xây dựng kịch bản tự động trích xuất các bài báo, tin tức sự kiện từ website trường, làm sạch và lưu vào `data/landing/news`.
- [x] Hoàn thành Checkpoint 3 (Task 8): Xây dựng module PageIndex Vectorless Search làm cơ chế Fallback (dự phòng). Khi hệ thống không tìm thấy kết quả phù hợp qua vector search thông thường, hệ thống sẽ tự động dùng PageIndex để quét qua mục lục tài liệu, cứu vãn các trường hợp truy vấn khó.
- [x] Đóng góp vào việc thiết kế kiến trúc xử lý lỗi và ngoại lệ cho Pipeline tổng thể (Task 9).

---

## 2. Các Quyết Định Kỹ Thuật (Technical Decisions)

### 2.1. Vectorless Fallback Search
- **Lý do:** Hệ thống RAG thông thường dựa 100% vào Vector Embedding, nếu model Embedding không hiểu truy vấn (Out of domain), nó sẽ trả về kết quả rác. Bằng cách thiết kế Task 8, mình tạo ra một lớp bảo vệ. Nếu cosine score của Semantic Search thấp hơn ngưỡng (Ví dụ: `SCORE_THRESHOLD = 0.2`), Fallback sẽ kích hoạt, duyệt qua các cấu trúc văn bản thuần túy (như Title, Header) để cố gắng tìm tài liệu.

### 2.2. Xử lý Dữ Liệu Tin Tức
- **Lý do:** Việc kết hợp cả văn bản pháp lý (luật cứng) và tin tức (sự kiện động) giúp RAG đa dạng hóa tri thức. Tuy nhiên tin tức có cấu trúc nhiễu hơn, nên việc parse và làm sạch cần thực hiện cẩn thận để tránh đưa HTML rác vào Chunking.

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

**Kết luận đánh giá:** Cấu hình A (bao gồm cơ chế Fallback của mình và Hybrid Search) hoạt động ổn định và chính xác hơn hẳn (tăng 0.093 điểm tổng trung bình). Việc Fallback hoạt động đúng lúc giúp ngăn chặn Chatbot bịa đặt thông tin (Hallucination) khi đối mặt với câu hỏi khó.

---

## 4. Tự Đánh Giá và Bài Học Rút Ra

- Hiểu rõ giới hạn của Vector Embeddings và tầm quan trọng của hệ thống dự phòng (Fallback).
- Nâng cao kỹ năng Data Scraping và xử lý dữ liệu thô.
- Nắm vững kiến trúc RAG nâng cao để xây dựng một chatbot đáng tin cậy.
