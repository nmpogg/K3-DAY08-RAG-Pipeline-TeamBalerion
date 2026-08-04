# Báo Cáo Cá Nhân - Bài Tập Nhóm RAG Pipeline (Day 08)

**Họ và tên:** Nguyễn Thùy Trang
**Vai trò trong nhóm:** Data Parsing & LLM Generation Engineer
**Mã số sinh viên:** 2A202601559

---

## 1. Vai Trò và Đóng Góp Cá Nhân

- [x] Hoàn thành Checkpoint 1 (Task 3): Viết script chuyển đổi toàn bộ file văn bản tĩnh/PDF thu thập được (từ Task 1, 2) sang định dạng Markdown chuẩn hóa (`data/standardized/`) sử dụng công cụ `MarkItDown`.
- [x] Hoàn thành Checkpoint 4 (Task 10): Phụ trách khâu "Generation". Viết prompt cho LLM, format context và inject metadata (citations) vào Prompt. Đảm bảo Chatbot luôn dẫn nguồn thông tin chính xác phía sau câu trả lời.
- [x] Chịu trách nhiệm chính tích hợp tính năng tạo UI (Giao diện Chatbot bằng Streamlit) và hiển thị Citation minh bạch cho người dùng (app.py).

---

## 2. Các Quyết Định Kỹ Thuật (Technical Decisions)

### 2.1. Sử dụng MarkItDown để chuyển đổi PDF
- **Lý do:** Khác với OCR hay thư viện đọc PDF thông thường, MarkItDown giữ nguyên được cấu trúc Header (H1, H2) và Table. Điều này rất quan trọng để khi đưa vào Chunking, các metadata về tiêu đề đoạn văn bản không bị mất đi, giúp quá trình Embedding chuẩn xác hơn.

### 2.2. Prompt Engineering có Citation (Task 10)
- **Lý do:** Vấn đề lớn nhất của LLM là Halucination. Mình đã format Context đưa vào Prompt dưới dạng: `[ID: source.md] Nội dung...`. Đồng thời yêu cầu LLM trong System Prompt phải luôn trích dẫn bằng cú pháp `[Nguồn: ID]` ở cuối câu. Điều này giúp tăng tính minh bạch của sản phẩm, người dùng có thể đối chiếu lại luật gốc.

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

**Kết luận đánh giá:** Việc định dạng Context sạch (Task 3) và thiết kế Prompt chặt chẽ (Task 10) đã góp phần tạo nên điểm **Faithfulness** rất cao (0.783). Câu trả lời tạo ra bám sát vào Context do Retriever trả về, hạn chế được việc mô hình tự chế ra thông tin không có trong tài liệu của trường ĐHQGHN.

---

## 4. Tự Đánh Giá và Bài Học Rút Ra

- Biết cách tiền xử lý dữ liệu PDF phức tạp thành Markdown sạch.
- Cải thiện kỹ năng Prompt Engineering đặc biệt là kỹ thuật bắt LLM dẫn nguồn minh bạch.
- Học cách kết nối LLM Pipeline (LangChain, OpenRouter API) với giao diện tương tác trực quan qua Streamlit.
