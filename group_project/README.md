# Bài Tập Nhóm — University Services RAG Chatbot

## Mục Tiêu

Sau khi hoàn thành bài cá nhân, nhóm ngồi lại để xây dựng **1 trong 2 sản phẩm**:

---

## Yêu cầu 1: Sản phẩm nhóm RAG Chatbot

Xây dựng chatbot trả lời câu hỏi về dịch vụ và chính sách đại học liên quan.

**Yêu cầu:**
- Giao diện chat (Streamlit / Gradio / Chainlit)
- Trả lời có citation (dựa trên Task 10)
- Hỗ trợ follow-up questions (conversation memory)
- Hiển thị source documents đã dùng

**Stack gợi ý:**
```
Chainlit/Streamlit → Retrieval (Task 9) → Generation (Task 10) → Display
```

---

## Yêu cầu 2: RAG Evaluation Pipeline

Sử dụng **1 trong 3 framework** sau để evaluate pipeline RAG của nhóm:

### Framework lựa chọn

| Framework | Cài đặt | Đặc điểm |
|-----------|---------|-----------|
| [DeepEval](https://github.com/confident-ai/deepeval) | `pip install deepeval` | Nhiều metric built-in, dễ integrate với pytest |
| [RAGAS](https://github.com/explodinggradients/ragas) | `pip install ragas` | Chuẩn industry cho RAG eval, 3 trục chính |
| [TruLens](https://github.com/truera/trulens) | `pip install trulens` | Dashboard UI, feedback functions mạnh |

### Yêu cầu Evaluation

1. **Tạo Golden Dataset** — tối thiểu 15 cặp Q&A (question, expected_answer, expected_context)
2. **Chạy evaluation** trên toàn bộ golden dataset với các metrics sau:
   - **Faithfulness** — câu trả lời có bám đúng context không?
   - **Answer Relevance** — câu trả lời có đúng câu hỏi không?
   - **Context Recall** — retriever có lấy đủ evidence không?
   - **Context Precision** — trong context lấy về, bao nhiêu % thực sự hữu ích?
3. **So sánh A/B** — chạy eval trên ít nhất 2 config khác nhau (ví dụ: có reranking vs không reranking, hoặc hybrid vs dense-only)
4. **Báo cáo** — bảng điểm + phân tích worst performers + đề xuất cải tiến

Xem code mẫu (DeepEval/RAGAS/TruLens) chi tiết trong `README.md` gốc mục "Yêu cầu 2".

### Deliverable Evaluation

- [ ] File `group_project/evaluation/golden_dataset.json` — 15+ cặp Q&A
- [ ] File `group_project/evaluation/eval_pipeline.py` — script chạy evaluation
- [ ] File `group_project/evaluation/results.md` — bảng điểm + phân tích
- [ ] So sánh A/B ít nhất 2 configs

---

## Yêu Cầu Chung

1. **Tích hợp pipeline** từ bài cá nhân của các thành viên
2. **Demo hoạt động được** trong buổi trình bày (chạy local hoặc deploy)
3. **Evaluation pipeline** chạy được và có báo cáo kết quả
4. **Code push lên repository** chung của nhóm
5. **README** mô tả kiến trúc và phân công (điền bên dưới)

---

## Kiến Trúc Hệ Thống

```mermaid
graph TD
    User([Người dùng]) --> UI[Giao diện Chatbot<br>Streamlit]
    
    subgraph Data Pipeline
        Doc[PDF, Bài Báo] --> T3[MarkItDown<br>Task 3] --> MD[Markdown Files]
        MD --> T4[Chunking & Indexing<br>Task 4]
        T4 --> VectorDB[(ChromaDB)]
        MD --> T6[BM25 Indexing<br>Task 6]
        T6 --> BM25[(Lexical DB)]
    end
    
    subgraph Retrieval Pipeline - Task 9
        UI -->|Query| T5[Semantic Search<br>Task 5]
        UI -->|Query| T6S[Lexical Search<br>Task 6]
        T5 <--> VectorDB
        T6S <--> BM25
        T5 --> RRF[Reranking RRF<br>Task 7]
        T6S --> RRF
        RRF --> Check{Score < 0.2?}
        Check -->|Yes| T8[Fallback Vectorless<br>Task 8]
        T8 -.-> MD
        Check -->|No| OutputR[Top K Context]
    end
    
    subgraph Generation - Task 10
        OutputR --> LLM[LLM API<br>OpenRouter]
        T8 --> LLM
        LLM --> Formatter[Tạo câu trả lời & Citation]
    end
    
    Formatter --> UI
```

---

## Phân Công Công Việc

| Thành viên | MSSV | Nhiệm vụ | Trạng thái |
|-----------|------|----------|------------|
| Nguyễn Văn Đại | 2A202601245 | Task 1 (Data Legal), Task 6 (Lexical Search) | Hoàn thành |
| Trần Hoàng Vũ | 2A202602000 | Task 2 (Data News), Task 8 (Fallback Vectorless) | Hoàn thành |
| Ngô Minh Phong | 2A202602025 | Task 4, 5, 7, 9 (Core Retrieval, Indexing, Hybrid, Rerank) | Hoàn thành |
| Nguyễn Thùy Trang | 2A202601559 | Task 3 (Markdown Convert), Task 10 (Generation & UI) | Hoàn thành |

---

## Hướng Dẫn Chạy

```bash
# Cài đặt dependencies
pip install -r requirements.txt

# Chạy app
streamlit run app.py
# hoặc
chainlit run app.py
```

---

## Lưu ý

Hãy giữ lại repo này nếu như bạn học track 3 giai đoạn 2, chúng ta sẽ phát triển tiếp dự án lên knowledge graph để khắc phục các câu hỏi hóc búa khi có các câu hỏi khó.
