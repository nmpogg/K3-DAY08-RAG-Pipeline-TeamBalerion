"""
Task 8 — PageIndex Vectorless RAG.

Đăng ký tài khoản tại: https://pageindex.ai/
SDK & sample code: https://github.com/VectifyAI/PageIndex

PageIndex cho phép RAG mà không cần vector store — sử dụng
structural understanding của document thay vì embedding.

Cài đặt:
    pip install pageindex fpdf2

Hướng dẫn:
    1. Set PAGEINDEX_API_KEY trong .env
    2. Chạy upload_documents() một lần để upload toàn bộ markdown
    3. Dùng pageindex_search() để query

Lưu ý: API `/retrieval` của PageIndex hiện đã deprecated (vẫn hoạt động, nhưng response
có field "deprecation" cảnh báo) và trả kết quả trong "retrieved_nodes" — mỗi node có
"relevant_contents": list[list[{section_title, relevant_content}]]. In response thật ra
(json.dumps(...)) trước khi viết logic parse, đừng đoán schema từ ví dụ code cũ.
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"

# File lưu mapping md_filename -> doc_id để tránh upload lại
DOC_ID_CACHE = Path(__file__).parent.parent / "data" / "pageindex_doc_ids.json"

# Timeout và retry config
POLL_INTERVAL = 3   # giây giữa mỗi lần poll
MAX_POLL_ATTEMPTS = 30  # tối đa ~90 giây chờ


def _load_doc_id_cache() -> dict:
    """Load cached doc_ids từ file JSON."""
    if DOC_ID_CACHE.exists():
        try:
            return json.loads(DOC_ID_CACHE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_doc_id_cache(cache: dict):
    """Lưu doc_ids vào file JSON."""
    DOC_ID_CACHE.parent.mkdir(parents=True, exist_ok=True)
    DOC_ID_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _md_to_pdf_bytes(md_path: Path) -> bytes:
    """
    Convert markdown file sang PDF bytes đơn giản bằng fpdf2.
    PageIndex nhận PDF, không nhận .md trực tiếp.
    """
    from fpdf import FPDF

    content = md_path.read_text(encoding="utf-8")
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)

    for line in content.split("\n"):
        # Bỏ ký tự markdown đặc biệt đơn giản
        clean = line.strip()
        if clean.startswith("#"):
            # Heading
            level = len(clean) - len(clean.lstrip("#"))
            text = clean.lstrip("# ").strip()
            pdf.set_font("Helvetica", "B", size=max(8, 14 - level * 2))
            pdf.multi_cell(0, 6, txt=text)
            pdf.set_font("Helvetica", size=10)
        else:
            if clean:
                try:
                    pdf.multi_cell(0, 5, txt=clean)
                except Exception:
                    pdf.multi_cell(0, 5, txt=clean.encode("latin-1", errors="replace").decode("latin-1"))
            else:
                pdf.ln(3)

    return pdf.output()


def upload_documents() -> dict:
    """
    Upload toàn bộ markdown documents lên PageIndex.
    Bỏ qua file đã upload (cache doc_id theo tên file).

    Returns:
        dict mapping filename -> doc_id
    """
    if not PAGEINDEX_API_KEY:
        print("⚠ PAGEINDEX_API_KEY chưa được set trong .env")
        return {}

    from pageindex import PageIndexClient

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    cache = _load_doc_id_cache()

    for md_file in sorted(STANDARDIZED_DIR.rglob("*.md")):
        if md_file.name.startswith("."):
            continue

        if md_file.name in cache:
            print(f"  ✓ Already uploaded: {md_file.name} → {cache[md_file.name]}")
            continue

        try:
            print(f"  Uploading: {md_file.name}...")
            pdf_bytes = _md_to_pdf_bytes(md_file)

            # submit_document nhận file path hoặc bytes
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(pdf_bytes)
                tmp_path = tmp.name

            resp = client.submit_document(tmp_path)
            os.unlink(tmp_path)

            doc_id = resp.get("doc_id") or resp.get("id") or resp.get("document", {}).get("id")
            if doc_id:
                cache[md_file.name] = doc_id
                _save_doc_id_cache(cache)
                print(f"  ✓ Uploaded: {md_file.name} → {doc_id}")
            else:
                print(f"  ⚠ No doc_id in response: {resp}")

        except Exception as e:
            print(f"  ✗ Failed {md_file.name}: {e}")

    return cache


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval sử dụng PageIndex.
    Dùng làm fallback khi hybrid search không có kết quả tốt.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': 'pageindex'   # Đánh dấu nguồn retrieval
        }
    """
    if not PAGEINDEX_API_KEY:
        return []

    try:
        from pageindex import PageIndexClient
    except ImportError:
        return []

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    cache = _load_doc_id_cache()

    if not cache:
        # Chưa upload → upload trước
        cache = upload_documents()

    if not cache:
        return []

    results = []
    rank = 0

    # Query từng document, tổng hợp kết quả
    for filename, doc_id in list(cache.items()):
        if len(results) >= top_k:
            break
        try:
            # Submit query
            resp = client.submit_query(doc_id=doc_id, query=query)
            retrieval_id = resp.get("retrieval_id") or resp.get("id")
            if not retrieval_id:
                continue

            # Poll cho đến khi completed
            retrieval = None
            for attempt in range(MAX_POLL_ATTEMPTS):
                time.sleep(POLL_INTERVAL)
                retrieval = client.get_retrieval(retrieval_id)
                status = retrieval.get("status", "")
                if status in ("completed", "done", "success"):
                    break
                if status in ("failed", "error"):
                    break

            if retrieval is None:
                continue

            # Parse retrieved_nodes
            # Schema: {"retrieved_nodes": [{"relevant_contents": [[{section_title, relevant_content}]]}]}
            nodes = retrieval.get("retrieved_nodes", [])
            for node in nodes:
                for group in node.get("relevant_contents", []):
                    for item in group if isinstance(group, list) else [group]:
                        content = (
                            item.get("relevant_content")
                            or item.get("content")
                            or str(item)
                        )
                        if not content:
                            continue
                        rank += 1
                        # Gán score theo rank (1/rank), PageIndex không trả score trực tiếp
                        results.append({
                            "content": content,
                            "score": round(1.0 / rank, 4),
                            "metadata": {
                                "section": item.get("section_title", ""),
                                "source_file": filename,
                                "doc_id": doc_id,
                            },
                            "source": "pageindex",
                        })
                        if len(results) >= top_k:
                            break
                    if len(results) >= top_k:
                        break
                if len(results) >= top_k:
                    break

        except Exception as e:
            print(f"  ⚠ PageIndex query failed for {filename}: {e}")
            continue

    return results[:top_k]


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("⚠ Hãy set PAGEINDEX_API_KEY trong file .env")
        print("  Đăng ký tại: https://pageindex.ai/")
    else:
        print("Uploading documents...")
        doc_ids = upload_documents()
        print(f"  Total docs: {len(doc_ids)}")

        print("\nTest query: 'học phí và học bổng'")
        results = pageindex_search("học phí và học bổng", top_k=3)
        if results:
            for r in results:
                print(f"  [{r['score']:.4f}] {r['content'][:100]}...")
        else:
            print("  (Không có kết quả)")


