"""
Task 3 - Convert files in data/landing/ to Markdown.

Supported inputs:
    - data/landing/legal/: PDF, DOCX, DOC, HTML
    - data/landing/news/: JSON, HTML, TXT, MD

PDF/DOCX conversion uses MarkItDown. HTML conversion has a small local fallback
so crawled HTML can still become readable Markdown without extra dependencies.
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "standardized"

LEGAL_INPUTS = {".pdf", ".docx", ".doc", ".html", ".htm"}
NEWS_INPUTS = {".json", ".html", ".htm", ".txt", ".md"}
MIN_EXTRACTED_TEXT_CHARS = 200


class _MarkdownHTMLParser(HTMLParser):
    """Small HTML-to-Markdown converter for crawled article pages."""

    BLOCK_TAGS = {
        "article",
        "body",
        "div",
        "footer",
        "header",
        "li",
        "main",
        "ol",
        "p",
        "section",
        "table",
        "tbody",
        "td",
        "th",
        "thead",
        "tr",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0
        self.href_stack: list[str | None] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs_dict = dict(attrs)

        if tag in {"script", "style", "noscript"}:
            self.skip_depth += 1
            return

        if self.skip_depth:
            return

        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(tag[1])
            self._newline(2)
            self.parts.append("#" * level + " ")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "li":
            self._newline(1)
            self.parts.append("- ")
        elif tag == "a":
            self.href_stack.append(attrs_dict.get("href"))
            self.parts.append("[")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag in self.BLOCK_TAGS:
            self._newline(1)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()

        if tag in {"script", "style", "noscript"}:
            if self.skip_depth:
                self.skip_depth -= 1
            return

        if self.skip_depth:
            return

        if tag == "a":
            href = self.href_stack.pop() if self.href_stack else None
            self.parts.append(f"]({href})" if href else "]")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"} | self.BLOCK_TAGS:
            self._newline(2)

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        collapsed = re.sub(r"\s+", " ", data)
        text = collapsed.strip()
        if text:
            has_leading_space = bool(collapsed[:1].isspace())
            has_trailing_space = bool(collapsed[-1:].isspace())
            if (
                has_leading_space
                and self.parts
                and not self.parts[-1].endswith((" ", "\n", "[", "*"))
                and not text.startswith((".", ",", ":", ";", "!", "?", ")"))
            ):
                self.parts.append(" ")
            self.parts.append(text)
            if has_trailing_space:
                self.parts.append(" ")

    def get_markdown(self) -> str:
        text = "".join(self.parts)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\s+([.,:;!?])", r"\1", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"\[\s+", "[", text)
        text = re.sub(r"\s+\]", "]", text)
        return text.strip() + "\n"

    def _newline(self, count: int) -> None:
        current = "".join(self.parts[-2:])
        existing = len(current) - len(current.rstrip("\n"))
        missing = max(0, count - existing)
        if missing:
            self.parts.append("\n" * missing)


def _load_markitdown():
    try:
        from markitdown import MarkItDown
    except ImportError as exc:
        raise RuntimeError(
            'MarkItDown is required for PDF/DOC/DOCX conversion. Install with: '
            'pip install "markitdown[pdf]"'
        ) from exc
    return MarkItDown()


def _write_markdown(output_path: Path, content: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content.strip() + "\n", encoding="utf-8")
    print(f"  Saved: {output_path}")


def _metadata_header(title: str | None = None, **metadata: Any) -> str:
    lines = [f"# {title or 'Untitled'}", ""]
    for key, value in metadata.items():
        if value:
            label = key.replace("_", " ").title()
            lines.append(f"**{label}:** {value}")
    if len(lines) > 2:
        lines.extend(["", "---", ""])
    return "\n".join(lines)


def html_to_markdown(html: str, title: str | None = None, **metadata: Any) -> str:
    """Convert an HTML string to readable Markdown."""
    parser = _MarkdownHTMLParser()
    parser.feed(html)
    body = parser.get_markdown()
    return _metadata_header(title, **metadata) + body


def _result_markdown(result: Any) -> str:
    """Return MarkItDown output across old/new result shapes."""
    return (
        getattr(result, "markdown", None)
        or getattr(result, "text_content", None)
        or ""
    )


def _normalize_pdf_text(text: str) -> str:
    text = text.replace("\x0c", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_meaningful_text(text: str) -> bool:
    return len(re.sub(r"\s+", "", text)) >= MIN_EXTRACTED_TEXT_CHARS


def _pages_to_markdown(filepath: Path, page_texts: list[tuple[int, str]]) -> str:
    pages: list[str] = []
    for page_number, text in page_texts:
        cleaned = _normalize_pdf_text(text)
        if cleaned:
            pages.append(f"## Page {page_number}\n\n{cleaned}")
    return f"# {filepath.stem}\n\n" + "\n\n".join(pages)


def _extract_with_pypdf(filepath: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""

    pypdf_logger = logging.getLogger("pypdf")
    original_level = pypdf_logger.level
    pypdf_logger.setLevel(logging.ERROR)
    try:
        reader = PdfReader(str(filepath))
        page_texts = [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, 1)
        ]
    finally:
        pypdf_logger.setLevel(original_level)
    return _pages_to_markdown(filepath, page_texts)


def _extract_with_pdfplumber(filepath: Path) -> str:
    try:
        import pdfplumber
    except ImportError:
        return ""

    page_texts: list[tuple[int, str]] = []
    with pdfplumber.open(str(filepath)) as pdf:
        for page_number, page in enumerate(pdf.pages, 1):
            page_texts.append((page_number, page.extract_text() or ""))
    return _pages_to_markdown(filepath, page_texts)


def pdf_to_markdown(filepath: Path) -> str:
    """Convert a PDF file to Markdown text.

    Prefer MarkItDown when installed, then try local text extractors. Scanned
    PDFs need OCR; without it, writing an almost-empty Markdown file is worse
    than skipping the source with a clear warning.
    """
    candidates: list[str] = []

    try:
        result = _load_markitdown().convert(str(filepath))
        candidates.append(_normalize_pdf_text(_result_markdown(result)))
    except RuntimeError as exc:
        warnings.warn(f"MarkItDown unavailable for {filepath.name}: {exc}")

    candidates.append(_extract_with_pypdf(filepath))
    candidates.append(_extract_with_pdfplumber(filepath))

    for text in candidates:
        if _is_meaningful_text(text):
            return text.strip()

    best = max(candidates, key=len, default="").strip()
    if _is_meaningful_text(best):
        return best

    raise RuntimeError(
        f"{filepath.name} appears to be a scanned/image PDF and no usable text "
        "could be extracted. Use an OCR-capable source PDF/DOCX, or OCR it first "
        "before running Task 3."
    )


def office_doc_to_markdown(filepath: Path) -> str:
    """Convert DOC/DOCX files to Markdown text using MarkItDown."""
    result = _load_markitdown().convert(str(filepath))
    return _result_markdown(result)


def file_to_markdown(filepath: Path, title: str | None = None, **metadata: Any) -> str:
    """Convert one local file to Markdown based on its extension."""
    suffix = filepath.suffix.lower()

    if suffix == ".pdf":
        return pdf_to_markdown(filepath)
    if suffix in {".doc", ".docx"}:
        return office_doc_to_markdown(filepath)
    if suffix in {".html", ".htm"}:
        return html_to_markdown(filepath.read_text(encoding="utf-8"), title, **metadata)
    if suffix == ".md":
        return filepath.read_text(encoding="utf-8")
    if suffix == ".txt":
        text = filepath.read_text(encoding="utf-8")
        return _metadata_header(title or filepath.stem, **metadata) + text

    raise ValueError(f"Unsupported file type: {filepath}")


def json_article_to_markdown(filepath: Path) -> str:
    """Convert a crawled JSON article to Markdown."""
    data = json.loads(filepath.read_text(encoding="utf-8"))

    title = data.get("title") or filepath.stem
    metadata = {
        "source": data.get("url"),
        "crawled": data.get("date_crawled") or data.get("crawled_at"),
    }

    markdown = (
        data.get("content_markdown")
        or data.get("markdown")
        or data.get("content_md")
    )
    if markdown:
        return _metadata_header(title, **metadata) + markdown

    html = data.get("content_html") or data.get("html")
    if html:
        return html_to_markdown(html, title, **metadata)

    content = data.get("content") or data.get("text") or ""
    return _metadata_header(title, **metadata) + content


def convert_legal_docs() -> int:
    """Convert legal PDF/DOC/DOCX/HTML files to data/standardized/legal/."""
    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not legal_dir.exists():
        print(f"Legal input directory not found: {legal_dir}")
        return 0

    converted = 0
    for filepath in sorted(legal_dir.iterdir()):
        if not filepath.is_file() or filepath.name.startswith("."):
            continue
        if filepath.suffix.lower() not in LEGAL_INPUTS:
            continue

        print(f"Converting legal: {filepath.name}")
        output_path = output_dir / f"{filepath.stem}.md"
        try:
            content = file_to_markdown(filepath, title=filepath.stem, source=filepath.name)
        except RuntimeError as exc:
            if output_path.exists():
                output_path.unlink()
                print(f"  Removed stale output: {output_path}")
            print(f"  Skipped: {exc}")
            continue
        _write_markdown(output_path, content)
        converted += 1

    if converted == 0:
        print(f"No legal files found in {legal_dir}")
    return converted


def convert_news_articles() -> int:
    """Convert crawled news JSON/HTML/TXT/MD files to data/standardized/news/."""
    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not news_dir.exists():
        print(f"News input directory not found: {news_dir}")
        return 0

    converted = 0
    for filepath in sorted(news_dir.iterdir()):
        if not filepath.is_file() or filepath.name.startswith("."):
            continue
        if filepath.suffix.lower() not in NEWS_INPUTS:
            continue

        print(f"Converting news: {filepath.name}")
        if filepath.suffix.lower() == ".json":
            content = json_article_to_markdown(filepath)
        else:
            content = file_to_markdown(filepath, title=filepath.stem, source=filepath.name)

        output_path = output_dir / f"{filepath.stem}.md"
        _write_markdown(output_path, content)
        converted += 1

    if converted == 0:
        print(f"No news files found in {news_dir}")
    return converted


def convert_all() -> dict[str, int]:
    """Convert all supported landing files to Markdown."""
    print("=" * 50)
    print("Task 3: Convert to Markdown")
    print("=" * 50)

    print("\n--- Legal Documents ---")
    legal_count = convert_legal_docs()

    print("\n--- News Articles ---")
    news_count = convert_news_articles()

    counts = {"legal": legal_count, "news": news_count}
    print(f"\nDone. Converted {sum(counts.values())} file(s). Output: {OUTPUT_DIR}")
    return counts


if __name__ == "__main__":
    convert_all()
