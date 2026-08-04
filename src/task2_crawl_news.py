"""
Task 2 — Crawl bài viết/thông báo về dịch vụ đại học.

Hướng dẫn:
    1. Crawl tối thiểu 5 bài viết từ trang công khai của một trường đại học.
    2. Sử dụng Crawl4AI hoặc thư viện crawling tương tự.
    3. Lưu output vào data/landing/news/
    4. Mỗi bài lưu 1 file JSON với metadata (url, title, date_crawled, content).

Cài đặt:
    pip install crawl4ai
    playwright install chromium   # bắt buộc — pip install crawl4ai KHÔNG tự tải browser binary,
                                   # thiếu bước này sẽ báo lỗi
                                   # "BrowserType.launch: Executable doesn't exist"

Gợi ý chủ đề: thông báo tuyển sinh, sự kiện, dịch vụ thư viện, hỗ trợ sinh viên, học bổng.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"


def setup_directory():
    """Tạo thư mục data/landing/news/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


# TODO: Điền danh sách URL bài viết cần crawl
ARTICLE_URLS = [
    "https://flss.vnu.edu.vn/hamburg-2026-hanh-trinh-trao-doi-van-hoa-va-hoc-tap-cua-hoc-sinh-thpt-chuyen-ngoai-ngu/",
    "https://flss.vnu.edu.vn/hoc-sinh-chuyen-ngoai-ngu-trai-nghiem-moi-truong-hoc-tap-quoc-te-tai-han-quoc/",
    "https://flss.vnu.edu.vn/thu-chuc-mung-tu-thay-hieu-truong-truong-thpt-chuyen-ngoai-ngu-gui-den-hoc-sinh-k58/",
    "https://flss.vnu.edu.vn/dau-an-hanh-trinh-chuyen-giao-luu-hoc-tap-tai-dai-loan-cua-hoc-sinh-truong-thpt-chuyen-ngoai-ngu-2026/",
    "https://flss.vnu.edu.vn/tram-ky-uc-k55-thanh-pho-cua-nhung-vi-sao/",
]


async def crawl_article(url: str) -> dict:
    """
    Crawl một bài viết và trả về dict chứa metadata + content.

    Returns:
        {
            "url": str,
            "title": str,
            "date_crawled": str (ISO format),
            "content_markdown": str
        }
    """
    from crawl4ai import AsyncWebCrawler

    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=url)
        
        # Lấy title từ metadata hoặc HTML
        title = ""
        if result.metadata:
            title = result.metadata.get("title") or result.metadata.get("og:title", "")
        
        if not title and result.html:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(result.html, "html.parser")
            title_el = soup.find(class_="title") or soup.find("h1") or soup.find("h2")
            if title_el:
                title = title_el.get_text().strip()

        return {
            "url": url,
            "title": title or "Unknown Title",
            "date_crawled": datetime.now().isoformat(),
            "content_markdown": result.markdown or "",
        }


async def crawl_all():
    """Crawl toàn bộ bài viết trong ARTICLE_URLS."""
    setup_directory()

    for i, url in enumerate(ARTICLE_URLS, 1):
        print(f"[{i}/{len(ARTICLE_URLS)}] Crawling: {url}")
        article = await crawl_article(url)

        # Lưu file JSON
        filename = f"article_{i:02d}.json"
        filepath = DATA_DIR / filename
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  ✓ Saved: {filepath}")


if __name__ == "__main__":
    if not ARTICLE_URLS:
        print("⚠ Hãy điền ARTICLE_URLS trước khi chạy!")
        print("Gợi ý: tìm trang thông báo/sự kiện trên trang chính thức của trường đại học")
    else:
        asyncio.run(crawl_all())
