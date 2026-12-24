"""Native PDF text extraction with word boxes, followed by the quality gate."""
from __future__ import annotations

import pymupdf

from .quality import assess


def native_page(pdf_path, page_no: int) -> dict:
    """page_no is the physical viewer page, counted from 1."""
    with pymupdf.open(pdf_path) as pdf:
        if not 1 <= page_no <= len(pdf):
            raise ValueError(f"{pdf_path} has {len(pdf)} pages; asked for page {page_no}")
        page = pdf[page_no - 1]
        text = page.get_text("text")
        words = [[round(w[0], 1), round(w[1], 1), round(w[2], 1), round(w[3], 1), w[4]]
                 for w in page.get_text("words")]
    return {"text": text, "words": words, "quality": assess(text)}
