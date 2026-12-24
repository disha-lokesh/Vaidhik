"""Map an entity's character span to word boxes and draw it on the page image."""
from __future__ import annotations

import re

import pymupdf

_LIG = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})


def _norm(w: str) -> str:
    return re.sub(r"[^\w\u0900-\u0963\u0966-\u097F]", "", w.translate(_LIG)).lower()


def boxes_for(span_text: str, words: list, occurrence: int = 0) -> list:
    """Word boxes for the n-th consecutive run of page words that spells span_text."""
    target = [_norm(t) for t in span_text.split() if _norm(t)]
    if not target:
        return []
    norm_words = [_norm(w[4]) for w in words]
    seen = 0
    for i in range(len(words) - len(target) + 1):
        if norm_words[i:i + len(target)] == target:
            if seen == occurrence:
                return [w[:4] for w in words[i:i + len(target)]]
            seen += 1
    return []


def _joined(boxes: list) -> list:
    """One box per line of text, not one per word."""
    out = []
    for b in boxes:
        r = pymupdf.Rect(*b)
        if out and r.x0 >= out[-1].x0 and min(r.y1, out[-1].y1) - max(r.y0, out[-1].y0) > 0.5 * min(r.height, out[-1].height):
            out[-1] |= r
        else:
            out.append(r)
    return out


def render_with_boxes(pdf_path, page_no: int, boxes: list, dpi: int = 110) -> bytes:
    with pymupdf.open(pdf_path) as pdf:
        page = pdf[page_no - 1]
        for r in _joined(boxes):
            page.draw_rect(r + (-1.5, -1.5, 1.5, 1.5), color=(0.85, 0.1, 0.1), width=1.6)
        return page.get_pixmap(dpi=dpi).tobytes("png")
