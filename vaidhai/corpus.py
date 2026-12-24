"""Load the clean corpus and split it into passages with exact source offsets.

Rules: split on blank lines, merge consecutive short paragraphs up to about
CHUNK_TARGET_MAX words, split any paragraph over CHUNK_HARD_MAX words at sentence
ends, and never cross record boundaries. Offsets are zero-based code points,
end-exclusive, into the supplied text, so doc["text"][start:end] == passage text.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict

from . import config

_PARA = re.compile(r"\S(?:.*?\S)?(?=\n\s*\n|\s*\Z)", re.S)
_SENT_END = re.compile(r"(?<=[.;:?!])\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass
class Passage:
    passage_id: str
    document_id: str
    start: int
    end: int
    text: str
    page: int | None = None  # physical PDF page for statutory extracts

    def to_dict(self):
        return asdict(self)


def load_documents(path=config.CORPUS) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _paragraph_spans(text: str):
    for m in _PARA.finditer(text):
        yield m.start(), m.end()


def _split_long(text: str, start: int, end: int):
    """Split [start, end) at sentence ends into pieces of <= CHUNK_TARGET_MAX words."""
    seg = text[start:end]
    cuts = [0] + [m.end() for m in _SENT_END.finditer(seg)] + [len(seg)]
    pieces, cur_s, cur_words = [], 0, 0
    for a, b in zip(cuts, cuts[1:]):
        w = len(seg[a:b].split())
        if cur_words and cur_words + w > config.CHUNK_TARGET_MAX:
            pieces.append((cur_s, a))
            cur_s, cur_words = a, 0
        cur_words += w
    pieces.append((cur_s, len(seg)))
    out = []
    for a, b in pieces:
        piece = seg[a:b]
        lead = len(piece) - len(piece.lstrip())
        trail = len(piece.rstrip())
        if piece.strip():
            out.append((start + a + lead, start + a + trail))
    return out


def _page_for(doc: dict, start: int):
    for p in doc.get("page_map") or []:
        if p["offset_start"] <= start < p["offset_end"]:
            return p["page"]
    return None


def chunk_document(doc: dict) -> list[Passage]:
    text = doc["text"]
    units = []  # (start, end) after splitting over-long paragraphs
    for s, e in _paragraph_spans(text):
        if len(text[s:e].split()) > config.CHUNK_HARD_MAX:
            units.extend(_split_long(text, s, e))
        else:
            units.append((s, e))

    spans, cur = [], None
    for s, e in units:
        if cur is None:
            cur = [s, e]
            continue
        cur_words = len(text[cur[0]:cur[1]].split())
        add_words = len(text[s:e].split())
        # statutory extracts: never merge across a PDF page boundary
        same_page = _page_for(doc, cur[0]) == _page_for(doc, s)
        if same_page and (cur_words < config.CHUNK_MIN_WORDS or add_words < 25) \
                and cur_words + add_words <= config.CHUNK_TARGET_MAX:
            cur[1] = e
        else:
            spans.append(tuple(cur))
            cur = [s, e]
    if cur:
        spans.append(tuple(cur))

    did = doc["document_id"]
    return [
        Passage(f"{did}#{i:04d}", did, s, e, text[s:e], _page_for(doc, s))
        for i, (s, e) in enumerate(spans)
    ]


def build_passages(docs: list[dict]) -> list[Passage]:
    out = []
    for d in docs:
        out.extend(chunk_document(d))
    return out
