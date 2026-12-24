"""Turn an uploaded petition into a search question without typing.

Generic rule (nothing tied to the supplied file): keep the petition's sentences
that state the dispute or the research request, then strip identifiers, amounts
and dates, which are case facts, not legal issues. The fixed task question is
prepended, and the same derived text is used for every compared method.
"""
from __future__ import annotations

import re

import pymupdf

_ISSUE = re.compile(r"\b(research|whether|dispute[sd]?|denies|voluntar\w*|claims?|arbitration|"
                    r"settle\w*|certificate|prevent\w*|waive\w*|coerc\w*)\b", re.I)
_SKIP = re.compile(r"\b(synthetic|fictional|internal matter reference|must not appear)\b", re.I)
_STRIP = [
    re.compile(r"\b[A-Z]{1,5}(?:-[A-Z0-9]+)*-\d[\w-]*\b"),             # IDs like INV-2026-017
    re.compile(r"\b(?:INR|Rs\.?|₹)\s?[\d,]+(?:\.\d+)?\b"),            # amounts
    re.compile(r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|"
               r"October|November|December)\s+\d{4}\b"),                # dates
    re.compile(r"^P\d+\.\s*"),                                           # paragraph labels
]


def pdf_text(path) -> str:
    with pymupdf.open(path) as d:
        return "\n".join(page.get_text() for page in d)


def derive_question(petition_text: str, task_question: str) -> str:
    flat = re.sub(r"\s+", " ", petition_text.replace("ﬁ", "fi").replace("ﬂ", "fl"))
    sents = re.split(r"(?<=[.?!])\s+(?=P\d+\.|[A-Z])", flat)
    keep = []
    for s in sents:
        if _SKIP.search(s) or not _ISSUE.search(s):
            continue
        for pat in _STRIP:
            s = pat.sub("", s)
        s = re.sub(r"\s+", " ", s).strip()
        if len(s.split()) >= 4:
            keep.append(s)
    return task_question + " " + " ".join(keep)
