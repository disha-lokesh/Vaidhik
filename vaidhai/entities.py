"""Entity tagging: rules first, spaCy for English names and organisations.

Labels: PERSON, ORG, DATE, AMOUNT, LAW_REF, REFERENCE_ID.
Every entity is an exact span of the page text it came from (offsets are zero-based
code points, end-exclusive), so clicking it can open and highlight its source.
Rules cover English and Hindi; spaCy (en_core_web_sm) adds PERSON and ORG for
English pages only. Where a spaCy entity overlaps a rule entity, the rule wins.
"""
from __future__ import annotations

import re
from functools import lru_cache

LABELS = ["PERSON", "ORG", "DATE", "AMOUNT", "LAW_REF", "REFERENCE_ID"]

_D = r"[0-9०-९]"
_EN_MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_HI_MONTHS = r"(?:जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|अक्तूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर)"
_NUM = _D + r"{1,3}(?:," + _D + r"{2,3})+(?:\.\d+)?|" + _D + r"+(?:\.\d+)?"

RULES = [
    ("AMOUNT", re.compile(r"(?:INR|Rs\.?|₹)\s*(?:" + _NUM + r")(?:\s*(?:lakhs?|crores?))?", re.I)),
    ("AMOUNT", re.compile(r"(?:" + _NUM + r")\s*(?:रुपये|रुपए|रु\.)")),
    ("DATE", re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+" + _EN_MONTHS + r",?\s+\d{4}\b")),
    ("DATE", re.compile(r"\b" + _EN_MONTHS + r"\s+\d{1,2},?\s+\d{4}\b")),
    ("DATE", re.compile(_D + r"{1,2}\s+" + _HI_MONTHS + r",?\s+" + _D + r"{4}")),
    ("DATE", re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{4}\b")),
    ("LAW_REF", re.compile(
        r"\b(?:Sections?|Secs?\.|ss?\.|u/s\.?)\s*\d+[A-Z]?(?:\s*\(\d+\))?"
        r"(?:\s+of\s+the\s+(?:[A-Z][a-z]+\s+){1,6}Act(?:,\s*\d{4})?)?")),
    ("LAW_REF", re.compile(r"\b(?:[A-Z][a-z]+\s+){1,6}(?:Act|Code)(?:,\s*\d{4}|\s+of\s+\d{4})")),
    ("LAW_REF", re.compile(r"धारा\s*" + _D + r"+(?:\s*\(" + _D + r"+\))?")),
    ("LAW_REF", re.compile(r"(?:[\u0900-\u097F]+\s){1,4}अधिनियम,?\s*" + _D + r"{4}")),
    ("REFERENCE_ID", re.compile(r"\b(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b")),
]

SPACY_MAP = {"PERSON": "PERSON", "ORG": "ORG"}


@lru_cache(maxsize=1)
def _nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["lemmatizer"])


def _overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def rule_entities(text: str) -> list[dict]:
    found = []
    for label, pat in RULES:
        for m in pat.finditer(text):
            e = {"start": m.start(), "end": m.end(), "text": m.group(0), "label": label, "source": "rule"}
            # keep the longest of overlapping rule matches (e.g. "Section 74 of the ... Act")
            clash = [f for f in found if _overlaps(f, e)]
            if all(e["end"] - e["start"] > f["end"] - f["start"] for f in clash):
                found = [f for f in found if f not in clash] + [e]
    return found


def spacy_entities(text: str) -> list[dict]:
    out = []
    for ent in _nlp()(text).ents:
        label = SPACY_MAP.get(ent.label_)
        if not label:
            continue
        s, e = ent.start_char, ent.end_char
        # trim spaCy's habit of swallowing line breaks and trailing punctuation
        while e > s and not text[e - 1].isalnum():
            e -= 1
        if text[s:e].endswith(("'s", "’s")):
            e -= 2  # possessive is not part of the name
        span = text[s:e]
        if "\n" in span or len(span) < 2 or span.isupper() and len(span) <= 3:
            continue  # cross-line spans and bare initials ("A", "B") are unreliable
        out.append({"start": s, "end": e, "text": span, "label": label, "source": "spacy"})
    return out


def tag(text: str, language: str = "en", use_spacy: bool = True) -> list[dict]:
    ents = rule_entities(text)
    if use_spacy and language == "en":
        for e in spacy_entities(text):
            if not any(_overlaps(e, r) for r in ents):
                ents.append(e)
    ents.sort(key=lambda e: (e["start"], e["end"]))
    for e in ents:
        assert text[e["start"]:e["end"]] == e["text"]
    return ents
