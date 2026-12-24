"""Read what a document says about a payment: status, amount and date, each with its sentence.

Everything is read from the selected document's text by general rules. Nothing here knows
the supplied amounts, dates or file names, and a value that is not stated stays missing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .textutil import flat, sentences

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]
MONEY = re.compile(r"(?:INR|Rs\.?|₹)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(lakhs?|crores?))?", re.I)
DATE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(_MONTHS) + r"),?\s+(\d{4})\b", re.I)
_DATE_US = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.I)
_DATE_NUM = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b")

PAID = re.compile(r"\b(paid|received|receipt|remitted|transferred|credited|deposited)\b", re.I)
UNPAID = re.compile(r"\b(unpaid|outstanding|remains? (?:due|payable)|balance|not (?:been )?(?:paid|received)|"
                     r"never (?:paid|received)|still owed)\b", re.I)
_FULL = re.compile(r"\b(?:completed|paid|settled|received|discharged|satisfied) in full\b|\bfully (?:paid|settled|"
                   r"received|discharged)\b|\bfull (?:and final )?(?:payment|settlement)\b|\bno (?:further )?amount is "
                   r"(?:due|owed)\b", re.I)
_PARTIAL = re.compile(r"\bonly\b[^.]{0,30}(?:INR|Rs|₹)|\bpart(?:ial|ly)?[- ](?:payment|paid)\b", re.I)
_DENY = re.compile(r"\b(den(?:y|ies|ied)|disputes?|not|never|no)\b", re.I)
_NO_DATE = re.compile(r"\b(?:does|do|did) not (?:state|give|record|mention|specify)\b[^.]*\bdate\b|\bdate\b[^.]*\b(?:is )?"
                      r"not (?:stated|given|recorded|known)\b|\bundated\b", re.I)


@dataclass
class Evidence:
    sentence: str
    start: int
    end: int
    document_id: str
    version_id: str
    page: int
    speaker: str = ""


@dataclass
class Field:
    value: object        # None when missing
    display: str
    evidence: Evidence | None = None
    note: str = ""

    @property
    def missing(self) -> bool:
        return self.value is None


def money_values(text: str) -> list[tuple[int, int, int]]:
    """(value, start, end) of each amount; "4,80,000" and "480,000" give the same value."""
    out = []
    for m in MONEY.finditer(text):
        v = float(m.group(1).rstrip(",").replace(",", ""))
        unit = (m.group(2) or "").lower()
        v *= 100_000 if unit.startswith("lakh") else 10_000_000 if unit.startswith("crore") else 1
        out.append((int(v), m.start(), m.end()))
    return out


def dates(text: str) -> list[tuple[str, int, int]]:
    """(ISO date, start, end) in reading order."""
    out = [(f"{int(m[3]):04d}-{_MONTHS.index(m[2].lower()) + 1:02d}-{int(m[1]):02d}", m.start(), m.end())
           for m in DATE.finditer(text)]
    out += [(f"{int(m[3]):04d}-{_MONTHS.index(m[1].lower()) + 1:02d}-{int(m[2]):02d}", m.start(), m.end())
            for m in _DATE_US.finditer(text)]
    out += [(f"{int(m[3]):04d}-{int(m[2]):02d}-{int(m[1]):02d}", m.start(), m.end())
            for m in _DATE_NUM.finditer(text) if int(m[2]) <= 12]
    return sorted(out, key=lambda x: x[1])


def show_date(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{int(d)} {_MONTHS[int(m) - 1].capitalize()} {y}"


def show_money(v: int) -> str:
    return f"INR {v:,}"


def page_text(access, document_id: str, page: int = 1, version_id: str | None = None) -> str:
    """The text the app uses for a page: native if it passed the quality gate, else OCR."""
    ex = {e["method"]: e for e in access.page(document_id, page, version_id)["extractions"]}
    native = ex.get("native")
    if native and native["quality"]["use_native"]:
        return native["text"]
    return ex["ocr"]["text"] if "ocr" in ex else ""


def speaker_of(text: str) -> str:
    """Who makes a document's statements, from its own heading."""
    head = flat(text[:300]).lower()
    if "petition" in head.split("synthetic")[0]:
        return "petitioner"
    if "response" in head.split("synthetic")[0] or "reply" in head:
        return "respondent"
    if re.search(r"\bin the .*court\b|judgment", head):
        return "court"
    if "note" in head:
        return "client note"
    return "document author"


def document_sentences(access, document_id: str, version_id: str | None = None) -> list:
    """Every sentence of one document version, as Evidence that opens its exact source."""
    v = access.version(document_id, version_id)
    sents, who = [], ""
    for page in range(1, (v["n_pages"] or 1) + 1):
        text = page_text(access, document_id, page, v["version_id"])
        who = who or speaker_of(text)
        for s, e in sentences(text):
            sents.append(Evidence(flat(text[s:e]), s, e, document_id, v["version_id"], page, who))
    return sents


def extract(access, document_id: str, version_id: str | None = None) -> dict:
    """{'status', 'amount', 'date'} -> Field, read from one document version."""
    return read_sentences(document_sentences(access, document_id, version_id))


def _asserted_full(sentence: str) -> bool:
    """A full-payment phrase that is not denied earlier in the same clause."""
    m = _FULL.search(sentence)
    if not m:
        return False
    clause = re.split(r"[;,]|\bbut\b", sentence[:m.start()])[-1]
    return not _DENY.search(clause)


def read_sentences(sents: list) -> dict:
    paid = None   # (amount, evidence, date or None)
    invoice = 0
    for ev in sents:
        t = ev.sentence
        for value, a, b in money_values(t):
            if re.search(r"\binvoice\b", t[:a], re.I) and not PAID.search(t):
                invoice = max(invoice, value)
        if paid or not PAID.search(t):
            continue
        if _NO_DATE.search(t):
            continue  # a sentence about a missing date does not itself report the payment
        # drop clauses about what is still owed, then take the amount next to the payment verb
        clauses, pos = [], 0
        for m in re.finditer(r";|,|\band\b|\bbut\b|\bwhile\b", t):
            if re.match(r",\d", t[m.start():]):
                continue
            clauses.append((pos, m.start())); pos = m.end()
        clauses.append((pos, len(t)))
        for a, b in clauses:
            c = t[a:b]
            if UNPAID.search(c) or not PAID.search(c):
                continue
            amounts = money_values(c)
            if not amounts:
                continue
            verb = PAID.search(c).start()
            value = min(amounts, key=lambda x: abs(x[1] - verb))[0]
            ds = dates(c)
            paid = (value, ev, ds[0][0] if ds else None)
            break

    full = next((ev for ev in sents if _asserted_full(ev.sentence)), None)
    partial = next((ev for ev in sents if _PARTIAL.search(ev.sentence) and PAID.search(ev.sentence)), None)
    unpaid = next((ev for ev in sents if UNPAID.search(ev.sentence) and MONEY.search(ev.sentence)), None)
    if partial or (paid and unpaid):
        status = Field("partial", "partially paid", partial or unpaid)
    elif full:
        status = Field("full", "fully paid", full)
    elif paid and invoice:
        status = Field("partial", "partially paid", paid[1]) if paid[0] < invoice else Field("full", "fully paid", paid[1])
    elif unpaid:
        status = Field("unpaid", "unpaid", unpaid)
    else:
        status = Field(None, "missing", note="This document does not state a payment status.")

    amount = Field(paid[0], show_money(paid[0]), paid[1]) if paid else \
        Field(None, "missing", note="This document does not state an amount paid or received.")
    if paid and paid[2]:
        date = Field(paid[2], show_date(paid[2]), paid[1])
    else:
        said = next((ev for ev in sents if _NO_DATE.search(ev.sentence)), None)
        date = Field(None, "missing", said, "This document says it does not give the payment date." if said
                     else "This document does not state the payment date.")
    return {"status": status, "amount": amount, "date": date}


def compare(left: dict, right: dict) -> list[dict]:
    """One row per field with a plain verdict. A missing value is never filled from the other side."""
    rows = []
    for key, name in (("status", "Payment status"), ("amount", "Amount paid or received"), ("date", "Payment date")):
        a, b = left[key], right[key]
        if a.missing and b.missing:
            verdict = "missing in both"
        elif a.missing or b.missing:
            verdict = "stated by one side only"
        else:
            verdict = "same" if a.value == b.value else "accounts conflict"
        rows.append({"field": name, "key": key, "left": a, "right": b, "verdict": verdict})
    return rows
