"""Character error rate and a guard for the tokens that change meaning.

CER = Levenshtein distance / reference length, on Unicode code points.
- exact: NFC only.
- whitespace-normalised: NFC, every whitespace run becomes one space, ends stripped.
The guard extracts amounts, dates and negations from two texts and lists any that
differ, because a low CER can hide "80,000" becoming "800,000" or a lost "NOT".
"""
from __future__ import annotations

import re
import unicodedata

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def ws_norm(s: str) -> str:
    return re.sub(r"\s+", " ", nfc(s)).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp: str, ref: str) -> float:
    return levenshtein(hyp, ref) / max(1, len(ref))


def cer_report(hyp: str, ref: str) -> dict:
    return {"cer_exact_nfc": round(cer(nfc(hyp), nfc(ref)), 4),
            "cer_whitespace_normalised": round(cer(ws_norm(hyp), ws_norm(ref)), 4),
            "ref_chars": len(ws_norm(ref))}


# --- meaning guard -------------------------------------------------------------
_AMOUNT = re.compile(r"(?:INR|Rs\.?|₹)?\s*([0-9०-९]{1,3}(?:,[0-9०-९]{2,3})+|[0-9०-९]{4,})(?:\s*(?:रुपये|रुपए|rupees))?", re.I)
_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
           "जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर")
_DATE = re.compile(r"\b([0-9०-९]{1,2})\s+(" + _MONTHS + r")\s*,?\s+([0-9०-९]{4})", re.I)
_NEG = re.compile(r"\b(not|no|never|nor|without|unpaid)\b|नहीं|न\s|बिना|अदत्त", re.I)


def amount_value(s: str) -> int:
    """'4,80,000' and '480,000' and '४,८०,०००' all become 480000."""
    return int(s.translate(_DEV_DIGITS).replace(",", ""))


def meaning_tokens(text: str) -> dict:
    t = nfc(text)
    return {
        "amounts": sorted(amount_value(m.group(1)) for m in _AMOUNT.finditer(t)),
        "dates": sorted(" ".join(g.translate(_DEV_DIGITS) for g in m.groups()) for m in _DATE.finditer(t)),
        "negations": len(_NEG.findall(t)),
    }


def meaning_guard(hyp: str, ref: str) -> dict:
    h, r = meaning_tokens(hyp), meaning_tokens(ref)
    issues = []
    for key in ("amounts", "dates"):
        missing = [x for x in r[key] if x not in h[key]]
        extra = [x for x in h[key] if x not in r[key]]
        if missing or extra:
            issues.append({"field": key, "missing": missing, "unexpected": extra})
    if h["negations"] != r["negations"]:
        issues.append({"field": "negations", "reference": r["negations"], "candidate": h["negations"]})
    return {"ok": not issues, "reference_tokens": r, "candidate_tokens": h, "issues": issues}
