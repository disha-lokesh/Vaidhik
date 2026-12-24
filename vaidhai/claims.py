"""Check whether a cited passage supports a statement.

Decisions: supported, unsupported, needs review. The checker compares who is speaking,
amounts, dates, negation and wording, against the cited text only. "Supported" means the
passage says it, not that the payment happened.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .payments import dates, money_values, show_date, show_money
from .registry import AccessDenied
from .textutil import flat, terms

SUPPORTED, UNSUPPORTED, REVIEW = "supported", "unsupported", "needs review"
WORDING_OK, WORDING_LOW = 0.6, 0.3   # shares of the statement's content words found in the passage

_COURT_FOUND = re.compile(r"\b(?:court|tribunal|judge)\b[^.]{0,30}\b(found|held|finds|holds|ruled|decided|concluded|"
                          r"established|determined)\b", re.I)
_AGREE = re.compile(r"\b(?:parties|both sides|both)\b[^.]{0,20}\b(agree|accept|admit|concede)", re.I)
_DISPUTE = re.compile(r"\b(disput\w+|den(?:y|ies|ied)|contest\w*|disagree\w*|refut\w+)\b", re.I)
_ESTABLISH = re.compile(r"\b(establish\w*|prove[sdn]?|confirm\w*|shows?|states?)\b", re.I)
_NOT_STATED = re.compile(r"\b(?:does|do|did) not (?:state|give|record|mention|specify|say)\b|\bnot (?:stated|recorded|"
                         r"given)\b", re.I)
_NEG = re.compile(r"\b(not|never|no|neither|nor|without)\b|n't\b", re.I)
_SPEAKERS = [("petitioner", r"\b(petition(?:er)?|claimant)\b"),
             ("respondent", r"\b(repl(?:y|ies)|respon(?:se|dent))\b"),
             ("court", r"\b(court|tribunal|judge)\b")]
_FRAME = set(terms("petitioner petition respondent response reply says states asserts claims alleges found finds "
                   "court establishes shows proves"))
_PAY_WORDS = re.compile(r"\b(paid|pays?|payment|received|receives?|receipt|remitted|transferred|credited|deposited)\b", re.I)
_NAME = re.compile(r"\b(?!The\b|INR\b)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")


@dataclass
class Cited:
    """The passage a statement cites. speaker is petitioner, respondent, court, or another author."""
    text: str
    speaker: str
    public_law: bool = False
    label: str = ""


def _speaker_in(text: str) -> str | None:
    hits = [(m.start(), who) for who, pat in _SPEAKERS if (m := re.search(pat, text, re.I))]
    return min(hits)[1] if hits else None


def _content(text: str) -> set:
    """Content words without amounts, dates or speaker words. Payment verbs count as one word."""
    for _, a, b in sorted(money_values(text) + dates(text), key=lambda x: -x[1]):
        text = text[:a] + " " + text[b:]
    return set(terms(_PAY_WORDS.sub("paid", text))) - _FRAME


def check(claim: str, cited: Cited) -> tuple[str, str]:
    """(decision, reason). Never sees the expected decision."""
    claim, ev = flat(claim), flat(cited.text)

    if _COURT_FOUND.search(claim) and cited.speaker != "court":
        return UNSUPPORTED, f"The statement reports a court finding, but the passage is the {cited.speaker}'s own account."
    if _AGREE.search(claim):
        if _DISPUTE.search(ev):
            return UNSUPPORTED, "The statement says the parties agree, but the passage records a dispute or denial."
        if not _AGREE.search(ev):
            return UNSUPPORTED, "The passage gives one side's account, so it cannot show agreement by both."

    missing_names = [n for n in _NAME.findall(claim) if not dates(n) and n.lower() not in ev.lower()]
    if cited.public_law and (missing_names or money_values(claim)):
        absent = [show_money(v) for v, *_ in money_values(claim) if v not in {x[0] for x in money_values(ev)}]
        if missing_names or absent:
            what = ", ".join(missing_names + absent)
            return UNSUPPORTED, f"The passage is genuine public law, but it does not mention {what}. " \
                                "A judgment about other parties cannot establish this private fact."

    who = _speaker_in(claim)
    if who and who != "court" and cited.speaker in ("petitioner", "respondent", "court") and who != cited.speaker:
        return UNSUPPORTED, f"The statement is attributed to the {who}, but the passage comes from the {cited.speaker}."

    c_dates, e_dates = [d for d, *_ in dates(claim)], [d for d, *_ in dates(ev)]
    if c_dates and not e_dates and _NOT_STATED.search(ev):
        return UNSUPPORTED, "The passage itself says the date is not stated, so it cannot support a date."
    for d in c_dates:
        if d not in e_dates:
            seen = ", ".join(map(show_date, e_dates)) or "no date"
            return UNSUPPORTED, f"The statement says {show_date(d)}; the passage says {seen}."
    c_amt, e_amt = [v for v, *_ in money_values(claim)], [v for v, *_ in money_values(ev)]
    for v in c_amt:
        if v not in e_amt:
            seen = ", ".join(map(show_money, e_amt)) or "no amount"
            return UNSUPPORTED, f"The statement says {show_money(v)}; the passage says {seen}."

    if bool(_NEG.search(claim)) != bool(_NEG.search(ev)):
        return (UNSUPPORTED if c_amt or c_dates else REVIEW), \
            "One of the two contains a negation (such as \"not\") and the other does not."
    words = _content(claim)
    share = len(words & _content(ev)) / len(words) if words else 0.0
    if missing_names:
        return REVIEW, f"The passage does not name {', '.join(missing_names)}, so a person should check who it refers to."
    if share >= WORDING_OK:
        same = " and ".join(filter(None, ["the same amount" if c_amt else "", "the same date" if c_dates else ""]))
        detail = f" with {same}" if same else ""
        return SUPPORTED, f"The passage states this{detail}. It is the {cited.speaker}'s assertion, not proof of payment." \
            if cited.speaker != "court" else f"The passage states this{detail}."
    if c_amt or c_dates:
        return REVIEW, "The amounts and dates match, but the wording differs, so a person should compare them."
    if share < WORDING_LOW:
        return UNSUPPORTED, "The passage is about something else."
    return REVIEW, "The passage overlaps with the statement but does not clearly say it."


def cited_from_file(access, evidence: dict) -> Cited:
    """Open the exact document version through the client's access layer. The passage is found in
    our own extracted text, so a quotation that is not in the file is never trusted."""
    from .payments import page_text, speaker_of
    text = page_text(access, evidence["document_id"], evidence.get("page") or 1, evidence.get("version_id"))
    if flat(evidence["exact_text"]) not in flat(text):
        raise LookupError("the quoted passage was not found in that document version")
    return Cited(evidence["exact_text"], speaker_of(text), False,
                 f"{evidence['document_id']} {evidence.get('version_id')}")


def check_reference(claim: str, evidence: dict, access, docs_by_id: dict) -> tuple[str, str]:
    """Check a statement against a cited record or client file, respecting client permissions."""
    did = evidence["document_id"]
    if did in docs_by_id:
        d = docs_by_id[did]
        text = d["text"][evidence["offset_start"]:evidence["offset_end"]]
        if evidence.get("text_sha256") not in (None, d["text_sha256"]):
            return REVIEW, "The cited text version differs from the library's copy."
        return check(claim, Cited(text, "court", True, d["title"]))
    try:
        return check(claim, cited_from_file(access, evidence))
    except AccessDenied:
        return UNSUPPORTED, "The cited file is not available in this client folder, so it was not opened and cannot be used."
    except (LookupError, KeyError):
        return REVIEW, "The cited passage could not be found in that document version."
