"""Turn predicted roles into structured minutes. Every item keeps the span it came from.

Rules, not a language model, so nothing can be added that was not said:
- a person or deadline is recorded only when stated, otherwise "not stated";
- a later decision can mark an earlier suggestion, action or decision as not agreed,
  cancelled or changed, and the item then shows which turn did so;
- a recommendation is listed as a suggestion and never becomes an action.
"""
from __future__ import annotations

import re
from collections import Counter

from .textutil import terms

NOT_STATED = "not stated"
_ACCEPT = re.compile(r"^(?:yes,?\s*)?(?:i (?:accept|agree|confirm|will do|can do)|agreed|understood|accepted|noted)\b"
                     r"[^.]{0,40}\.?$", re.I)
_FIRST = re.compile(r"\bI(?:'|’)?(?:\s+(?:will|shall|can|am going to|accept)|ll\b)", re.I)
_NOT_TASK = re.compile(r"^\s*(?:I|we|[A-Z][a-z]+)\s+(?:will|shall)\s+not\b", re.I)
_CANCEL = re.compile(r"\b(not agreed|no longer|cancel\w*|withdraw\w*|will not|do not|not to|drop(?:ped)?|reject\w*|"
                     r"defer\w*|postpone\w*|on hold|no one is authorised|instead of|rather than|replac\w+|supersed\w+)\b", re.I)
_CHANGE = re.compile(r"\b(instead|revis\w+|mov\w+ (?:it |this |that )?to|extend\w*|chang\w+|now|new (?:date|deadline)|"
                     r"rather than|replac\w+)\b", re.I)
_NO_OWNER = re.compile(r"\b(?:not|no one|nobody|have not)\b[^.]{0,40}\b(?:assigned|owner|person|responsible)\b|"
                       r"\bunassigned\b|\bsomeone\b|\bsomebody\b", re.I)
_NO_DUE = re.compile(r"\b(?:not|no|without)\b[^.]{0,45}\b(?:deadline|date|due)\b", re.I)
_DOC = re.compile(r"\b(?:(?:signed|original|readable|certified|bank|payment|missing|supporting|scanned|complete|"
                  r"inspection|delivery|medical|purchase|lease|sale|draft|final)\s+)*(?:statements?(?: entries)?|"
                  r"certificates?|advice|agreements?|contracts?|invoices?|receipts?|records?|deeds?|photographs?|photos?|"
                  r"letters?|reports?|cop(?:y|ies)|e-?mails?|logs?|registers?|notices?|documents?)\b", re.I)
_NEED = re.compile(r"\b(collect|obtain|ask (?:for|the)|request|send|get|find|locate|need|missing|not (?:been )?(?:found|"
                   r"received|checked|located|available)|have not checked|do not have|unavailable|incomplete|no copy|"
                   r"readable copy)\b", re.I)


def _item(s: dict, **extra) -> dict:
    return {"text": s["text"], "speaker": s["speaker"], "turn_id": s["turn_id"], "span_id": s["span_id"],
            "start": s["offset_start"], "end": s["offset_end"], **extra}


def _owner(text: str, speaker: str, people: list[str]) -> str | None:
    if _NO_OWNER.search(text):
        return None
    for p in people:
        if re.match(rf"\s*(?:and\s+)?{re.escape(p)}\b\s*(?:,|will\b|shall\b|to\b|is to\b|please\b|can you\b)", text) or \
                re.search(rf"\b{re.escape(p)}\s+(?:will|shall|is to|has agreed to)\b", text):
            return p
        if re.search(rf",\s*{re.escape(p)}\s*[.?]?$", text) and re.match(r"\s*(?:please|can you)\b", text, re.I):
            return p
    return speaker if _FIRST.search(text) else None


def _related(a: str, b: str, topic: set) -> bool:
    """Do two spans talk about the same thing? Needs two shared content words, and a third of the shorter.
    Words used all through the meeting (the matter's own name) say nothing about that, so they are ignored."""
    x, y = set(terms(a)) - topic, set(terms(b)) - topic
    both = x & y
    return len(both) >= 2 and len(both) >= min(len(x), len(y)) / 3


def build(spans: list[dict], roles: list[tuple[str, float]]) -> dict:
    """`roles` are the model's predictions, one (role, probability) per span."""
    assert len(spans) == len(roles)
    people = list(dict.fromkeys(s["speaker"] for s in spans))
    rows = [(s, r[0]) for s, r in zip(spans, roles)]
    out = {k: [] for k in ("statements", "legal_points", "decisions", "actions", "undertakings", "suggestions",
                           "documents_needed", "risks", "questions", "dates")}
    simple = {"FACT": "statements", "DOCUMENT_STATUS": "statements", "LEGAL_REFERENCE": "legal_points",
              "LEGAL_INTERPRETATION": "legal_points", "RISK": "risks", "OPEN_QUESTION": "questions",
              "SCHEDULED_EVENT": "dates", "DEADLINE": "dates"}
    order = {s["span_id"]: i for i, (s, _) in enumerate(rows)}
    turn_owner = {}
    turns = {}
    for s in spans:
        turns.setdefault(s["turn_id"], set()).update(terms(s["text"]))
    in_turns = Counter(t for words in turns.values() for t in words)
    topic = {t for t, n in in_turns.items() if n >= max(4, len(turns) * 0.2)}
    for i, (s, role) in enumerate(rows):
        if role in simple:
            out[simple[role]].append(_item(s, role=role))
        elif role == "DECISION":
            out["decisions"].append(_item(s, status="stands", changed_by=None))
        elif role == "RECOMMENDATION":
            out["suggestions"].append(_item(s, status="suggestion only", changed_by=None))
        elif role == "ACTION_ITEM":
            if _ACCEPT.match(s["text"]):  # "I accept that action." confirms the last task given to this speaker
                prev = next((a for a in reversed(out["actions"]) if a["owner"] == s["speaker"]
                             and a["speaker"] != s["speaker"]), None)
                if prev:
                    prev["accepted_in"] = s["turn_id"]
                continue
            if _NOT_TASK.match(s["text"]):  # a promise not to do something is not a task to do
                out["undertakings"].append(_item(s))
                continue
            owner = _owner(s["text"], s["speaker"], people)
            if owner:
                turn_owner[s["turn_id"]] = owner
            elif re.match(r"\s*(?:please\s+)?(?:and\s+)?[A-Z]?[a-z]+\s+(?:the|a|an|any|your|it|them)\b", s["text"]) \
                    and not re.match(r"\s*we\b", s["text"], re.I) and not _NO_OWNER.search(s["text"]):
                owner = turn_owner.get(s["turn_id"])  # an instruction that continues the same turn's assignment
            due = due_span = None
            for t, r in rows[i + 1:i + 3]:
                if t["turn_id"] != s["turn_id"] or r == "ACTION_ITEM":
                    break
                if r == "DEADLINE" and not _NO_DUE.search(t["text"]):
                    due, due_span = t["text"].strip(" .;"), t["span_id"]
                    break
            out["actions"].append(_item(s, owner=owner or NOT_STATED, deadline=due or NOT_STATED, deadline_span=due_span,
                                        status="open", changed_by=None, accepted_in=None))
        named = re.sub(r"\b(?:will|to|I'll) (?:report|record|notice|contract)\b|\brelating to .*?(?=\band\b|$)", " ", s["text"])
        if role in ("ACTION_ITEM", "DOCUMENT_STATUS") and _DOC.search(named) and _NEED.search(s["text"]) \
                and not _NOT_TASK.match(s["text"]):
            names = list(dict.fromkeys(m.group(0).lower() for m in _DOC.finditer(named)))
            out["documents_needed"].append(_item(s, documents=names))

    # later context: explicit gaps, cancellations and changes
    for s, role in rows:
        i = order[s["span_id"]]
        for a in out["actions"]:
            j = order[a["span_id"]]
            if 0 < i - j <= 3 and s["turn_id"] == a["turn_id"] and role != "ACTION_ITEM":
                if (_NO_OWNER.search(s["text"]) and a["owner"] == NOT_STATED) or \
                        (_NO_DUE.search(s["text"]) and a["deadline"] == NOT_STATED):
                    a.setdefault("gap_note", s["text"])
        if role not in ("DECISION", "DEADLINE", "ACTION_ITEM"):
            continue
        for kind in ("actions", "suggestions", "decisions"):
            for a in out[kind]:
                if order[a["span_id"]] >= i or a["turn_id"] == s["turn_id"] or not _related(a["text"], s["text"], topic):
                    continue
                if role == "DECISION" and _CANCEL.search(s["text"]):
                    a["status"] = "not agreed" if kind == "suggestions" else "cancelled or replaced"
                    a["changed_by"] = {"turn_id": s["turn_id"], "span_id": s["span_id"], "text": s["text"]}
                elif role == "DECISION" and kind != "suggestions" and _CHANGE.search(s["text"]):
                    a["status"] = "changed later"
                    a["changed_by"] = {"turn_id": s["turn_id"], "span_id": s["span_id"], "text": s["text"]}
    # a repeated task with a new date replaces the earlier date
    for n, a in enumerate(out["actions"]):
        for b in out["actions"][n + 1:]:
            if a["owner"] == b["owner"] != NOT_STATED and b["deadline"] not in (NOT_STATED, a["deadline"]) \
                    and a["deadline"] != NOT_STATED and _related(a["text"], b["text"], topic) and _CHANGE.search(b["text"]):
                a["status"] = "deadline changed later"
                a["changed_by"] = {"turn_id": b["turn_id"], "span_id": b["span_id"], "text": b["text"]}
    return out
