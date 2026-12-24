"""Metadata filters applied inside each retriever, before fusion.

A null filter value means no filter. When a filter IS set and a record's metadata
is unknown (null), the record is excluded and the reason is recorded, so the UI
can say why it was left out rather than dropping it silently.
"""
from __future__ import annotations

import re
from datetime import date

FIELDS = ("court", "decision_date_to", "decision_date_from", "document_type")


def parse_date(text: str) -> str | None:
    """YYYY-MM-DD, a bare year (its last day), or None for an empty box. Anything else raises ValueError."""
    text = text.strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}", text):
        return f"{text}-12-31"
    return date.fromisoformat(text).isoformat()


def allowed_documents(docs: list[dict], query: dict):
    court = query.get("court")
    date_to = query.get("decision_date_to")
    date_from = query.get("decision_date_from")
    dtype = query.get("document_type")
    allowed, excluded = set(), {}
    for d in docs:
        reasons = []
        if dtype and d.get("document_type") != dtype:
            reasons.append(f"document_type is {d.get('document_type')!r}, filter wants {dtype!r}")
        if court:
            if d.get("court") is None:
                reasons.append("court unknown (null) while a court filter is set")
            elif d["court"] != court:
                reasons.append(f"court is {d['court']!r}")
        if date_to or date_from:
            dd = d.get("decision_date")
            if dd is None:
                reasons.append("decision_date unknown (null) while a date filter is set")
            else:
                if date_to and dd > date_to:
                    reasons.append(f"decided {dd}, after {date_to}")
                if date_from and dd < date_from:
                    reasons.append(f"decided {dd}, before {date_from}")
        if reasons:
            excluded[d["document_id"]] = reasons
        else:
            allowed.add(d["document_id"])
    return allowed, excluded
