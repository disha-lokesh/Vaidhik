"""Failures the user can understand, with a diagnostic record of the step that failed."""
from __future__ import annotations

import json
import traceback
import uuid
from datetime import datetime, timezone

from . import config

LOG = config.ARTIFACTS / "diagnostics.jsonl"


class StepError(Exception):
    """A named step failed. `message` is for the user; `detail` goes to the log."""

    def __init__(self, step: str, message: str, detail: str = "", matter_id: str | None = None):
        super().__init__(message)
        self.step, self.message, self.detail = step, message, detail
        self.trace_id = uuid.uuid4().hex[:8]
        config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "trace_id": self.trace_id, "step": step, "matter_id": matter_id,
                "message": message, "detail": detail,
                "traceback": traceback.format_exc(limit=3) if detail else ""}, ensure_ascii=False) + "\n")

    def as_dict(self) -> dict:
        return {"ok": False, "step": self.step, "message": self.message, "trace_id": self.trace_id}


def recent(n: int = 10, matter_id: str | None = None) -> list[dict]:
    """Latest records for this client folder (records without a client are visible to all).
    The page reruns on every click, so an error that repeats is listed once, at its latest time."""
    if not LOG.exists():
        return []
    latest = {}
    for l in open(LOG, encoding="utf-8"):
        r = json.loads(l) if l.strip() else None
        if r and r["matter_id"] in (None, matter_id):
            key = (r["step"], r["message"], r["detail"])
            latest.pop(key, None)
            latest[key] = r
    return list(latest.values())[-n:][::-1]
