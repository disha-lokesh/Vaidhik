"""Task 4 meeting model: one of 12 roles for each supplied span, using the turns around it.

Input for a span: "speaker: span text" as the first segment, and the two spans before and
after it (with their speakers) as the second, where [SPAN] marks the position of the span
itself. Only the context is ever cut. Labels, IDs and annotation origin are never inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

from . import config
from .errors import StepError

MEETINGS = config.DATA / "meetings"
BASE_MODEL = os.environ.get("VAIDHAI_MEETING_BASE", "distilroberta-base")
MODEL_DIR = config.ROOT / "models" / "meeting_role"
MARK = "[SPAN]"
MAX_LENGTH = 192
BEFORE, AFTER = 2, 2


def label_names() -> list[str]:
    labels = json.load(open(MEETINGS / "label_schema.json"))["labels"]
    return [l["name"] for l in sorted(labels, key=lambda l: l["id"])]


def load_split(name: str) -> list[dict]:
    """Meetings of one split, with every span checked against its transcript."""
    out = []
    for line in open(MEETINGS / f"{name}.jsonl", encoding="utf-8"):
        m = json.loads(line)
        text = (config.PACK / m["source_file"]).read_text(encoding="utf-8")
        for s in m["spans"]:
            assert text[s["offset_start"]:s["offset_end"]] == s["text"], (m["meeting_id"], s["span_id"])
        out.append(m)
    return out


def segments(spans: list[dict], i: int) -> tuple[str, str]:
    """(target, context) for span i of one meeting."""
    def say(s):
        return f"{s['speaker']}: {s['text']}"
    before = " ".join(say(s) for s in spans[max(0, i - BEFORE):i])
    after = " ".join(say(s) for s in spans[i + 1:i + 1 + AFTER])
    return say(spans[i]), f"{before} {MARK} {after}".strip()


def encode(tok, pairs: list[tuple[str, str]]):
    return tok([a for a, _ in pairs], [b for _, b in pairs], truncation="only_second",
               max_length=MAX_LENGTH, padding=True, return_tensors="pt")


def new_model(seed: int):
    """The pretrained encoder with a freshly initialised 12-label head (the "initial" model)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    names = label_names()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.add_special_tokens({"additional_special_tokens": [MARK]})
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(names), id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)}, dtype=torch.float32)
    model.resize_token_embeddings(len(tok))
    return tok, model


def predict(tok, model, spans: list[dict], batch_size: int = 32) -> list[tuple[str, float]]:
    """(role, probability) for every span of one meeting."""
    import torch
    names = label_names()
    device = next(model.parameters()).device
    pairs, out = [segments(spans, i) for i in range(len(spans))], []
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(pairs), batch_size):
            enc = encode(tok, pairs[s:s + batch_size]).to(device)
            probs = model(**enc).logits.softmax(-1)
            top = probs.max(-1)
            out += [(names[i], round(p, 4)) for i, p in zip(top.indices.tolist(), top.values.tolist())]
    return out


class RoleModel:
    def __init__(self, folder=MODEL_DIR):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            if not (folder / "config.json").exists():
                raise FileNotFoundError(folder)
            self.tok = AutoTokenizer.from_pretrained(folder)
            self.model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32)
        except Exception as e:
            raise StepError("load meeting model", "The trained meeting model is not available, so roles and minutes "
                            "cannot be shown. Run scripts/train_meeting.py to create it.", f"{type(e).__name__}: {e}")
        self.version = json.load(open(folder / "training.json"))["weights_sha256"][:12]

    def predict(self, spans):
        return predict(self.tok, self.model, spans)


# ------------------------------------------------------------------ transcripts as private evidence

def transcripts_for(matter_id: str | None) -> list[dict]:
    """Transcripts owned by this client folder. Other clients' and unassigned meetings are not listed."""
    if matter_id is None:
        return []
    rows = [json.loads(l) for l in open(MEETINGS / "meeting_manifest.jsonl", encoding="utf-8")]
    return [r for r in rows if r.get("matter_id") == matter_id]


_TURN = re.compile(r"^\[(M\d+)\]\s*([^:\n]+):\s*(.+?)(?=\n\s*\n|\Z)", re.M | re.S)
_DUE = re.compile(r"\b(?:by|before|no later than|on or before)\s+(?:the\s+)?(?:\d{1,2}\s+[A-Z][a-z]+(?:\s+\d{4})?|"
                  r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day|tomorrow|end of [a-z ]+)[^.;]*[.;]?$")


def spans_of(transcript: str, source_file: str | None = None) -> tuple[list[dict], str]:
    """Supplied boundaries when the pack has them (labels removed), else simple sentence boundaries."""
    sha = hashlib.sha256(transcript.encode("utf-8")).hexdigest()
    for split in ("public_eval", "dev", "train"):
        for line in open(MEETINGS / f"{split}.jsonl", encoding="utf-8"):
            if sha in line:
                m = json.loads(line)
                keep = ("span_id", "turn_id", "speaker", "text", "offset_start", "offset_end")
                return [{k: s[k] for k in keep} for s in m["spans"]], "supplied"
    from .textutil import sentences
    out = []
    for m in _TURN.finditer(transcript):
        for s, e in sentences(m.group(3)):
            s, e = s + m.start(3), e + m.start(3)
            due = _DUE.search(transcript[s:e])
            cuts = [(s, e)] if not due or due.start() < 10 else [(s, s + due.start()), (s + due.start(), e)]
            for a, b in cuts:
                while b > a and transcript[b - 1].isspace():
                    b -= 1
                out.append({"span_id": f"S{len(out) + 1:03d}", "turn_id": m.group(1), "speaker": m.group(2).strip(),
                            "text": transcript[a:b], "offset_start": a, "offset_end": b})
    return out, "sentence rules"
