"""Sentence splitting with exact offsets, and the word tokens used to compare sentences."""
from __future__ import annotations

import re

import Stemmer

from .normalize import normalize_legal

# a full stop after one of these does not end a sentence
_ABBREV = re.compile(
    r"(?:\b(?:v|vs|no|nos|rs|s|ss|sec|art|arts|cl|para|paras|dr|mr|mrs|ms|shri|smt|ltd|co|corp|anr|ors|"
    r"hon|j|jj|cj|cf|viz|ie|eg|i\.e|e\.g|etc|ex|p|pp|vol|ed|edn|ref|supp|reg|govt|pvt|st|a\.i\.r|s\.c)"
    r"|\b[A-Z]|\(\d+|^\s*\(?[0-9ivxP]{1,4}\)?)\.$", re.I)
_BOUNDARY = re.compile(r"[.?!][\"'”’)\]]*(?=\s+[\"'“‘(\[]*[A-Z0-9(\[])|\n\s*\n")

_STOP = set("""a an the of to in on at by for from with and or but if then than that this these those is are was were be
been being it its as into about over under between which who whom whose what when where why how can could may might
must shall should will would do does did done has have had having not no nor so such any all some there their they
them he she his her him we our us you your i me my also only same other more most very upon per""".split())
_WORD = re.compile(r"[a-z0-9_]+")
_stem = Stemmer.Stemmer("english")


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence; text[start:end] is the exact source text."""
    out, start = [], 0
    for m in _BOUNDARY.finditer(text):
        piece = text[start:m.end()]
        if not m.group(0).isspace() and _ABBREV.search(piece.rstrip("\"'”’)]")):
            continue
        out.append((start, m.end()))
        start = m.end()
    out.append((start, len(text)))
    clean = []
    for s, e in out:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            clean.append((s, e))
    return clean


def flat(text: str) -> str:
    """One-line display form: ligatures expanded, whitespace collapsed."""
    for a, b in (("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"), ("ﬃ", "ffi"), ("ﬄ", "ffl")):
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip()


def terms(text: str) -> list[str]:
    """Stemmed content words, with legal references joined ("s. 74" becomes section_74)."""
    words = [w for w in _WORD.findall(normalize_legal(flat(text)).lower()) if w not in _STOP and len(w) > 1]
    return _stem.stemWords(words)
