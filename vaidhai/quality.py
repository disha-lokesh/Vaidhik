"""Page text quality gate: decide whether native PDF text can be trusted or OCR is needed.

Checks are generic (no per-file rules):
- empty: almost no selectable text, so the page is an image and needs OCR.
- Devanagari well-formedness: legacy-font PDFs often extract Hindi with vowel
  signs detached from their consonants ("िह" for "वह") or a virama followed by a
  space ("िून् य"). Valid Unicode Hindi words never start with a dependent vowel
  sign, virama or nukta, and a virama is not followed by a space inside a word.
- replacement characters and private-use code points (unmapped font glyphs).
"""
from __future__ import annotations

import re
import unicodedata

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
DEV_WORD = re.compile(r"[\u0900-\u097F]+")
# dependent vowel signs, virama, nukta, anusvara/visarga/chandrabindu
_COMBINING_START = re.compile(r"^[\u093A-\u094F\u0901-\u0903\u0951-\u0957\u0962\u0963]")
_BROKEN_VIRAMA = re.compile(r"\u094D[ \u00A0]")
_BAD_GLYPH = re.compile(r"[\uFFFD\uE000-\uF8FF]")

MIN_CHARS = 40               # fewer visible characters than this: treat as image-only
MAX_BAD_WORD_RATE = 0.02     # more than 2% malformed Hindi words: treat as corrupted
MAX_BAD_GLYPH_RATE = 0.005


def assess(text: str) -> dict:
    text = unicodedata.normalize("NFC", text)
    visible = sum(1 for ch in text if not ch.isspace())
    words = DEV_WORD.findall(text)
    bad_start = sum(1 for w in words if _COMBINING_START.match(w))
    broken_virama = len(_BROKEN_VIRAMA.findall(text))
    bad_glyphs = len(_BAD_GLYPH.findall(text))

    reasons = []
    if visible < MIN_CHARS:
        reasons.append(f"only {visible} visible characters: page is an image")
    if words:
        rate = (bad_start + broken_virama) / len(words)
        if rate > MAX_BAD_WORD_RATE:
            reasons.append(f"{bad_start} Hindi words start with a vowel sign and {broken_virama} "
                           f"viramas are split by a space ({rate:.1%} of {len(words)} words): "
                           f"legacy font mapping")
    else:
        rate = 0.0
    if visible and bad_glyphs / visible > MAX_BAD_GLYPH_RATE:
        reasons.append(f"{bad_glyphs} unmapped glyphs")
    return {
        "visible_chars": visible,
        "devanagari_words": len(words),
        "malformed_hindi_rate": round(rate, 4),
        "bad_glyphs": bad_glyphs,
        "use_native": not reasons,
        "reasons": reasons,
    }
