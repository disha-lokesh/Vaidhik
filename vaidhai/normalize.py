"""Legal token normalisation applied to both passages and queries for sparse search.

"s. 74", "S.74", "Sec. 74", "section 74", "u/s 74" -> "section_74"
"ss. 73 and 74", "Sections 73 and 74"            -> "section_73 section_74"
"Art. 14", "Article 14"                           -> "article_14"
"""
import re

_NUM = r"\d+[A-Za-z]?(?:\(\d+\))?"
_SECTION_HEAD = re.compile(
    r"\b(?:u/s\.?|sections?|secs?\.?|ss\.|s\.)\s*(" + _NUM + r"(?:\s*(?:,|and|&|to|-)\s*" + _NUM + r")*)",
    re.I,
)
_ARTICLE = re.compile(r"\b(?:articles?|arts?\.)\s*(" + _NUM + r")", re.I)
_NUM_IN = re.compile(r"\d+[A-Za-z]?")


def _sections(m):
    nums = _NUM_IN.findall(m.group(1))
    return " " + " ".join(f"section_{n.lower()}" for n in nums) + " "


def normalize_legal(text: str) -> str:
    text = _SECTION_HEAD.sub(_sections, text)
    text = _ARTICLE.sub(lambda m: f" article_{_NUM_IN.match(m.group(1)).group(0).lower()} ", text)
    return text
