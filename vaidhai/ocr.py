"""OCR with the Tesseract command-line tool (no extra Python packages).

Pages are rendered at 300 dpi before OCR; the supplied scans are 180 ppi images,
which is below Tesseract's comfortable range. Word boxes come from TSV output and
are converted back to PDF points so they line up with native word boxes.
"""
from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import tempfile

import pymupdf

OCR_DPI = 300

LANGS = {"en": "eng", "hi": "hin"}


class OcrUnavailable(RuntimeError):
    pass


def tesseract_path() -> str:
    exe = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if not exe:
        raise OcrUnavailable("Tesseract is not installed (macOS: brew install tesseract tesseract-lang)")
    return exe


def ocr_page(pdf_path, page_no: int, language: str, dpi: int = OCR_DPI) -> dict:
    exe = tesseract_path()
    lang = LANGS.get(language, language)
    with pymupdf.open(pdf_path) as pdf:
        page = pdf[page_no - 1]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    scale = 72.0 / dpi  # image pixels -> PDF points
    with tempfile.TemporaryDirectory() as tmp:
        img = os.path.join(tmp, "page.png")
        pix.save(img)
        base = [exe, img, "stdout", "-l", lang, "--psm", "3", "-c", "preserve_interword_spaces=1"]
        text = subprocess.run(base, capture_output=True, text=True, check=True).stdout
        tsv = subprocess.run(base + ["tsv"], capture_output=True, text=True, check=True).stdout
    words = []
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        w = (row.get("text") or "").strip()
        if w and row.get("conf") not in (None, "-1"):
            x, y, wd, ht = (float(row[k]) for k in ("left", "top", "width", "height"))
            words.append([round(x * scale, 1), round(y * scale, 1), round((x + wd) * scale, 1),
                          round((y + ht) * scale, 1), w, float(row["conf"])])
    return {"text": text, "words": words, "dpi": dpi, "lang": lang}
