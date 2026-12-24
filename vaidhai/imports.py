"""Import an uploaded PDF: hash it, recognise duplicates, read it, OCR pages that need it."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from . import config
from .errors import StepError
from .registry import Registry

MAX_PAGES = 20  # pages read at upload; the rest stay available as the original file


def import_upload(reg: Registry, name: str, data: bytes, matter_id: str | None, language: str = "en",
                  corrects: str | None = None) -> dict:
    """Returns the registry's result plus how each page was read. `corrects` is the document_id
    this file is a corrected copy of; the old version stays available and stays current until
    the user chooses the new one."""
    import pymupdf
    from .extract import native_page
    from .ocr import ocr_page
    from .quality import assess
    name = Path(name).name
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.pdf"
        path.write_bytes(data)
        try:
            with pymupdf.open(path) as pdf:
                pages = len(pdf)
                if not pages or not pdf.is_pdf or pdf.needs_pass:
                    raise ValueError("no pages, not a PDF, or password protected")
        except Exception as e:
            raise StepError("open file", f"{name} could not be opened as a PDF. Nothing was imported. Check the file "
                            "and upload it again.", f"{type(e).__name__}: {e}; {len(data)} bytes", matter_id)
        if corrects:
            n = reg.db.execute("SELECT COUNT(*) FROM versions WHERE document_id=?", (corrects,)).fetchone()[0]
            cur = reg.db.execute("SELECT version_id FROM versions WHERE document_id=? AND is_current=1",
                                 (corrects,)).fetchone()
            doc_id, version, supersedes = corrects, f"v{n + 1}", cur["version_id"]
        else:
            stem = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-") or "document"
            doc_id, version, supersedes, k = f"{matter_id or 'public'}-{stem}", "v1", None, 2
            base = doc_id
            while reg.db.execute("SELECT 1 FROM documents WHERE document_id=?", (doc_id,)).fetchone():
                doc_id, k = f"{base}-{k}", k + 1
        res = reg.import_file(path, f"uploads/{matter_id or 'public'}/{name}", doc_id, version, matter_id,
                              title=name, language=language, supersedes=supersedes, make_current=not corrects)
        if res["status"] != "new_version":
            return {**res, "pages_read": []}
        kept = reg.file_for(res["sha256"])
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(data)
        read = []
        for p in range(1, min(pages, MAX_PAGES) + 1):
            nat = native_page(path, p)
            reg.save_page(res["sha256"], p, "native", nat["text"], nat["words"], nat["quality"])
            how = "native text"
            if not nat["quality"]["use_native"]:
                try:
                    o = ocr_page(path, p, language)
                    reg.save_page(res["sha256"], p, "ocr", o["text"], o["words"], assess(o["text"]))
                    how = "OCR"
                except Exception as e:
                    err = StepError("OCR", f"Page {p} of {name} needs OCR, which did not run. The original is saved, "
                                    "but this page has no text.", f"{type(e).__name__}: {e}", matter_id)
                    how = f"no text ({err.message} Reference {err.trace_id}.)"
            read.append({"page": p, "how": how})
        return {**res, "pages_read": read, "pages_skipped": max(0, pages - MAX_PAGES)}
