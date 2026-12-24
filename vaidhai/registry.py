"""Document registry: content hashes, filename aliases, versions and matter ownership.

- A file is identified by the SHA-256 of its bytes. Importing identical bytes under
  another filename adds an alias; it never creates a second document or version.
- A corrected copy is a new version of the same document_id. Exactly one version
  is current; older versions stay readable so old citations keep opening them.
- matter_id NULL means shared public law; otherwise the document is private to
  that matter. Every read goes through `Access`, which takes the matter.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    matter_id   TEXT,              -- NULL = shared public law
    title       TEXT,
    language    TEXT,
    synthetic   INTEGER
);
CREATE TABLE IF NOT EXISTS versions (
    sha256      TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id),
    version_id  TEXT NOT NULL,
    supersedes  TEXT,              -- version_id this one corrects
    is_current  INTEGER NOT NULL,
    n_pages     INTEGER,
    imported_at TEXT NOT NULL,
    UNIQUE (document_id, version_id)
);
CREATE TABLE IF NOT EXISTS aliases (
    path        TEXT PRIMARY KEY,  -- relative path as uploaded
    sha256      TEXT NOT NULL REFERENCES versions(sha256)
);
CREATE TABLE IF NOT EXISTS pages (
    sha256      TEXT NOT NULL REFERENCES versions(sha256),
    page_no     INTEGER NOT NULL,  -- physical viewer page, from 1
    method      TEXT NOT NULL,     -- native | ocr
    text        TEXT NOT NULL,
    words_json  TEXT,              -- [[x0,y0,x1,y1,word], ...] for source highlighting
    quality     TEXT,              -- JSON from quality.assess
    PRIMARY KEY (sha256, page_no, method)
);
"""


class AccessDenied(Exception):
    """Raised when a matter asks for another matter's private document."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Registry:
    def __init__(self, db_path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path)
        self._local = threading.local()
        self.db.executescript(SCHEMA)

    @property
    def db(self) -> sqlite3.Connection:
        """One connection per thread. SQLite connections must not cross threads, and
        Streamlit runs each rerun on a different thread while cached objects persist."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, timeout=10)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    # ---------- import ----------
    def import_file(self, path, rel_path: str, document_id: str, version_id: str = "v1",
                    matter_id: str | None = None, title: str | None = None,
                    language: str | None = None, synthetic: bool = False,
                    supersedes: str | None = None, make_current: bool = True) -> dict:
        """Import one file. Returns what happened: new_version, duplicate_alias or already_known."""
        digest = sha256_file(path)
        cur = self.db.cursor()
        owner = cur.execute("SELECT d.matter_id FROM versions v JOIN documents d USING (document_id) "
                            "WHERE v.sha256=?", (digest,)).fetchone()
        if owner and owner["matter_id"] not in (None, matter_id):
            # another client already holds these bytes: keep a separate copy and say nothing about theirs
            digest = f"{digest}:{matter_id or 'public'}"
        known = cur.execute("SELECT * FROM versions WHERE sha256=?", (digest,)).fetchone()
        if known:
            had = cur.execute("SELECT 1 FROM aliases WHERE path=?", (rel_path,)).fetchone()
            cur.execute("INSERT OR IGNORE INTO aliases VALUES (?,?)", (rel_path, digest))
            self.db.commit()
            return {"status": "already_known" if had else "duplicate_alias",
                    "sha256": digest, "document_id": known["document_id"],
                    "version_id": known["version_id"], "path": rel_path}

        doc = cur.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
        if doc is None:
            cur.execute("INSERT INTO documents VALUES (?,?,?,?,?)",
                        (document_id, matter_id, title, language, int(synthetic)))
        elif doc["matter_id"] != matter_id:
            raise AccessDenied(f"{document_id} belongs to {doc['matter_id']!r}, not {matter_id!r}")

        import pymupdf
        with pymupdf.open(path) as pdf:
            n_pages = len(pdf)
        if make_current:
            cur.execute("UPDATE versions SET is_current=0 WHERE document_id=?", (document_id,))
        cur.execute("INSERT INTO versions VALUES (?,?,?,?,?,?,?)",
                    (digest, document_id, version_id, supersedes, int(make_current), n_pages,
                     datetime.now(timezone.utc).isoformat(timespec="seconds")))
        cur.execute("INSERT OR IGNORE INTO aliases VALUES (?,?)", (rel_path, digest))
        self.db.commit()
        return {"status": "new_version", "sha256": digest, "document_id": document_id,
                "version_id": version_id, "path": rel_path, "pages": n_pages}

    def set_current(self, document_id: str, version_id: str):
        cur = self.db.cursor()
        row = cur.execute("SELECT 1 FROM versions WHERE document_id=? AND version_id=?",
                          (document_id, version_id)).fetchone()
        if not row:
            raise KeyError(f"{document_id} has no version {version_id}")
        cur.execute("UPDATE versions SET is_current=(version_id=?) WHERE document_id=?",
                    (version_id, document_id))
        self.db.commit()

    def save_page(self, sha256: str, page_no: int, method: str, text: str,
                  words=None, quality: dict | None = None):
        self.db.execute("INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?)",
                        (sha256, page_no, method, text,
                         json.dumps(words) if words is not None else None,
                         json.dumps(quality, ensure_ascii=False) if quality else None))
        self.db.commit()

    def file_for(self, sha256: str) -> Path:
        """The stored original for these bytes: a supplied file, or an uploaded copy."""
        from . import config
        for row in self.db.execute("SELECT path FROM aliases WHERE sha256=? ORDER BY path", (sha256,)):
            if (config.PACK / row["path"]).exists() and not row["path"].startswith("uploads/"):
                return config.PACK / row["path"]
        return config.ARTIFACTS / "uploads" / f"{sha256.replace(':', '_')}.pdf"

    def path_for(self, sha256: str) -> str:
        return self.db.execute("SELECT path FROM aliases WHERE sha256=? ORDER BY path LIMIT 1",
                               (sha256,)).fetchone()["path"]


class Access:
    """The only way the app reads documents. Bound to one matter (or None for public only)."""

    def __init__(self, registry: Registry, matter_id: str | None):
        self.r, self.matter_id = registry, matter_id

    def _check(self, document_id: str):
        row = self.r.db.execute("SELECT matter_id FROM documents WHERE document_id=?",
                                (document_id,)).fetchone()
        if row is None:
            raise KeyError(document_id)
        if row["matter_id"] is not None and row["matter_id"] != self.matter_id:
            # say only that access was refused; never echo the other matter's content
            raise AccessDenied(f"document {document_id!r} is not available in this matter")

    def documents(self):
        return [dict(r) for r in self.r.db.execute(
            "SELECT * FROM documents WHERE matter_id IS NULL OR matter_id=? ORDER BY document_id",
            (self.matter_id,))]

    def version(self, document_id: str, version_id: str | None = None) -> dict:
        """The pinned version if given, else the current one, plus whether a newer copy exists."""
        self._check(document_id)
        q = "SELECT * FROM versions WHERE document_id=? AND " + (
            "version_id=?" if version_id else "is_current=1")
        args = (document_id, version_id) if version_id else (document_id,)
        row = self.r.db.execute(q, args).fetchone()
        if row is None:
            raise KeyError(f"{document_id} {version_id or 'current'}")
        v = dict(row)
        current = self.r.db.execute("SELECT version_id FROM versions WHERE document_id=? AND is_current=1",
                                    (document_id,)).fetchone()
        v["newer_copy_exists"] = bool(current and current["version_id"] != v["version_id"])
        v["current_version_id"] = current["version_id"] if current else None
        v["aliases"] = [r["path"] for r in self.r.db.execute(
            "SELECT path FROM aliases WHERE sha256=? ORDER BY path", (v["sha256"],))]
        return v

    def page(self, document_id: str, page_no: int, version_id: str | None = None,
             method: str | None = None) -> dict:
        v = self.version(document_id, version_id)
        rows = [dict(r) for r in self.r.db.execute(
            "SELECT * FROM pages WHERE sha256=? AND page_no=?", (v["sha256"], page_no))]
        if method:
            rows = [r for r in rows if r["method"] == method]
        for r in rows:
            r["quality"] = json.loads(r["quality"]) if r["quality"] else None
        return {"version": v, "extractions": rows}
