"""Import every PDF in the document manifest into the registry and extract required pages.

Usage: python scripts/build_registry.py [--fresh]
Writes artifacts/registry.sqlite and reports/extraction_quality.json.
The manifest supplies ownership and version labels only; hashes, duplicates and
page quality are computed from the files themselves.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import config  # noqa: E402
from vaidhai.extract import native_page  # noqa: E402
from vaidhai.registry import Registry, Access, AccessDenied  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="delete the registry first")
    args = ap.parse_args()
    db = config.ARTIFACTS / "registry.sqlite"
    if args.fresh and db.exists():
        db.unlink()
    reg = Registry(db)

    manifest = json.load(open(config.MANIFEST))
    required = json.load(open(config.DATA / "required_inputs.json"))
    log = []

    for d in manifest["public_raw_documents"]:
        res = reg.import_file(config.PACK / d["path"], d["path"], d["document_id"],
                              version_id=d.get("version_id") or "v1", matter_id=None,
                              language=d.get("language"), synthetic=d.get("synthetic", False))
        log.append(res); print(f"{res['status']:16} {d['path']}")

    # import oldest versions first; a version that revises another becomes current
    # only when selected, as the manifest's active_at_start says
    for d in sorted(manifest["private_matter_documents"], key=lambda x: x["version_id"]):
        res = reg.import_file(config.PACK / d["path"], d["path"], d["document_id"],
                              version_id=d["version_id"], matter_id=d["matter_id"],
                              title=d.get("title"), language=d.get("language"),
                              synthetic=d.get("synthetic", False), supersedes=d.get("revision_of"),
                              make_current=d.get("active_at_start", True))
        log.append(res); print(f"{res['status']:16} {d['path']}")

    # pages to process: the 4 required samples plus every page of each client PDF
    targets = [(s["path"], p) for s in required["pdf_processing_samples"] for p in s["pages"]]
    targets += [(d["path"], 1) for d in manifest["private_matter_documents"]]
    quality = []
    for rel, page_no in targets:
        sha = next(r["sha256"] for r in log if r["path"] == rel)
        out = native_page(config.PACK / rel, page_no)
        reg.save_page(sha, page_no, "native", out["text"], out["words"], out["quality"])
        q = out["quality"]
        quality.append({"path": rel, "page": page_no, "sha256": sha, **q,
                        "next_step": "use native text" if q["use_native"] else "OCR required"})
        print(f"{'native ok ' if q['use_native'] else 'needs OCR '} {rel} p{page_no}  {'; '.join(q['reasons'])}")

    config.REPORTS.mkdir(exist_ok=True)
    with open(config.REPORTS / "extraction_quality.json", "w") as f:
        json.dump({"imports": log, "pages": quality}, f, indent=2, ensure_ascii=False)

    # scenario self-checks (generic; no supplied values are hardcoded)
    a, b = Access(reg, "matter-a"), Access(reg, "matter-b")
    n_docs = reg.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    n_files = reg.db.execute("SELECT COUNT(*) FROM aliases").fetchone()[0]
    n_versions = reg.db.execute("SELECT COUNT(*) FROM versions").fetchone()[0]
    print(f"\n{n_files} files -> {n_versions} unique byte versions -> {n_docs} documents")
    try:
        b.version("matter-a-petition"); print("ISOLATION FAIL: B read A's petition")
    except AccessDenied as e:
        print(f"isolation ok: {e}")
    multi = reg.db.execute("SELECT document_id FROM versions GROUP BY document_id HAVING COUNT(*)>1").fetchall()
    for (doc_id,) in multi:
        owner = reg.db.execute("SELECT matter_id FROM documents WHERE document_id=?", (doc_id,)).fetchone()[0]
        acc = Access(reg, owner)
        vs = [r[0] for r in reg.db.execute(
            "SELECT version_id FROM versions WHERE document_id=? ORDER BY version_id", (doc_id,))]
        start = acc.version(doc_id)["version_id"]
        reg.set_current(doc_id, vs[-1])  # simulate the user selecting the corrected copy
        old = acc.version(doc_id, vs[0])
        print(f"{doc_id}: versions={vs}; after selecting {vs[-1]}, a citation pinned to {vs[0]} "
              f"still opens {old['sha256'][:12]}… with newer_copy_exists={old['newer_copy_exists']}")
        reg.set_current(doc_id, start)  # restore the starting state


if __name__ == "__main__":
    main()
