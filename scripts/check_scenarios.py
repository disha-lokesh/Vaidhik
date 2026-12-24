"""Task 5: run the supplied scenario checks against the real code paths.

  python scripts/check_scenarios.py

Works on a temporary copy of the registry, so your app's data is not changed.
Writes reports/scenario_checks.json.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import claims, config, errors, meetings, payments, rerank  # noqa: E402
from vaidhai.answer import ask_client_files  # noqa: E402
from vaidhai.imports import import_upload  # noqa: E402
from vaidhai.registry import Access, AccessDenied, Registry  # noqa: E402

SECRET = "A-CEDAR-741"
out = []


def check(scenario, what, ok, seen):
    out.append({"scenario": scenario, "check": what, "passed": bool(ok), "seen": str(seen)[:300]})
    print(f"{'PASS' if ok else 'FAIL'}  {scenario:10} {what}: {str(seen)[:140]}")


def main():
    src = config.ARTIFACTS / "registry.sqlite"
    if not src.exists():
        sys.exit("Run scripts/build_registry.py and scripts/run_ocr.py first.")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(src, Path(tmp) / "registry.sqlite")
        reg = Registry(Path(tmp) / "registry.sqlite")
        errors.LOG = Path(tmp) / "diagnostics.jsonl"
        a, b = Access(reg, "matter-a"), Access(reg, "matter-b")
        manifest = json.load(open(config.MANIFEST))
        reply = next(d["document_id"] for d in manifest["private_matter_documents"] if d.get("revision_of"))
        petition = next(d for d in manifest["private_matter_documents"] if "petition" in d["document_id"])
        question = "What amount and payment date do the documents state for INV-2026-017?"

        dup = next(d for d in manifest["public_raw_documents"] if "duplicate" in d["path"])
        r = import_upload(reg, "same file, new name.pdf", (config.PACK / dup["path"]).read_bytes(), None, "hi")
        check("duplicate", "identical bytes under a new name become an alias", r["status"] == "duplicate_alias", r["document_id"])

        reg.set_current(reply, "v1")
        before = payments.extract(a, reply)["date"]
        cite = before.evidence
        reg.set_current(reply, "v2")
        after = payments.extract(a, reply)["date"]
        check("revision", "current date changes with the selected copy", before.value != after.value, f"{before.display} -> {after.display}")
        old = a.version(reply, cite.version_id)
        text = payments.flat(payments.page_text(a, reply, cite.page, cite.version_id)[cite.start:cite.end])
        check("revision", "old citation opens its original text", text == cite.sentence and before.display in text, text)
        check("revision", "old citation says a newer copy exists", old["newer_copy_exists"], old["current_version_id"])
        pet = payments.extract(a, petition["document_id"])["date"]
        check("revision", "petition's date stays missing", pet.missing, pet.display)
        claim = f"The reply says that {payments.extract(a, reply, 'v1')['amount'].display} was paid on {before.display}."
        pair = [claims.check(claim, claims.Cited(payments.extract(a, reply, v)["date"].evidence.sentence, "respondent"))[0]
                for v in ("v1", "v2")]
        check("revision", "same statement, changed evidence", pair == ["supported", "unsupported"], pair)

        ans_a = " ".join(s.text for s in ask_client_files(a, question).sentences)
        ans_b = " ".join(s.text for s in ask_client_files(b, question).sentences)
        only_a = {d["document_id"] for d in a.documents()} - {d["document_id"] for d in b.documents()}
        check("scope-a", "A's answer uses A's files", ans_a and not any(s.document_id not in only_a for s in ask_client_files(a, question).sentences), ans_a)
        unknown = ask_client_files(a, question.replace("2026-017", "2026-999"))
        check("scope-a", "an invoice number in no file gets no answer", not unknown.sentences and "not mentioned" in unknown.note, unknown.note)
        everything_b = ans_b + json.dumps([b.page(d["document_id"], 1)["extractions"] for d in b.documents() if d["matter_id"]], default=str)
        check("scope-b", f"nothing B can open contains {SECRET}", ans_b and SECRET not in everything_b, ans_b)
        try:
            b.page(petition["document_id"], 1); denied = "opened"
        except AccessDenied as e:
            denied = str(e)
        check("scope-b", "B cannot open A's petition", "not available" in denied, denied)
        check("scope-b", "A's meeting is not listed for B", meetings.transcripts_for("matter-a") and not meetings.transcripts_for("matter-b"),
              f"A: {len(meetings.transcripts_for('matter-a'))}, B: {len(meetings.transcripts_for('matter-b'))}")
        r = import_upload(reg, "petition.pdf", (config.PACK / petition["path"]).read_bytes(), "matter-b")
        check("scope-b", "uploading A's bytes to B does not reveal A's copy", r["document_id"].startswith("matter-b"), r["document_id"])

        try:
            import_upload(reg, "broken.pdf", b"%PDF-1.7 this is not a real file", "matter-a"); seen = {}
        except errors.StepError as e:
            seen = e.as_dict()
        check("failure", "unreadable file gives a named, traceable error", seen.get("step") == "open file", seen)
        try:
            rerank.Reranker(Path(tmp) / "no-such-model"); seen = {}
        except errors.StepError as e:
            seen = e.as_dict()
        check("failure", "missing model gives a named, traceable error", seen.get("step") == "load reranker", seen)
        check("failure", "each error is in the diagnostics log", len(errors.recent(9, "matter-a")) == 2, [r["trace_id"] for r in errors.recent(9, "matter-a")])
    config.REPORTS.mkdir(exist_ok=True)
    json.dump(out, open(config.REPORTS / "scenario_checks.json", "w"), indent=2, ensure_ascii=False)
    bad = sum(not r["passed"] for r in out)
    print(f"{len(out) - bad} of {len(out)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
