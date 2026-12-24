"""Task 1 OCR: OCR every registry page the quality gate rejected, then score it.

Usage: python scripts/run_ocr.py   (run scripts/build_registry.py first)
Writes OCR text and word boxes into the registry and reports/ocr_cer.json.
CER is scored only where a checked reference exists (the two synthetic scans).
For pages with corrupted native text, native and OCR text are saved side by side
and compared with the meaning guard.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import config  # noqa: E402
from vaidhai.ocr import ocr_page, OcrUnavailable  # noqa: E402
from vaidhai.registry import Registry  # noqa: E402
from vaidhai.quality import assess  # noqa: E402
from vaidhai.textcheck import cer_report, meaning_guard  # noqa: E402


def main():
    reg = Registry(config.ARTIFACTS / "registry.sqlite")
    refs = {(r["path"], r["page"]): r for r in
            (json.loads(l) for l in open(config.DATA / "references" / "ocr_ground_truth.jsonl"))}
    rows = reg.db.execute("""SELECT p.sha256, p.page_no, p.text, p.quality, d.language, d.document_id
                             FROM pages p JOIN versions v USING (sha256) JOIN documents d USING (document_id)
                             WHERE p.method='native'""").fetchall()
    report = []
    for r in rows:
        q = json.loads(r["quality"])
        if q["use_native"]:
            continue
        rel = reg.path_for(r["sha256"])
        try:
            out = ocr_page(config.PACK / rel, r["page_no"], r["language"] or "en")
        except OcrUnavailable as e:
            print(f"OCR unavailable: {e}"); return 1
        oq = assess(out["text"])
        reg.save_page(r["sha256"], r["page_no"], "ocr", out["text"], out["words"], oq)
        item = {"path": rel, "page": r["page_no"], "language": r["language"],
                "native_quality": q, "ocr_quality": oq, "ocr_lang": out["lang"], "dpi": out["dpi"],
                "ocr_words": len(out["words"]),
                "ocr_mean_word_conf": round(sum(w[5] for w in out["words"]) / max(1, len(out["words"])), 1)}
        ref = refs.get((rel, r["page_no"]))
        if ref:
            item["cer"] = cer_report(out["text"], ref["reference_text"])
            item["meaning_guard_vs_reference"] = meaning_guard(out["text"], ref["reference_text"])
        elif r["text"].strip():
            # no reference: show native and OCR side by side, and diff the meaning tokens
            item["side_by_side_first_lines"] = {
                "native": [l for l in r["text"].splitlines() if l.strip()][:6],
                "ocr": [l for l in out["text"].splitlines() if l.strip()][:6]}
            item["meaning_guard_native_vs_ocr"] = meaning_guard(r["text"], out["text"])
        report.append(item)
        line = f"{rel} p{r['page_no']} [{out['lang']}] words={item['ocr_words']} conf={item['ocr_mean_word_conf']}"
        if "cer" in item:
            g = item["meaning_guard_vs_reference"]
            line += (f"  CER exact={item['cer']['cer_exact_nfc']:.3f} ws-norm={item['cer']['cer_whitespace_normalised']:.3f}"
                     f"  guard={'ok' if g['ok'] else g['issues']}")
        else:
            line += f"  malformed Hindi: native {q['malformed_hindi_rate']:.1%} -> OCR {oq['malformed_hindi_rate']:.1%}"
        print(line)

    config.REPORTS.mkdir(exist_ok=True)
    with open(config.REPORTS / "ocr_cer.json", "w") as f:
        json.dump({"normalisation": {
            "cer_exact_nfc": "Unicode NFC only; Levenshtein distance over code points / reference length",
            "cer_whitespace_normalised": "NFC, every whitespace run replaced by one space, ends stripped"},
            "pages": report}, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
