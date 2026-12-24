"""Task 1 entities: tag the 9 required pages, draft a label sheet, and score it.

  python scripts/ner_eval.py tag                 # tag pages, write predictions, create the label sheet
  python scripts/ner_eval.py find KEY "phrase"   # print offsets of a phrase, to add a missed entity
  python scripts/ner_eval.py score               # exact span + label precision/recall/F1

Run scripts/build_registry.py and scripts/run_ocr.py first. For each page the text
used is the OCR text when the quality gate rejected the native text, else native.

The label sheet data_work/ner_gold.csv starts as the tagger's predictions, every
row marked CHECK. A person must read each page (data_work/ner_pages/KEY.txt) and set
each row's status to ok (correct), fix (corrected span or label, edit the row) or
wrong (not an entity), and add rows with status added for entities the tagger missed.
Scoring refuses to run while any row is still CHECK, because an unchecked sheet
would only score the tagger against itself.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import config  # noqa: E402
from vaidhai.entities import tag, LABELS  # noqa: E402
from vaidhai.nerscore import score  # noqa: E402
from vaidhai.registry import Registry  # noqa: E402

WORK = config.ROOT / "data_work"
SHEET = WORK / "ner_gold.csv"
FIELDS = ["page_key", "start", "end", "text", "label", "status", "note"]


def pages(reg: Registry):
    """(page_key, text, language, method) for every extracted page, best method first."""
    rows = reg.db.execute("""SELECT v.document_id, v.version_id, p.page_no, p.method, p.text, p.quality, d.language
                             FROM pages p JOIN versions v USING (sha256) JOIN documents d USING (document_id)
                             ORDER BY d.matter_id IS NOT NULL, v.document_id, v.version_id, p.page_no""").fetchall()
    by_key = {}
    for r in rows:
        key = f"{r['document_id']}@{r['version_id']}#p{r['page_no']}"
        by_key.setdefault(key, {})[r["method"]] = r
    for key, m in by_key.items():
        native = m.get("native")
        use_native = native is not None and json.loads(native["quality"])["use_native"]
        chosen = native if use_native else m.get("ocr")
        if chosen is None:
            print(f"skip {key}: native text rejected and no OCR yet (run scripts/run_ocr.py)")
            continue
        yield key, chosen["text"], chosen["language"] or "en", chosen["method"]


def cmd_tag(reg):
    WORK.mkdir(exist_ok=True); (WORK / "ner_pages").mkdir(exist_ok=True)
    config.REPORTS.mkdir(exist_ok=True)
    preds = []
    for key, text, lang, method in pages(reg):
        (WORK / "ner_pages" / f"{key.replace('#', '_')}.txt").write_text(text, encoding="utf-8")
        ents = tag(text, lang)
        for e in ents:
            preds.append({"page_key": key, "method": method, **e})
        print(f"{key:45} {method:6} {len(ents):3} entities")
    with open(config.REPORTS / "ner_predictions.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    if SHEET.exists():
        print(f"\n{SHEET} already exists; left unchanged so your checks are kept.")
    else:
        with open(SHEET, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
            for p in preds:
                w.writerow({"page_key": p["page_key"], "start": p["start"], "end": p["end"],
                            "text": p["text"], "label": p["label"], "status": "CHECK", "note": ""})
        print(f"\nDraft label sheet written to {SHEET} ({len(preds)} rows, all CHECK).")
    print(f"{len(preds)} predictions -> reports/ner_predictions.jsonl")


def page_texts(reg):
    return {k: t for k, t, _, _ in pages(reg)}


def cmd_find(reg, key, phrase):
    text = page_texts(reg).get(key)
    if text is None:
        sys.exit(f"unknown page key {key!r}")
    i = text.find(phrase)
    if i < 0:
        print("not found (check line breaks and spacing in the page text)")
    while i >= 0:
        print(f"{key},{i},{i + len(phrase)},{phrase}")
        i = text.find(phrase, i + 1)


def cmd_score(reg, allow_unchecked=False):
    texts = page_texts(reg)
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8")))
    unchecked = [r for r in rows if r["status"].strip().upper() == "CHECK"]
    if unchecked and not allow_unchecked:
        sys.exit(f"{len(unchecked)} of {len(rows)} rows are still CHECK. Check them first.")
    gold, problems = [], []
    for r in rows:
        st = r["status"].strip().lower()
        if st not in {"ok", "fix", "added"}:
            continue
        s, e = int(r["start"]), int(r["end"])
        if texts[r["page_key"]][s:e] != r["text"].replace("\\n", "\n"):
            problems.append(r)
        if r["label"] not in LABELS:
            problems.append(r)
        gold.append((r["page_key"], s, e, r["label"]))
    if problems:
        for p in problems:
            print("bad row (offsets do not match text, or unknown label):", p)
        sys.exit(1)
    preds = [json.loads(l) for l in open(config.REPORTS / "ner_predictions.jsonl", encoding="utf-8")]
    pred = [(p["page_key"], p["start"], p["end"], p["label"]) for p in preds]
    res = score(pred, gold, LABELS)
    res["sample"] = {"pages": len({g[0] for g in gold}), "gold_entities": len(gold),
                     "rows_marked_wrong": sum(r["status"].strip().lower() == "wrong" for r in rows),
                     "rows_added": sum(r["status"].strip().lower() == "added" for r in rows),
                     "unchecked_rows_ignored": len(unchecked)}
    res["matching_rule"] = "exact start, end and label on the page text used (OCR where native was rejected)"
    with open(config.REPORTS / "ner_eval.json", "w") as f:
        json.dump(res, f, indent=2)
    o = res["overall"]
    print(f"gold={o['gold']} predicted={o['predicted']} tp={o['tp']}  "
          f"P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f}  boundary errors={res['boundary_errors']}")
    for lab, m in res["per_label"].items():
        print(f"  {lab:13} P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f}  (gold {m['gold']}, pred {m['predicted']})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tag")
    f = sub.add_parser("find"); f.add_argument("key"); f.add_argument("phrase")
    s = sub.add_parser("score"); s.add_argument("--allow-unchecked", action="store_true")
    a = ap.parse_args()
    reg = Registry(config.ARTIFACTS / "registry.sqlite")
    if a.cmd == "tag":
        cmd_tag(reg)
    elif a.cmd == "find":
        cmd_find(reg, a.key, a.phrase)
    else:
        cmd_score(reg, a.allow_unchecked)


if __name__ == "__main__":
    main()
