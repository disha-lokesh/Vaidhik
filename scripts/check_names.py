"""Task 1 entities: check the names and dates sheet page by page, then score it.

  python scripts/check_names.py           # check the pages that are not checked yet, then score
  python scripts/check_names.py --again   # go through every page again, to change an answer

Each page is shown with what the tagger found and the change an AI assistant (Claude)
suggests. Nothing is saved for a page until you answer y. You can quit with q and carry on later.
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ner_eval as ne  # noqa: E402

LAW = "statute-contract-extract-source@download-snapshot#p31"
PET, RV1, RV2 = "matter-a-petition@v1#p1", "matter-a-response@v1#p1", "matter-a-response@v2#p1"
NOTE, REPLY = "matter-b-note@v1#p1", "matter-b-response@v1#p1"
HINDI = "controlled-ocr-hi@v1#p1"

# (page, text found, label found) -> (status, corrected text, corrected label, reason)
CHANGES = {
    (LAW, "Calcutta", "ORG"): ("wrong", None, None, "a city, not an organisation"),
    (LAW, "Court", "ORG"): ("wrong", None, None, "any court, not a specific name"),
    (LAW, "Government", "ORG"): ("wrong", None, None, "any government, not a specific name"),
    (LAW, "the 2[Central Government", "ORG"): ("fix", "Central Government", "ORG", "footnote mark taken in"),
    (NOTE, "Malabar Trading", "PERSON"): ("fix", "Malabar Trading", "ORG", "a company, not a person"),
    (REPLY, "Malabar Trading", "PERSON"): ("fix", "Malabar Trading", "ORG", "a company, not a person"),
    (REPLY, "COASTAL", "ORG"): ("fix", "COASTAL DEVICES", "ORG", "only half of the name"),
}
MISSED = [
    (HINDI, "000२-2026-004", "REFERENCE_ID", "invoice number, as OCR read it"),
    (LAW, "State Government", "ORG", ""),
    (LAW, "Act 6 of 1899", "LAW_REF", ""),
    (LAW, "A.O. 1937", "LAW_REF", "Adaptation Order"),
    (LAW, "Government of India", "ORG", ""),
    (LAW, "A.O. 1950", "LAW_REF", "Adaptation Order"),
    (LAW, "Provincial Government", "ORG", ""),
    (PET, "ASTER COMPONENTS", "ORG", "company name in the title"),
    (RV1, "HORIZON ASSEMBLIES", "ORG", "company name in the title"),
    (RV2, "HORIZON ASSEMBLIES", "ORG", "company name in the title"),
    (NOTE, "MALABAR TRADING", "ORG", "company name in the title"),
]
HELP = """  y            save this page as shown
  5            change item 5
  a            add a name or date the list misses
  s            skip this page for now
  q            quit (pages already saved stay saved)"""


def ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nStopped. Pages you saved are kept; this page was not saved.")
        sys.exit(0)


def flat(s):
    return " ".join(s.split())


def places(text, phrase):
    """Every (start, end) of phrase in the page; a line break counts as a space."""
    words = [re.escape(w) for w in phrase.split()]
    return [m.span() for m in re.finditer(r"\s+".join(words), text)] if words else []


def set_span(row, text, span):
    row.update(start=str(span[0]), end=str(span[1]), text=text[span[0]:span[1]])


def suggest(rows, key, text):
    """Fill in the suggested answer for unchecked rows and add the missed ones."""
    fresh = [r for r in rows if r["status"].strip().upper() == "CHECK"]
    for r in fresh:
        old = f"{flat(r['text'])} = {r['label']}"
        status, new, label, why = CHANGES.get((key, flat(r["text"]), r["label"]), ("ok", None, None, ""))
        r["status"] = status
        if status == "fix":
            span = min(places(text, new), key=lambda p: abs(p[0] - int(r["start"])))
            if new != flat(r["text"]):
                inside = [p for p in places(text, new) if p[0] < int(r["end"]) and int(r["start"]) < p[1]]
                span = inside[0]
            set_span(r, text, span)
            r["label"] = label
            r["note"] = f"tagger said: {old}; {why}"
        elif status == "wrong":
            r["note"] = why
    for k, phrase, label, why in MISSED:
        if k == key and fresh:
            add(rows, key, text, places(text, phrase)[0], label, why)


def add(rows, key, text, span, label, note=""):
    for r in rows:
        if (int(r["start"]), int(r["end"])) == span and r["status"] != "wrong":
            return False
    row = {"page_key": key, "label": label, "status": "added", "note": note}
    set_span(row, text, span)
    rows.append(row)
    rows.sort(key=lambda r: (int(r["start"]), int(r["end"])))
    return True


def show(key, rows, text, n, total):
    print("\n" + "=" * 78 + f"\nPAGE {n} of {total}: {key}\n" + "=" * 78)
    out, at = [], 0
    for r in rows:
        s, e = int(r["start"]), int(r["end"])
        if r["status"] != "wrong" and s >= at:
            out += [text[at:s], "\033[1;7m", text[s:e], "\033[0m"]
            at = e
    print("".join(out + [text[at:]]).strip())
    show_list(rows)


def show_list(rows):
    print("\nMarked on the page (compare it with the PDF in the Documents tab):")
    if not rows:
        print("  nothing: the tagger found no names, dates, amounts or law references here")
    word = {"ok": "ok   ", "wrong": "WRONG", "fix": "FIXED", "added": "ADDED"}
    for i, r in enumerate(rows, 1):
        note = f"   ({r['note']})" if r["note"] else ""
        print(f"  {i:2}  {word[r['status']]}  {flat(r['text'])} = {r['label']}{note}")


def ask_label(default):
    while True:
        a = ask(f"  Label {', '.join(ne.LABELS)} [{default}]: ").upper() or default
        if a in ne.LABELS:
            return a
        print("  Please type one of those labels.")


def ask_span(text, prompt, near=None, default=None):
    """The place on the page of what the person types, or None."""
    phrase = ask(prompt) or default or ""
    found = places(text, phrase)
    if not found:
        print("  That text is not on the page. Copy it exactly, with the same capitals.")
        return None
    if near is not None:
        return min(found, key=lambda p: abs(p[0] - near))
    if len(found) == 1:
        return found[0]
    for i, (s, e) in enumerate(found, 1):
        print(f"    {i}  ...{flat(text[max(0, s - 35):e + 35])}...")
    a = ask("  It is there more than once. Which one? ")
    return found[int(a) - 1] if a.isdecimal() and 1 <= int(a) <= len(found) else None


def change(rows, row, text):
    a = ask(f"  {flat(row['text'])} = {row['label']}: c = correct as shown, w = wrong, f = fix text or label: ").lower()
    if a == "w" and row["status"] == "added":
        rows.remove(row)
    elif a == "w":
        row.update(status="wrong", note="marked wrong in the hand check")
    elif a == "c":
        if row["status"] == "wrong":
            row.update(status="ok", note="")
    elif a == "f":
        old = f"{flat(row['text'])} = {row['label']}"
        span = ask_span(text, f"  Correct text [{flat(row['text'])}]: ", int(row["start"]), flat(row["text"]))
        if span is None:
            return
        set_span(row, text, span)
        row["label"] = ask_label(row["label"])
        if f"{flat(row['text'])} = {row['label']}" != old:
            if row["status"] != "added":
                row["status"] = "fix"
            row["note"] = f"changed in the hand check from: {old}"
    else:
        print("  Nothing changed.")


def save(sheet):
    tmp = ne.SHEET.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ne.FIELDS)
        w.writeheader()
        for rows in sheet.values():
            w.writerows(rows)
    tmp.replace(ne.SHEET)


def check_page(key, saved, text, n, total):
    """The page's rows once the person answers y, or None if skipped."""
    rows = [dict(r) for r in saved]
    suggest(rows, key, text)
    show(key, rows, text, n, total)
    print("\n" + HELP)
    while True:
        a = ask("\nIs this page right? y / number / a / s / q: ").lower()
        if a == "y":
            return rows
        if a == "s":
            return None
        if a == "q":
            print("Stopped. Run the same command to carry on.")
            sys.exit(0)
        if a == "a":
            span = ask_span(text, "  Text to add, exactly as on the page: ")
            if span and not add(rows, key, text, span, ask_label("ORG"), "added in the hand check"):
                print("  That one is already in the list.")
        elif a.isdecimal() and 1 <= int(a) <= len(rows):
            change(rows, rows[int(a) - 1], text)
        else:
            print(HELP)
            continue
        show_list(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--again", action="store_true", help="go through every page again")
    again = ap.parse_args().again
    if not ne.SHEET.exists():
        sys.exit("No sheet yet. Run: python scripts/ner_eval.py tag")
    reg = ne.Registry(ne.config.ARTIFACTS / "registry.sqlite")
    texts = ne.page_texts(reg)
    with open(ne.SHEET, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sheet = {}
    for r in rows:
        sheet.setdefault(r["page_key"], []).append(r)
    bad = [k for k, rs in sheet.items() if k not in texts
           or any(texts[k][int(r["start"]):int(r["end"])] != r["text"] for r in rs)]
    bad += [k for k, phrase, *_ in MISSED if k not in bad and not places(texts.get(k, ""), phrase)]
    if bad:
        sys.exit("The page text in the app no longer matches the sheet for: " + ", ".join(sorted(set(bad)))
                 + "\nNothing was changed. Run these two, then try again:\n"
                   "  python scripts/build_registry.py --fresh\n  python scripts/run_ocr.py")

    def unchecked():
        return [k for k, rs in sheet.items() if any(r["status"].strip().upper() == "CHECK" for r in rs)]

    todo = list(sheet) if again else unchecked()
    if todo:
        # the Hindi statute page has no rows, but it still has to be read for missed ones
        blank = [p.stem.rpartition("_") for p in sorted((ne.WORK / "ner_pages").glob("*.txt"))]
        todo += [k for k in (f"{a}#{b}" for a, _, b in blank) if k in texts and k not in sheet]
        backup = ne.SHEET.with_name("ner_gold_before_check.csv")
        if not backup.exists():
            shutil.copy(ne.SHEET, backup)
    for n, key in enumerate(todo, 1):
        done = check_page(key, sheet.get(key, []), texts[key], n, len(todo))
        if done is not None:
            if done:
                sheet[key] = done
            save(sheet)
            print("Saved.")
    left = unchecked()
    if left:
        sys.exit(f"\n{len(left)} pages still to check. Run the same command to finish and get the score.")
    count = {}
    for rs in sheet.values():
        for r in rs:
            count[r["status"]] = count.get(r["status"], 0) + 1
    print("\nAll pages checked: " + ", ".join(f"{count.get(s, 0)} {s}" for s in ("ok", "fix", "wrong", "added")) + "\n")
    ne.cmd_score(reg)
    print("\nSaved to reports/ner_eval.json. To put it in the report: python scripts/make_report.py")


if __name__ == "__main__":
    main()
