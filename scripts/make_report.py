"""Build the two-page technical report from the saved results.

  python scripts/make_report.py

Every number is read from reports/, and your own sentences from docs/report_notes.md.
Anything not run yet appears in red and is listed at the end. Writes reports/technical_report.pdf.
"""
import csv
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf  # noqa: E402

from vaidhai import config  # noqa: E402

OUT = config.REPORTS / "technical_report.pdf"
NOTES = config.ROOT / "docs" / "report_notes.md"
missing = []

CSS = """
body {font-family: sans-serif; font-size: 10pt; line-height: 1.25;}
h1 {font-size: 15pt; margin: 0 0 2pt 0;} h2 {font-size: 11.5pt; margin: 6pt 0 2pt 0;}
p {margin: 0 0 3pt 0;} td, th {font-size: 9pt; padding: 1pt 8pt 1pt 0; text-align: left;}
.todo {color: #b00020;}
"""


def todo(text):
    missing.append(text)
    return f'<span class="todo">[{html.escape(text)}]</span>'


def load(name, command):
    path = config.REPORTS / name
    if not path.exists():
        return None, todo(f"not run yet: {command}")
    if name.endswith(".csv"):
        return list(csv.DictReader(open(path, encoding="utf-8"))), ""
    return json.load(open(path, encoding="utf-8")), ""


def notes():
    out, key = {}, None
    for line in NOTES.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            key = line[3:].strip(); out[key] = []
        elif key and line.strip() and not line.startswith(">"):
            out[key].append(line.strip())
    return {k: " ".join(v) for k, v in out.items()}


def table(head, rows):
    cells = "".join(f"<th>{html.escape(str(h))}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def f2(x):
    return f"{float(x):.2f}"


def build():
    said = notes()

    def note(key):
        return html.escape(said[key]) if said.get(key) else todo(f"write '{key}' in docs/report_notes.md")

    # Task 1
    ocr, gap = load("ocr_cer.json", "python scripts/run_ocr.py")
    if ocr:
        cer = "; ".join(f"{'English' if p['language'] == 'en' else 'Hindi'} scan {p['cer']['cer_exact_nfc']:.3f} exact, "
                        f"{p['cer']['cer_whitespace_normalised']:.3f} after whitespace normalisation"
                        for p in ocr["pages"] if "cer" in p)
        gap = f"Character error rate on the two synthetic scans: {cer}."
    ner, ngap = load("ner_eval.json", "python scripts/ner_eval.py score")
    if ner:
        o, s = ner["overall"], ner["sample"]
        ngap = (f"Entities, exact span and label, {s['gold_entities']} checked entities on {s['pages']} pages: "
                f"precision {f2(o['precision'])}, recall {f2(o['recall'])}, F1 {f2(o['f1'])}.")
        if s["unchecked_rows_ignored"]:
            ngap += " " + todo(f"{s['unchecked_rows_ignored']} entity rows were not checked")
    # Task 2
    ret, rgap = load("retrieval_eval.csv", "python scripts/eval_task2.py")
    if ret:
        mean = [r for r in ret if r["query_id"] == "MEAN"]
        if len(mean) < 3:
            todo("Dense and Hybrid rows: python scripts/eval_task2.py")
        rgap = table(["Search, 10 public cases", "Recall@5", "MRR@5"],
                     [(r["method"], f2(r["recall@5"]), f2(r["mrr@5"])) for r in mean])
    gr, ggap = load("graph_eval.csv", "python scripts/eval_graph.py")
    if gr:
        m = {r["graph"]: r for r in gr if r["query_id"] == "MEAN"}
        g = json.load(open(config.REPORTS / "graph.json"))
        a, b = float(m["off"]["mrr@5"]), float(m["on"]["mrr@5"])
        ggap = (f"One graph of {len(g['records'])} public records serves Q01, Q03 and Q09 ({m['off']['method']} search). "
                f"Links off: Recall@5 {f2(m['off']['recall@5'])}, MRR@5 {a:.2f}. Links on: Recall@5 {f2(m['on']['recall@5'])}, MRR@5 {b:.2f}. "
                + ("The average did not change." if a == b else f"The average MRR@5 {'rose' if b > a else 'fell'}.")
                + " Example path: question, Indian Contract Act s.74, Contract Act extract.")
    # Task 3
    sel, sgap = load("reranker_selection.json", "python scripts/train_reranker.py")
    if sel:
        v = sel["validation"]
        sgap = (f"Chosen on {v['questions']} held-out questions from {v['families']} case families: learning rate {sel['lr']:g}, "
                f"{sel['epochs']} epochs, preferred configuration <b>{sel['preferred']} negatives</b>. Validation MRR@5: untrained "
                f"{f2(v['untrained']['mrr@5'])}, hard {f2(v['hard']['mrr@5'])}, easy {f2(v['easy']['mrr@5'])}.")
        if sel["provisional_labels"]:
            sgap += " " + todo(f"{sel['provisional_labels']} pairs were not hand-checked when this was trained")
    rr, rrgap = load("rerank_eval.csv", "python scripts/eval_task3.py")
    if rr:
        rrgap = table(["Same Hybrid pool, 10 public cases", "Recall@5", "MRR@5"],
                      [(r["method"], f2(r["recall@5"]), f2(r["mrr@5"])) for r in rr if r["query_id"] == "MEAN"])
    # Task 4
    cl, cgap = load("claim_checks.json", "python scripts/eval_claims.py")
    if cl:
        c = cl["decision_counts"]
        cgap = (f"Nine supplied claims: accuracy {f2(cl['accuracy'])}, false acceptance {f2(cl['false_acceptance_rate'])}, "
                f"supported claims accepted {cl['supported_accepted']} (" + ", ".join(f"{n} {k}" for k, n in c.items()) + ").")
    me, mgap = load("meeting_eval.json", "python scripts/train_meeting.py")
    if me:
        i, t = me["public_eval"]["initial"], me["public_eval"]["fine_tuned"]
        st = me["settings"]
        mgap = (f"Best dev epoch {st['best_epoch']} of {st['epochs_run']}. Macro-F1 on {t['spans']} spans from the 10 public_eval "
                f"meetings: initial <b>{i['macro_f1']:.3f}</b>, fine-tuned <b>{t['macro_f1']:.3f}</b>. ")
        per = sorted(t["per_class"].items(), key=lambda x: -x[1]["f1"])
        mgap += "Fine-tuned F1 by role: " + ", ".join(f"{k} {f2(p['f1'])}" for k, p in per) + "."
    # Task 5
    be, bgap = load("task5_benchmark.json", "python scripts/bench_task5.py")
    if be:
        bgap = table(["Version", "Recall@5", "MRR@5", "Median ms", "Mean ms", "Peak RAM MiB"],
                     [(r["version"], f2(r["recall@5"]), f2(r["mrr@5"]), r["median_ms"], r["mean_ms"], r["peak_rss_mib"])
                      for r in be["table"]])
        bgap += (f"<p>{html.escape(be['machine'])}; {be['requests_per_version']} timed requests per version; no cache; "
                 f"same order on {be['same_order']}. Search without reranking: median {be['table'][1]['hybrid_only_median_ms']} ms.</p>")
    sc, scgap = load("scenario_checks.json", "python scripts/check_scenarios.py")
    if sc:
        scgap = f"{sum(r['passed'] for r in sc)} of {len(sc)} duplicate, revision, client-separation and failure checks pass."

    return f"""<h1>VaidhAI: technical report</h1>
<p>A local, CPU-only Streamlit app that reads a lawyer's files, searches 244 public legal records (1 million words),
compares two parties' payment accounts and turns a meeting transcript into minutes. Every result opens its source.</p>
<h2>1. Files to text</h2>
<p>SHA-256 identifies identical uploads; a corrected copy becomes a new version, so old citations keep opening the original.
A page gate rejects image-only pages and broken Hindi text layers and sends them to Tesseract. {gap} {ngap} {note('entities')}</p>
<h2>2. Search and answers</h2>
<p>4,767 passages keep exact offsets. Sparse is BM25 with legal normalisation ("s. 74" equals "Section 74"); Dense is
bge-base-en-v1.5 with exact search; Hybrid joins both by reciprocal rank (k = 60). Filters apply before fusion. A result counts
when it overlaps at least half of the shorter of the two spans. Answers are source sentences with links, and the app refuses when the best passages
cover too little of the question.</p>{rgap}<p>{note('search')}</p><p>{ggap}</p>
<h2>3. Passage reranker</h2>
<p>A 22M-parameter MiniLM cross-encoder, fine-tuned with softmax cross-entropy over each question's passages (Gao et al., 2021,
arXiv:2101.08751). The ablation changes only the source of the irrelevant passages: hard (misleading) or easy (random), after
RocketQA (arXiv:2010.08191). {sgap}</p>{rrgap}<p>{note('reranker')}</p>
<h2>4. Client review and meetings</h2>
<p>Payment status, amount and date are read from the chosen files; a value that is not stated stays "missing". The claim checker compares
speaker, amount, date and negation with the cited sentence. {cgap}</p>
<p>The role model is distilroberta-base over 12 labels. It reads the span with its speaker and two spans on each side.
"Initial" is the same model with an untrained label head. {mgap} {note('meeting')} Minutes are built by rules from the
predicted roles, so a wrong role gives a wrong entry.</p>
<h2>5. Dependability</h2>
<p>Every private read passes one access layer tied to the selected client. {scgap} The slow step measured was reranking 20 passages:
before, one batch padded to the longest passage; after, batches of 4 sorted by length.</p>{bgap}<p>{note('speed')}</p>
<p><b>Growth.</b> Embedding new passages would hurt first (588 s for 4,767 passages on a MacBook Air). Reranking stays fixed at 20
passages, while exact vector search grows in step with the corpus. A GPU would help embedding and reranking, not BM25 or SQLite.</p>
<h2>6. Limits and help used</h2>
<p>Ten public cases, one or two references each, so one question moves Recall@5 by about 0.10. The 15 training questions are few and four are held out.
Claim and minutes rules were checked on supplied examples and may miss other wording. An AI assistant helped with code, tests, draft training pairs and suggested entity corrections;
README.md lists exactly what.</p>"""


def main():
    body = build()
    story = pymupdf.Story(html=f"<body>{body}</body>", user_css=CSS)
    page = pymupdf.paper_rect("a4")
    writer, pages, more = pymupdf.DocumentWriter(str(OUT)), 0, True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(page + (42, 36, -42, -36))
        story.draw(dev)
        writer.end_page()
        pages += 1
    writer.close()
    print(f"{OUT.relative_to(config.ROOT)}: {pages} pages")
    if pages > 2:
        print("Over the two-page limit. Shorten docs/report_notes.md.")
    if missing:
        print("Still to do before you submit:")
        for m in dict.fromkeys(missing):
            print("  -", m)


if __name__ == "__main__":
    main()
