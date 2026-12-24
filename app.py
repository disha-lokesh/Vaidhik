"""The Streamlit app.  Run:  python -m streamlit run app.py

The sidebar client selector is the only source of matter_id. Every read of a client's file,
transcript or cached output goes through registry.Access (or a function given the matter),
and every cache key holds the matter and the exact file version.
"""
import base64
import csv
import html
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()

import streamlit as st  # noqa: E402

from vaidhai import claims, config, errors, filters, graph, meetings, minutes, payments, petition, rerank  # noqa: E402
from vaidhai.answer import ask_client_files  # noqa: E402
from vaidhai.entities import tag  # noqa: E402
from vaidhai.errors import StepError  # noqa: E402
from vaidhai.highlight import boxes_for, render_with_boxes  # noqa: E402
from vaidhai.imports import import_upload  # noqa: E402
from vaidhai.registry import Access, AccessDenied, Registry  # noqa: E402

APP_NAME = "Vaidhik"  # the name shown on screen; change it here only
TAGLINE = "Legal document review"
STATIC = config.ROOT / "static"
st.set_page_config(page_title=APP_NAME, page_icon=str(STATIC / "logo.png"), layout="wide")
st.html(config.ROOT / "style.css")
# on the green panels the logo's two colours swap: a pale tile with a green letter
_logo = (STATIC / "logo.svg").read_text(encoding="utf-8").replace("#FFFFFF", "#17382E").replace("#1F5A48", "#F4F8F6")
# on the login page the top line is drawn first and the letter then drops from it
_drawn = _logo.replace("<rect", """<style>
  path { animation: line .7s .1s ease-in-out both } path + path { animation: letter .6s .65s ease-out both }
  @keyframes line { from { transform: scaleX(0) } } @keyframes letter { from { opacity: 0; clip-path: inset(0 0 100% 0) } }
  @media (prefers-reduced-motion: reduce) { path, path + path { animation: none } }</style><rect""", 1)


def brand(svg: str) -> str:
    picture = base64.b64encode(svg.encode()).decode()
    return f"<div class='brand'><img alt='' src='data:image/svg+xml;base64,{picture}'><span>{APP_NAME}</span></div>"


DB = config.ARTIFACTS / "registry.sqlite"
MATTERS = {"Public law only": None, "Client A (matter-a)": "matter-a", "Client B (matter-b)": "matter-b"}


# ------------------------------------------------------------------ login page
# A front door only: it checks nothing and protects nothing. Clients are kept apart by registry.Access.

def set_logged_in(value: bool):
    st.session_state["logged_in"] = value


if not st.session_state.get("logged_in"):
    st.html(f"<div class='login-panel'>{brand(_drawn)}<p>{TAGLINE}</p></div>")
    with st.container(key="login"):
        st.html("<h1>Log in</h1><p>Open client files, search the law and check every answer against its source.</p>")
        st.button("Log in", type="primary", on_click=set_logged_in, args=(True,))
        st.html("<div class='note'>Demo access: this button logs you straight in, with no password. "
                "Accounts and authentication will be added later.</div>")
    st.stop()


# ------------------------------------------------------------------ cached objects

@st.cache_resource
def registry():
    return Registry(DB)


@st.cache_resource(show_spinner="Loading the search indexes ...")
def engine(use_dense: bool):
    from vaidhai.search import SearchEngine
    return SearchEngine(use_dense=use_dense)


@st.cache_resource(show_spinner="Loading the reranker ...")
def reranker(weights_sha: str):
    return rerank.load_frozen("preferred")


@st.cache_resource(show_spinner="Loading the meeting model ...")
def role_model(weights_sha: str):
    return meetings.RoleModel()


@st.cache_resource
def link_graph(modified: float):
    return graph.load(config.ARTIFACTS / "graph.json")


@st.cache_data
def entities_for(matter: str | None, text: str, language: str):
    return tag(text, language)


@st.cache_data(show_spinner="Reading roles from the meeting ...")
def meeting_roles(matter: str, transcript_sha: str, model_sha: str, spans: list):
    # matter, transcript and model are all in the key, so nothing is reused across clients or versions
    return role_model(model_sha).predict(spans)


# ------------------------------------------------------------------ small display helpers

def esc(t: str) -> str:
    return html.escape(t).replace("\n", " ").replace("$", "&#36;")


def quote(text: str, start: int, end: int, around: int = 350):
    """The exact source span, highlighted inside its surrounding text."""
    a, b = max(0, start - around), min(len(text), end + around)
    st.html(f"<div class='src'>{'… ' if a else ''}{esc(text[a:start])}<mark>{esc(text[start:end])}</mark>"
            f"{esc(text[end:b])}{' …' if b < len(text) else ''}</div>")


def verdict(text: str, kind: str, why: str = ""):
    """A decision in words; the colour only repeats it. kind: good, warn or bad."""
    st.html(f"<div class='verdict {kind}'>{html.escape(text[:1].upper() + text[1:])}</div>"
            + (f"<div class='note'>{html.escape(why)}</div>" if why else ""))


def heading(k: str) -> str:
    fixed = {"query_id": "Question", "mrr@5": "MRR@5", "f1": "F1", "initial F1": "Initial F1", "claim_id": "Check", "peak_rss_mib": "Peak RAM (MiB)",
             "median_ms": "Median ms", "mean_ms": "Mean ms", "max_ms": "Max ms", "hybrid_only_median_ms": "Hybrid only, median ms"}
    return fixed.get(k, k.replace("_", " ")[:1].upper() + k.replace("_", " ")[1:])


def table(rows: list[dict]):
    """A small results table. Long ones use st.dataframe, which scrolls."""
    keys = [k for k in rows[0] if any(r.get(k) not in (None, "") for r in rows)]

    def number(v):
        try:
            float(v)
            return not isinstance(v, bool)
        except (TypeError, ValueError):
            return False
    numeric = {k for k in keys if all(number(r[k]) for r in rows if r.get(k) not in (None, ""))}

    def cell(k, v):
        if isinstance(v, bool):
            v = "Yes" if v else "No"
        shown = "" if v is None else "Mean" if v == "MEAN" else str(v)
        return f"<td{' class=n' if k in numeric else ''}>{html.escape(shown)}</td>"
    head = "".join(f"<th{' class=n' if k in numeric else ''}>{html.escape(heading(k))}</th>" for k in keys)
    body = "".join("<tr>" + "".join(cell(k, r.get(k)) for k in keys) + "</tr>" for r in rows)
    st.html(f"<div class='t'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def gap():
    """Space between two sections of a page."""
    st.html("<div class='gap'></div>")


def version_name(version: str) -> str:
    """Public PDFs have one version, the copy that was downloaded."""
    return "Downloaded copy" if version == "download-snapshot" else version


def written_date(iso: str | None) -> str:
    """1963-01-15 as 15 January 1963; anything else is shown as supplied."""
    try:
        d = datetime.strptime(iso or "", "%Y-%m-%d")
        return f"{d.day} {d:%B %Y}"
    except ValueError:
        return iso or "no date"


def show_library_source(doc: dict, start: int, end: int):
    """Judgments open the supplied text; statutes also open the original PDF page."""
    st.caption(f"{doc['title']} · record {doc['document_id']} · characters {start} to {end}")
    quote(doc["text"], start, end)
    page = next((p["page"] for p in doc.get("page_map") or [] if p["offset_start"] <= start < p["offset_end"]), None)
    pdf = config.DATA / "raw_pdfs" / f"{doc['document_id'].removesuffix('-extract')}_source_en.pdf"
    if page and pdf.exists():
        from vaidhai.extract import native_page
        words = native_page(pdf, page)["words"]
        st.image(render_with_boxes(pdf, page, boxes_for(doc["text"][start:end], words)), caption=f"Original PDF, page {page}")
    elif not page:
        st.caption("The court's PDF is not supplied for judgments, so this is the supplied text.")


def show_file_source(ev):
    """Open the exact version a value was read from, and say if a newer copy exists."""
    v = acc.version(ev.document_id, ev.version_id)
    if v["newer_copy_exists"]:
        st.warning(f"This comes from {ev.version_id}. A newer copy exists: {v['current_version_id']}. "
                   "The original stays available unchanged.")
    st.caption(f"{ev.document_id} {ev.version_id}, page {ev.page}, characters {ev.start} to {ev.end}")
    ex = {e["method"]: e for e in acc.page(ev.document_id, ev.page, ev.version_id)["extractions"]}
    used = ex["native"] if ex.get("native") and ex["native"]["quality"]["use_native"] else ex["ocr"]
    quote(used["text"], ev.start, ev.end, 200)
    boxes = boxes_for(used["text"][ev.start:ev.end], json.loads(used["words_json"] or "[]"))
    st.image(render_with_boxes(reg.file_for(v["sha256"]), ev.page, boxes), caption="Source page")


def report(name: str):
    p = config.REPORTS / name
    if not p.exists():
        return None
    if name.endswith(".json"):
        return json.load(open(p, encoding="utf-8"))
    if name.endswith(".jsonl"):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return list(csv.DictReader(open(p, encoding="utf-8")))


def failed(e: StepError):
    st.error(f"{e.message}\n\nStep: {e.step}. Reference: {e.trace_id}.")
    if e.detail:
        with st.expander("Diagnostic details"):
            st.text(f"Step: {e.step}\nReference: {e.trace_id}\nCause: {e.detail}")
            st.caption("The same record is in the error log on the Reliability tab.")


def rejected(quality: dict) -> str:
    """Why a page's own text was not used, in plain words."""
    if any("page is an image" in r for r in quality["reasons"]):
        return "This page is a picture, such as a scan. The PDF holds no text for it, so the app read the picture with OCR."
    if quality["malformed_hindi_rate"]:
        return (f"The PDF's own Hindi text is broken ({quality['malformed_hindi_rate']:.0%} of its words are damaged by an old "
                "font), so the app read the page picture with OCR.")
    return "The PDF's own text has unreadable characters, so the app read the page picture with OCR."


def not_run(command: str):
    st.info(f"Not run yet on this computer. Command: `{command}`")


# ------------------------------------------------------------------ client folder

if not DB.exists():
    st.error("No document registry found. Run `python scripts/build_registry.py --fresh` and "
             "`python scripts/run_ocr.py` first.")
    st.stop()
reg = registry()
st.sidebar.html(f"{brand(_logo)}<div class='brand-sub'>{TAGLINE}</div>")
folder = st.sidebar.selectbox("Client folder", list(MATTERS), index=1)
matter = MATTERS[folder]
acc = Access(reg, matter)
K = f"{matter}:"  # widget keys carry the client, so switching clients never keeps the other's selections
st.sidebar.html("<div class='side-note'>Shared law is visible in every folder. A client's files, transcript, minutes and "
                "results are visible only in its own folder.</div>")
st.sidebar.button("Log out", on_click=set_logged_in, args=(False,))
mine = [d for d in acc.documents() if d["matter_id"] is not None]


def count(n: int, thing: str) -> str:
    return f"{n} {thing}" + ("" if n == 1 else "s")


holds = (f"{count(len(mine), 'client document')}, {count(len(meetings.transcripts_for(matter)), 'meeting transcript')}"
         if matter else "Shared library, no client files")
st.html(f"<div class='folder'><h1>{html.escape(folder.split(' (')[0])}</h1><span>{holds}</span></div>")
tabs = st.tabs(["Documents", "Search", "Client review", "Meeting", "Results", "Reliability"])

# ------------------------------------------------------------------ Documents
with tabs[0]:
    with st.expander("Upload a PDF"):
        up = st.file_uploader("PDF file", type=["pdf"], key=K + "up")
        c1, c2 = st.columns(2)
        lang = c1.selectbox("Language", ["en", "hi"], format_func={"en": "English", "hi": "Hindi"}.get, key=K + "lang")
        fix = c2.selectbox("This file is", [None] + [d["document_id"] for d in mine], key=K + "fix",
                           format_func=lambda x: "a new document" if x is None else f"a corrected copy of {x}")
        if up and st.button("Import", key=K + "import"):
            try:
                r = import_upload(reg, up.name, up.getvalue(), matter, lang, fix)
                if r["status"] == "new_version":
                    st.success(f"Imported as {r['document_id']} {r['version_id']}. " +
                               " ".join(f"Page {p['page']}: {p['how']}." for p in r["pages_read"]))
                    if r["pages_skipped"]:
                        st.warning(f"{r['pages_skipped']} later pages were not read.")
                    if fix:
                        st.info("The earlier copy is still the current one. Choose the new version below to switch.")
                else:
                    st.success(f"These bytes are already stored as {r['document_id']} {r['version_id']}. "
                               "No second document was created; the new filename was added as another name for it.")
            except StepError as e:
                failed(e)

    docs = acc.documents()
    label = {d["document_id"]: f"{d['document_id']}  ({'shared law' if d['matter_id'] is None else 'this client'})"
             for d in docs}
    first = next((i for i, d in enumerate(docs) if d["matter_id"]), 0)
    c_doc, c_ver, c_page = st.columns([5, 4, 2], gap="large")
    doc_id = c_doc.selectbox("Document", list(label), index=first, format_func=label.get, key=K + "doc")
    versions = [r[0] for r in reg.db.execute(
        "SELECT version_id FROM versions WHERE document_id=? ORDER BY version_id", (doc_id,))]
    cur = acc.version(doc_id)["version_id"]
    ver = c_ver.radio("Version", versions, index=versions.index(cur), horizontal=True, key=K + "ver" + doc_id,
                      format_func=version_name)
    if len(versions) > 1:
        c_ver.caption(f"Current copy: {cur}")
    if ver != cur and c_ver.button(f"Make {version_name(ver)} the current copy", key=K + "cur" + doc_id):
        reg.set_current(doc_id, ver); st.rerun()
    v = acc.version(doc_id, ver)
    if v["newer_copy_exists"]:
        st.warning(f"You are viewing {ver}, which a citation may point to. The current copy is "
                   f"{v['current_version_id']}. This copy stays available unchanged.")
    names = [Path(a).name for a in v["aliases"]]
    st.caption(f"File: {names[0]}" + (f". The same file also arrived as {', '.join(names[1:])}, so it is stored once."
                                      if len(names) > 1 else ""))
    with st.expander("File identity"):
        st.caption("The fingerprint is worked out from the file's contents. Two files with the same fingerprint are the same "
                   "file, whatever they are called, and any change to a file changes it.")
        facts = (("Document", doc_id), ("Version", ver), ("Fingerprint (SHA-256)", v["sha256"]), ("Stored under", ", ".join(v["aliases"])))
        st.html("<dl class='facts'>" + "".join(f"<dt>{k}</dt><dd>{html.escape(x)}</dd>" for k, x in facts) + "</dl>")

    page_rows = reg.db.execute("SELECT DISTINCT page_no FROM pages WHERE sha256=? ORDER BY page_no",
                               (v["sha256"],)).fetchall()
    if not page_rows:
        st.info("This law is not opened page by page here. Its text can be searched in the Search tab.")
    else:
        page_no = c_page.selectbox("Page of the PDF", [r[0] for r in page_rows], key=K + "page" + doc_id)
        ex = {e["method"]: e for e in acc.page(doc_id, page_no, ver)["extractions"]}
        native = ex.get("native")
        use_native = bool(native and native["quality"]["use_native"])
        chosen = native if use_native else ex.get("ocr")
        if v["n_pages"] and len(page_rows) < v["n_pages"]:
            st.caption(f"{len(page_rows)} of {v['n_pages']} pages read.")
        if use_native:
            st.caption("This PDF holds good text of its own, so the app copied it directly. That is exact, so OCR was not needed.")
        elif native:
            st.info(rejected(native["quality"]))
        empty = {"native": "Nothing to show: this page is a picture and holds no text.",
                 "ocr": "Not needed: the PDF's own text passed the check." if use_native else
                        "OCR did not run for this page. See the error log on the Reliability tab, or run python scripts/run_ocr.py."}
        for col, m, title in zip(st.columns(2, gap="large"), ("native", "ocr"), ("Text stored in the PDF (native)", "Text read from the picture (OCR)")):
            col.html(f"<div class='pane-title'>{title}" + ("<em>Used by the app</em>" if chosen and chosen["method"] == m else "")
                     + "</div>")
            if m in ex and ex[m]["text"].strip():
                col.container(height=320).html(f"<div class='src page'>{html.escape(ex[m]['text'])}</div>")
            else:
                col.caption(empty[m])
        if chosen:
            language = next(d["language"] for d in docs if d["document_id"] == doc_id) or "en"
            ents = entities_for(matter, chosen["text"], language)
            gap()
            st.subheader(f"Names, dates, amounts and law references ({len(ents)})")
            if ents:
                st.caption("Choose one to open it in its source.")
                c_list, c_source = st.columns([2, 5], gap="large")
                shown = [" ".join(e["text"].split()) for e in ents]
                # a radio finds its choice by label, so a repeated value needs its own label
                shown = [x if shown.count(x) == 1 else f"{x} (mention {shown[:i + 1].count(x)})" for i, x in enumerate(shown)]
                with c_list.container(height=640, key="entities"):
                    pick = st.radio("Found on this page", range(len(ents)), key=f"{K}ent{doc_id}{ver}{page_no}",
                                    format_func=shown.__getitem__,
                                    captions=[e["label"].replace("_", " ").capitalize() for e in ents],
                                    label_visibility="collapsed")
                e, t = ents[pick], chosen["text"]
                with c_source:
                    quote(t, e["start"], e["end"], 160)
                    st.caption(f"{doc_id} {ver}, page {page_no}, characters {e['start']} to {e['end']}, found by {e['source']}")
                    occ = sum(1 for x in ents[:pick] if x["text"] == e["text"])
                    boxes = boxes_for(e["text"], json.loads(chosen["words_json"] or "[]"), occ)
                    st.image(render_with_boxes(reg.file_for(v["sha256"]), page_no, boxes),
                             caption=("Source page. The box is placed using the word positions " +
                                      ("saved inside the PDF, so no OCR was used." if use_native else "found by OCR.")) if boxes
                             else "Source page (could not place a box for this text)")

# ------------------------------------------------------------------ Search
with tabs[1]:
    asked, options, coverage = st.container(), st.container(), st.container()
    f1, f2, f3, f4 = options.columns(4)
    g1, g2, g3 = options.columns(3)
    use_dense = g3.checkbox("Load the dense model", value=True, help="Turn off to use Sparse search only.")
    eng = engine(use_dense)
    words = sum(d["word_count"] for d in eng.docs)
    coverage.caption(f"Sparse index: {len(eng.docs)} records, {words:,} words, {len(eng.passages):,} passages. Dense index: " +
                     ("the same records and passages. Hybrid uses both." if eng.dense else "not loaded."))
    mode = asked.radio("Where the question comes from", ["Type a question", "Supplied test question", "From the client's petition"],
                       horizontal=True, key=K + "mode")
    preset, from_petition, q = {}, False, ""
    if mode == "Type a question":
        q = asked.text_input("Question", "What limit does Section 74 place on compensation for a contractual penalty?", key=K + "q")
    elif mode == "Supplied test question":
        qs = [x for x in map(json.loads, open(config.QUERIES, encoding="utf-8")) if x["input_type"] == "question"]
        preset = asked.selectbox("Test question", qs, format_func=lambda x: f"{x['query_id']}: {x['question']}", key=K + "sup")
        q = preset["question"]
        asked.caption("The filters below are the ones supplied with this question.")
    else:
        pets = [d for d in mine if payments.speaker_of(payments.page_text(acc, d["document_id"])) == "petitioner"]
        if not pets:
            asked.info("This client folder has no petition.")
        else:
            from_petition = True
            text = payments.page_text(acc, pets[0]["document_id"])
            q = petition.derive_question(text, "From the uploaded petition, find relevant law about a disputed "
                                               "full-and-final settlement, including material supporting and limiting further claims."
                                         if "settle" in text.lower() else "Find relevant law about the dispute in this "
                                         "petition, including material supporting and limiting the client's claims.")
            asked.text_area("Question read from the petition (the same for every method)", q, height=120, disabled=True,
                         key=K + "pq")
    pk = K + preset.get("query_id", mode)
    method = f1.selectbox("Method", ["hybrid", "sparse", "dense"], key=K + "method", format_func=str.capitalize)
    courts = [None] + sorted({d["court"] for d in eng.docs if d["court"]})
    types = [None] + sorted({d["document_type"] for d in eng.docs})
    court = f2.selectbox("Court", courts, index=courts.index(preset.get("court")), key=pk + "court",
                         format_func=lambda x: x or "Any")
    raw_date = f3.text_input("Decided on or before", preset.get("decision_date_to") or "", key=pk + "date",
                             placeholder="YYYY or YYYY-MM-DD")
    dtype = f4.selectbox("Type", types, index=types.index(preset.get("document_type")), key=pk + "type",
                         format_func=lambda x: x.replace("_", " ").capitalize() if x else "Any")
    want_rr = g1.checkbox("Rerank the Hybrid top 20 with the trained model", value=True, key=K + "rr")
    gpath = config.ARTIFACTS / "graph.json"
    want_graph = g2.checkbox("Follow links between sources (graph)", value=False, key=K + "graph", disabled=not gpath.exists(),
                             help=None if gpath.exists() else "Run python scripts/eval_graph.py first.")
    try:
        date_to = filters.parse_date(raw_date)
    except ValueError:
        st.error("Write the date as YYYY-MM-DD, for example 2005-12-31, or just the year."); q = ""
    if q:
        rr = None
        if want_rr and method == "hybrid":
            try:
                rr = reranker(json.dumps(rerank.frozen()["checkpoints"]))
            except StepError as e:
                failed(e)
        g = link_graph(gpath.stat().st_mtime)[0] if want_graph else None
        resp = eng.search(q, {"court": court, "decision_date_to": date_to, "document_type": dtype}, method, k=20,
                          reranker=rr if eng.dense else None, graph=g)
        if resp.note:
            st.warning(resp.note)
        if resp.filters_set:
            st.caption(f"{resp.method.capitalize()}: {resp.allowed_docs} of {len(eng.docs)} records searched, {len(resp.excluded)} "
                       f"excluded by your filters, {resp.seconds * 1000:.0f} ms")
        else:
            st.caption(f"{resp.method.capitalize()}: no filter is set, so all {len(eng.docs)} records were searched, "
                       f"{resp.seconds * 1000:.0f} ms")
        if resp.excluded:
            with st.expander(f"Why {len(resp.excluded)} records were excluded"):
                st.dataframe([{"record": did, "title": eng.docs_by_id[did]["title"], "reason": "; ".join(why)}
                              for did, why in resp.excluded.items()], hide_index=True)

        gap()
        st.subheader("Answer")
        ans = eng.answerer.answer(q, resp.results, client_claim=from_petition)
        if not ans.sufficient:
            st.warning(ans.note)
        elif ans.note:
            st.info(ans.note)
        for n, c in enumerate(ans.sentences, 1):
            tags = [c.stance] if c.stance else []
            tags += ["a party's argument, not the court's finding"] if c.is_argument else []
            tags += ["found through a graph link"] if c.source.path else []
            with st.container(key=f"row-answer-{n}"):
                c1, c2 = st.columns([5, 2], gap="large")
                c1.html(f"<div class='src'><span class='num'>{n}.</span> {esc(c.text)}</div>" +
                        (f"<div class='note'>{html.escape('; '.join(tags)).capitalize()}</div>" if tags else ""))
                with c2.popover(c.source.doc["title"][:60], type="tertiary"):
                    show_library_source(c.source.doc, c.start, c.end)
        st.caption("Every sentence is copied from a source. The labels under a sentence come from keyword rules and can be wrong.")

        gap()
        st.subheader("Ranked passages")
        ranked = st.container(key="ranked")
        for r in resp.results[:10]:
            p, d = r.passage, r.doc
            where = f"page {p.page}" if p.page else f"characters {p.start} to {p.end}"
            with ranked.expander(f"{r.rank}. {d['title']} ({written_date(d.get('decision_date'))})"):
                ranks = [f"Sparse rank {r.sparse_rank or 'none'}", f"Dense rank {r.dense_rank or 'none'}"]
                ranks += [f"reranker score {r.rerank_score:.2f}"] if r.rerank_score is not None else []
                st.caption(f"{p.passage_id}, {where}. " + ", ".join(ranks) + ".")
                if r.path:
                    st.markdown("**Path:** " + " → ".join(eng.docs_by_id[n]["title"] if n in eng.docs_by_id else n for n in r.path))
                    for s in r.support:
                        st.caption(f"{s['relation'].replace('_', ' ')}: “{s['text']}” ({s['passage_id']})")
                st.html(f"<div class='src'>{html.escape(p.text)}</div>")

# ------------------------------------------------------------------ Client review
with tabs[2]:
    if not mine:
        st.info("Choose a client folder in the sidebar to review its documents.")
    else:
        st.subheader("Compare two accounts")
        opts = [(d["document_id"], r[0]) for d in mine for r in reg.db.execute(
            "SELECT version_id FROM versions WHERE document_id=? ORDER BY version_id", (d["document_id"],))]
        current = {d["document_id"]: acc.version(d["document_id"])["version_id"] for d in mine}
        who = {d: payments.speaker_of(payments.page_text(acc, d)) for d in current}
        li = next((i for i, (d, _) in enumerate(opts) if who[d] == "petitioner"), 0)
        ri = next((i for i, (d, ver_) in enumerate(opts) if who[d] == "respondent" and ver_ == current[d]), len(opts) - 1)
        name = lambda o: f"{o[0]} {o[1]}" + (" (current)" if current[o[0]] == o[1] else " (not current)")  # noqa: E731
        grid = [1.5, 2.2, 2.2, 1.5]
        head = st.container(key="compare-head")
        _, c1, c2, _ = head.columns(grid, gap="medium")
        stamp = "".join(current.values())  # a new current copy resets the choice below to it
        left = c1.selectbox("First document", opts, index=li, format_func=name, key=K + "l" + stamp)
        right = c2.selectbox("Second document", opts, index=ri, format_func=name, key=K + "r" + stamp)
        for d, ver_ in {left, right}:
            if current[d] != ver_:
                st.warning(f"{d} {ver_} is not the current copy ({current[d]} is).")
        rows = payments.compare(payments.extract(acc, *left), payments.extract(acc, *right))
        for n, r in enumerate(rows):
            with st.container(key=f"row-compare-{n}"):
                c0, c1, c2, c3 = st.columns(grid, gap="medium")
                c0.markdown(f"**{r['field']}**")
                for col, side, opt in ((c1, r["left"], left), (c2, r["right"], right)):
                    if side.evidence:
                        with col.popover(side.display, type="tertiary"):
                            st.caption(f"Said by the {side.evidence.speaker}. This is a statement, not a court finding.")
                            if side.note:
                                st.info(side.note)
                            show_file_source(side.evidence)
                    else:
                        col.markdown(side.display); col.caption(side.note)
                with c3:
                    verdict(r["verdict"], "bad" if r["verdict"] == "accounts conflict" else "warn" if "one side" in r["verdict"]
                            or "missing" in r["verdict"] else "good")
        st.caption("Values are read from the selected copies each time. A missing value is never filled from the other document.")

        gap()
        st.subheader("Ask about this client's files")
        fq = st.text_input("Question", "What amount and payment date do the documents state for INV-2026-017?", key=K + "fq")
        reply_to = ask_client_files(acc, fq) if fq else None
        if reply_to and reply_to.note:
            st.warning(reply_to.note)
        for n, s in enumerate(reply_to.sentences if reply_to else []):
            told = ". ".join(f"{label}: {value}" for label, value in s.values)
            with st.container(key=f"row-file-{n}"):
                c1, c2 = st.columns([5, 2], gap="large")
                where = f"{s.document_id} {s.version_id}" + (f", page {s.page}" if s.page else "")
                c1.html((f"<div class='told'>{esc(told)}</div>" if told else "") + f"<div class='src'>{esc(s.text)}</div>")
                if s.page:
                    with c2.popover(where, key=f"{K}fs{n}", type="tertiary"):
                        show_file_source(s)
                else:
                    c2.caption(where)
        if reply_to and reply_to.sentences:
            st.caption("These are the parties' own statements, not court findings.")

        gap()
        st.subheader("Check whether a passage supports a statement")
        reply = [(d, ver_) for d, ver_ in opts if who[d] == "respondent"] or opts
        base = payments.extract(acc, *reply[0])
        example = (f"The reply says that {base['amount'].display} was paid on {base['date'].display}."
                   if not base["amount"].missing and not base["date"].missing else "")
        statement = st.text_input("Statement (keep it fixed and change only the cited copy)", example, key=K + "st")
        c1, c2 = st.columns([2, 3], gap="medium")
        target = c1.selectbox("Cited document", opts, index=opts.index(reply[0]), format_func=name, key=K + "ct" + stamp)
        sents = [(s, e) for s, e in payments.sentences(payments.page_text(acc, target[0], 1, target[1]))]
        page = payments.page_text(acc, target[0], 1, target[1])
        pay = payments.extract(acc, *target)["amount"].evidence
        idx = next((i for i, (s, _) in enumerate(sents) if pay and s == pay.start), 0)
        cited = c2.selectbox("Cited sentence", sents, index=idx, format_func=lambda x: payments.flat(page[x[0]:x[1]]),
                             key=f"{K}cs{target}")
        if statement and cited:
            decision, why = claims.check(statement, claims.Cited(page[cited[0]:cited[1]], payments.speaker_of(page)))
            verdict(decision, {"supported": "good", "unsupported": "bad"}.get(decision, "warn"), why)
        if matter == "matter-a":
            with st.expander("The nine supplied checks (C01 to C09)"):
                res = report("claim_checks.json")
                if res is None:
                    not_run("python scripts/eval_claims.py")
                else:
                    st.markdown(f"Accuracy {res['accuracy']:.2f} on {res['n']} statements. False acceptance rate "
                                f"{res['false_acceptance_rate']:.2f}. Supported statements accepted: "
                                f"{res['supported_accepted']}. Decisions: "
                                f"{', '.join(f'{n} {d}' for d, n in res['decision_counts'].items())}.")
                    table([{k: r[k] for k in ("claim_id", "claim", "decision", "expected", "reason")} for r in res["cases"]])

# ------------------------------------------------------------------ Meeting
with tabs[3]:
    listed = meetings.transcripts_for(matter)
    if not listed:
        st.info("This client folder has no meeting transcript.")
    for t in listed:
        transcript = (config.PACK / t["path"]).read_text(encoding="utf-8")
        spans, how = meetings.spans_of(transcript)
        left, right = st.columns([6, 5], gap="large")
        try:
            info = meetings.MODEL_DIR / "training.json"
            sha = json.load(open(info))["weights_sha256"] if info.exists() else "missing"
            if sha == "missing":
                meetings.RoleModel()  # raises the logged, user-facing error
            roles = meeting_roles(matter, t["sha256"], sha, spans)
        except StepError as e:
            failed(e); roles = None
        with left:
            st.subheader("Transcript" + (" with predicted roles" if roles else ""))
            st.caption(f"Meeting on {written_date(t['meeting_date'])}, from {Path(t['path']).name}. {len(spans)} passages, boundaries: {how}.")
            turns = []
            for i, s in enumerate(spans):
                if not turns or s["turn_id"] != turns[-1][0]:
                    turns.append((s["turn_id"], s["speaker"], []))
                role = f"{roles[i][0].replace('_', ' ').capitalize()}, {roles[i][1]:.2f}" if roles else ""
                turns[-1][2].append(f"<div class='span'><div class='src'>{esc(s['text'])}</div><div class='role'>{role}</div></div>")
            with st.container(height=760):
                st.html("".join(f"<div class='turn'><h4>{esc(who_)} <span class='num'>{t_}</span></h4>{''.join(body)}</div>"
                                for t_, who_, body in turns))
        with right:
            if roles:
                st.subheader("Minutes")
                st.caption("Built by rules from the predicted roles, so a wrong role gives a wrong entry. "
                           "Check each entry against its turn number in the transcript.")
                m = minutes.build(spans, roles)

                def entry(x, *facts):
                    if x.get("changed_by"):
                        facts += (f"{x['status']} by {x['changed_by']['turn_id']}: “{x['changed_by']['text']}”",)
                    lines = "".join(f"<div class='note'>{esc(f)}</div>" for f in facts if f)
                    return (f"<div class='entry'><div class='src'>{esc(x['text'])}</div>{lines}"
                            f"<div class='note'>{esc(x['speaker'])}, {x['turn_id']}</div></div>")

                def section(title, entries):
                    return f"<h4>{title}</h4>" + ("".join(entries) or "<div class='note'>None found</div>")
                parts = [section("Decisions", [entry(x) for x in m["decisions"]]),
                         section("Actions", [entry(x, f"Person: {x['owner']}. Deadline: {x['deadline']}. Status: {x['status']}."
                                                   + (f" Accepted in {x['accepted_in']}." if x["accepted_in"] else ""),
                                                   x.get("gap_note", "")) for x in m["actions"]])]
                for key, title in (("undertakings", "Things people said they will not do"),
                                   ("suggestions", "Suggestions (not actions)"), ("documents_needed", "Documents to get or check"),
                                   ("risks", "Risks"), ("questions", "Open questions"), ("dates", "Dates"),
                                   ("legal_points", "Legal points"), ("statements", "What was reported")):
                    parts.append(section(title, [entry(x, ", ".join(x["documents"]) if key == "documents_needed" else "")
                                                 for x in m[key]]))
                with st.container(height=760):
                    st.html(f"<div class='minutes'>{''.join(parts)}</div>")

# ------------------------------------------------------------------ Results
with tabs[4]:
    st.subheader("Search: Sparse, Dense and Hybrid on the ten public cases")
    rows = report("retrieval_eval.csv")
    table([r for r in rows if r["query_id"] == "MEAN"]) if rows else not_run("python scripts/eval_task2.py")
    gap()
    st.subheader("Graph links off and on (Q01, Q03, Q09)")
    rows = report("graph_eval.csv")
    if rows:
        table(rows)
        paths = report("graph_paths.json") or []
        for p in paths[:3]:
            st.caption(f"{p['query_id']}, rank {p['rank']}: {' → '.join(p['path'])} ({p['passage_id']})")
    else:
        not_run("python scripts/eval_graph.py")
    gap()
    st.subheader("Reranker: hard against easy negatives")
    sel = report("reranker_selection.json")
    if sel:
        val = sel["validation"]
        st.markdown(f"Chosen on validation: **{sel['preferred']} negatives**, learning rate {sel['lr']:g}, {sel['epochs']} epochs. "
                    f"Validation used {val['questions']} questions from {val['families']} held-out case families.")
        if sel["provisional_labels"]:
            st.warning(f"{sel['provisional_labels']} training pairs were not hand-checked when this was trained.")
        table([{"model": k, **val[k]} for k in ("untrained", "hard", "easy")])
        rows = report("rerank_eval.csv")
        if rows:
            table([r for r in rows if r["query_id"] == "MEAN"])
            runs = report("rerank_runs.jsonl")
            qid = st.selectbox("Compare the orders for one question", sorted({r["query_id"] for r in runs}), key=K + "rrq")
            table([{"method": r["method"], **{f"#{x['rank']}": f"{x['passage_id']} ({x['score']})" for x in r["ranking"][:5]}}
                          for r in runs if r["query_id"] == qid])
        else:
            not_run("python scripts/eval_task3.py")
        with st.expander("Training log"):
            st.dataframe(report("reranker_training_log.jsonl"), hide_index=True)
    else:
        not_run("python scripts/train_reranker.py")
    with st.expander("Checked training pairs"):
        st.dataframe([{k: r[k] for k in ("pair_id", "split", "question", "label", "pair_type", "reason", "passage_id", "checked")}
                      for r in rerank.load_pairs()], hide_index=True)
    gap()
    st.subheader("Meeting roles: initial against fine-tuned")
    ev = report("meeting_eval.json")
    if ev:
        a, b = ev["public_eval"]["initial"], ev["public_eval"]["fine_tuned"]
        st.markdown(f"Macro-F1 on {b['spans']} passages from 10 meetings: initial **{a['macro_f1']:.3f}**, fine-tuned **{b['macro_f1']:.3f}**.")
        table([{"role": n, "initial F1": a["per_class"][n]["f1"], **b["per_class"][n]} for n in b["per_class"]])
    else:
        not_run("python scripts/train_meeting.py")

# ------------------------------------------------------------------ Reliability
with tabs[5]:
    gap()
    st.subheader("One step made faster")
    bench = report("task5_benchmark.json")
    if bench:
        table(bench["table"])
        st.markdown(f"{bench['configuration']}. {bench['machine']}. {bench['requests_per_version']} timed requests per version, cache: "
                    f"{bench['cache']}. Same order on {bench['same_order']}. Decision: **{bench['decision']}**.")
    else:
        not_run("python scripts/bench_task5.py")
    st.markdown("**If the library grew:** embedding new passages would slow down first (588 s for 4,767 passages on a MacBook Air). "
                "Exact vector search grows in step with the corpus. Reranking always scores 20 passages, so it stays the same. "
                "A GPU would help embedding and reranking, not BM25 or the file registry.")
    st.subheader("Supplied scenarios")
    rows = report("scenario_checks.json")
    if rows:
        shown = [r for r in rows if matter == "matter-a" or r["scenario"] in ("duplicate", "failure")]
        table([{k: r[k] for k in ("scenario", "check", "passed", "seen")} for r in shown])
        if len(shown) < len(rows):
            st.caption("Checks that quote Client A's files are shown only in Client A's folder.")
    else:
        not_run("python scripts/check_scenarios.py")
    gap()
    st.subheader("Error log")
    st.caption("When a step fails, the message appears on the screen where you were working, with a reference. "
               "This table shows which step failed and why. An error that repeats is listed once, at its latest time.")
    log = errors.recent(8, matter)
    if log:
        table([{"time (UTC)": r["time"][:19].replace("T", " "), "reference": r["trace_id"],
                **{k: r[k] for k in ("step", "message", "detail")}} for r in log])
    else:
        st.caption("No errors recorded for this folder.")
