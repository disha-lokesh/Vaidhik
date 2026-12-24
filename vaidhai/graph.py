"""A small graph of public records: judgments, law sections and an Act extract.

Nodes: judgment, act_extract, law section ("Indian Contract Act s.74") and unclear section
(a section number whose Act is not named in the passage). Every link stores the exact text
that supports it. A "cites" link only says a source is mentioned. It does not say the court
agreed with it or that the law is unchanged.

Similar names: a citation needs both parties' names (or the full name earlier in the same
judgment), so two different cases against "Saw Pipes" never become one.
"""
from __future__ import annotations

import json
import re

import networkx as nx

from .textutil import flat, terms

SIZE = 12
MAX_ADDED = 3    # passages the graph may contribute to one search
_ACT = {"Indian Contract Act": r"(?:Indian )?Contract Act", "Arbitration Act": r"Arbitration (?:and Conciliation )?Act",
        "Limitation Act": r"Limitation Act"}
_SECTION = re.compile(r"\b(?:sections?|secs?\.?|ss?\.)\s*(\d+[A-Z]?)(?:\s*(?:,|and|&)\s*(\d+[A-Z]?))?", re.I)
_ANY_ACT = re.compile(r"\b(?:[A-Z][A-Za-z]+ )+(?:Act|Code)\b")
_GENERIC = set("the of and union india state ltd limited co company corporation private pvt others another anr ors "
               "uoi m s sri shri dead lrs vs v delhi natural oil gas development authority associates".split())


def section_id(act: str, number: str) -> str:
    return f"{act} s.{number.upper()}"


def _party_keys(title: str) -> list[list[str]]:
    """Distinctive words of each party in a case title."""
    sides = re.split(r"\s+(?:vs?\.?)\s+", title, maxsplit=1, flags=re.I)
    return [[w for w in re.findall(r"[A-Za-z]+", s) if w.lower() not in _GENERIC and len(w) > 2][:2] for s in sides]


def _citation_patterns(title: str):
    sides = [k for k in _party_keys(title)]
    if len(sides) != 2 or not sides[0] and not sides[1]:
        return None, None
    a, b = (r"\W+(?:\w+\W+)?".join(map(re.escape, k)) for k in sides)
    full = re.compile(rf"{a}[^.;]{{0,60}}?\bv(?:s|ersus)?\b\.?[^;]{{0,60}}?{b}" if a and b else
                      rf"{a}[^.;]{{0,40}}?\bv(?:s|ersus)?\b\.?\s*(?:the\s+)?union" if a else rf"\bv(?:s|ersus)?\b\.?\s*{b}", re.I)
    short = re.compile(rf"\b{a or b}(?:'s|’s)?\s+(?:case|\(supra\))", re.I)
    return full, short


def choose_records(reference_docs: list[str], ranked_docs: list[list[str]], size: int = SIZE) -> list[str]:
    """The three tests' reference records, then their top search results in turn."""
    out = list(dict.fromkeys(reference_docs))
    for rank in range(max(map(len, ranked_docs))):
        for lst in ranked_docs:
            if rank < len(lst) and lst[rank] not in out and len(out) < size:
                out.append(lst[rank])
    return out


def build(records: list[dict], passages: list) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    ids = {d["document_id"] for d in records}
    by_doc = {}
    for p in passages:
        if p.document_id in ids:
            by_doc.setdefault(p.document_id, []).append(p)
    for d in records:
        g.add_node(d["document_id"], kind="act_extract" if d["document_type"] == "statutory_extract" else "judgment",
                   title=d["title"], court=d["court"], date=d["decision_date"], family=d["case_family_id"])

    def link(a, b, relation, p, s, e):
        g.add_edge(a, b, relation=relation, passage_id=p.passage_id, document_id=p.document_id,
                   start=p.start + s, end=p.start + e, text=flat(p.text[max(0, s - 80):e + 80]))

    for d in records:  # law section -> the Act extract passage that sets it out
        if d["document_type"] != "statutory_extract":
            continue
        act = next((a for a, pat in _ACT.items() if re.search(pat, d["title"])), None)
        for p in by_doc.get(d["document_id"], []):
            for m in re.finditer(r"(?:^|\n)\s*(\d+[A-Z]?)\.\s*([A-Z][^.—]{10,160}?)\.\s?—", p.text):
                if act and not re.match(r"(?:Subs|Added|Ins|Rep|See|As to)\b", m.group(2)):
                    sec = section_id(act, m.group(1))
                    g.add_node(sec, kind="law_section", title=sec)
                    link(sec, d["document_id"], "set_out_in", p, m.start(1), m.end())

    known = {n for n, k in g.nodes(data="kind") if k == "law_section"}
    for d in records:
        if d["document_type"] == "statutory_extract":
            continue
        for p in by_doc.get(d["document_id"], []):
            done = set()
            for m in _SECTION.finditer(p.text):
                near = p.text[m.end():m.end() + 60]
                follows = next((a for a, pat in _ACT.items() if re.match(r"[^.;]{0,25}?\b" + pat, near)), None)
                acts_here = {flat(a) for a in _ANY_ACT.findall(p.text)}
                only = next((a for a, pat in _ACT.items() if acts_here and all(re.search(pat, x) for x in acts_here)), None)
                act = follows or only  # otherwise the Act is not clear from this passage
                for num in filter(None, m.groups()):
                    sec = section_id(act, num) if act else f"s.{num.upper()} (Act not named)"
                    if act and sec not in known or not act and not any(k.endswith(f" s.{num.upper()}") for k in known):
                        continue  # keep the graph to sections the extracts set out
                    if sec in done:
                        continue
                    done.add(sec)
                    g.add_node(sec, kind="law_section" if act else "unclear_section", title=sec)
                    link(d["document_id"], sec, "mentions", p, m.start(), m.end())

    for target in records:  # judgment -> judgment
        if target["document_type"] == "statutory_extract":
            continue
        full, short = _citation_patterns(target["title"])
        if not full:
            continue
        for d in records:
            if d["case_family_id"] == target["case_family_id"] or d["document_type"] == "statutory_extract":
                continue
            if target["decision_date"] and d["decision_date"] and target["decision_date"] >= d["decision_date"]:
                continue  # a judgment cannot cite a later one
            named = False
            for p in by_doc.get(d["document_id"], []):
                m = full.search(p.text) or (short.search(p.text) if named else None)
                if m:
                    named = True
                    link(d["document_id"], target["document_id"], "cites", p, m.start(), m.end())
    return g


def save(g, path, extra: dict):
    data = {**extra, "nodes": [{"id": n, **a} for n, a in g.nodes(data=True)],
            "edges": [{"from": a, "to": b, **d} for a, b, d in g.edges(data=True)]}
    json.dump(data, open(path, "w"), indent=2, ensure_ascii=False)


def load(path) -> tuple[nx.MultiDiGraph, dict]:
    data = json.load(open(path, encoding="utf-8"))
    g = nx.MultiDiGraph()
    for n in data["nodes"]:
        g.add_node(n["id"], **{k: v for k, v in n.items() if k != "id"})
    for e in data["edges"]:
        g.add_edge(e["from"], e["to"], **{k: v for k, v in e.items() if k not in ("from", "to")})
    return g, data


def _edges(g, a, b):
    return list(g.get_edge_data(a, b).values()) if g.has_edge(a, b) else []


def expand(g, question: str, base_docs: list[str], allowed: set, passages_by_id: dict, coverage) -> list[dict]:
    """Passages reached through links, best first, each with the path that led to it.

    Starts from law sections named in the question, and from the top search results that are
    in the graph. `allowed` is the search filter's document set, so links never bypass it.
    `coverage(text)` scores how much of the question a passage covers."""
    known = [n for n, k in g.nodes(data="kind") if k == "law_section"]
    starts = []
    for m in _SECTION.finditer(question):
        for num in filter(None, m.groups()):
            hits = [n for n in known if n.endswith(f" s.{num.upper()}")]
            named = [n for n in hits if re.search(_ACT[n.rsplit(" s.", 1)[0]], question)]
            use = named or (hits if len(hits) == 1 else [])  # an unclear section is not guessed
            starts += [(n, ["question", n], []) for n in use]
    for doc in base_docs:
        if doc in g:
            counts = {n: len(_edges(g, doc, n)) for n in g.successors(doc) if g.nodes[n]["kind"] == "law_section"}
            for n in sorted(counts, key=lambda x: -counts[x])[:2]:
                if coverage(n) or counts[n] >= 2:
                    starts.append((n, [doc, n], [_edges(g, doc, n)[0]]))
    found = {}

    def add(edge, path, support):
        if edge["document_id"] not in allowed:
            return
        cov = coverage(passages_by_id[edge["passage_id"]].text)
        score = cov / len(path)
        if cov and score > found.get(edge["passage_id"], {"score": 0})["score"]:
            found[edge["passage_id"]] = {"passage_id": edge["passage_id"], "score": score, "path": path,
                                         "support": [{k: s[k] for k in ("relation", "passage_id", "document_id",
                                                                        "start", "end", "text")} for s in support]}

    for sec, path, support in starts:
        for act in g.successors(sec):
            for e in _edges(g, sec, act):
                add(e, path + [act], support + [e])
        for j in g.predecessors(sec):
            for e in _edges(g, j, sec):
                add(e, path + ([j] if j != path[0] else []), support + [e])
    for doc in base_docs:
        if doc in g:
            for j in g.successors(doc):
                if g.nodes[j]["kind"] == "judgment":
                    cite = _edges(g, doc, j)[0]
                    for sec in g.successors(j):
                        if g.nodes[sec]["kind"] == "law_section":
                            for e in _edges(g, j, sec):
                                add(e, [doc, j, sec], [cite, e])
    return sorted(found.values(), key=lambda x: -x["score"])[:MAX_ADDED]


def combine(base: list[int], added: list[int], k: int = 60) -> list[int]:
    """Reciprocal rank fusion of the usual results and the graph's passages. Ties keep the usual result first."""
    score = {}
    for lst in (base, added):
        for r, i in enumerate(lst, 1):
            score[i] = score.get(i, 0) + 1 / (k + r)
    pos = {i: n for n, i in enumerate(dict.fromkeys(base + added))}
    return sorted(score, key=lambda i: (-score[i], pos[i]))
