"""Short answers built only from source sentences, each linked to its exact text.

No language model writes anything. The answer is 3 to 5 sentences picked from the
ranked passages by how much of the question they cover (weighted by how rare each word
is), at most two per passage. When the sources cover too little of the question, the
answer says so instead.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .textutil import flat, sentences, terms

MAX_SENTENCES = 5
PASSAGES_READ = 8
QUERY_TERMS = 14      # a long petition question keeps only its most telling words
MIN_COVERAGE = 0.60   # share of the question the best passage must cover (scripts/calibrate_answer.py)
MIN_COVERAGE_LONG = 0.40   # a petition's question is a paragraph, which no single passage repeats in full

# words that ask for something rather than say what it is about
_ASKING = set(terms("supplied uploaded extract describe discuss find relevant material judgment petition petitioner "
                    "respondent explain document passage source including regarding"))
_HEADING = re.compile(r"^\s*(?:HEADNOTE|ACT|CITATION|CITATOR INFO|BENCH|PETITIONER|RESPONDENT)\s*:")

# words that signal a sentence cutting against, or helping, a further claim after settlement
LIMITS = re.compile(r"\b(barred|not entitled|no (?:subsequent|further) claim|cannot (?:claim|be (?:any|allowed|reopened|"
                    r"referred))|binding and valid|accord and satisfaction|not maintainable|free choice|no (?:threat|"
                    r"coercion)|voluntarily|estopped|extinguish\w*|discharged? (?:of|by) (?:the )?contract|"
                    r"will not refer|no outstanding claims?|finally discharged)\b", re.I)
SUPPORTS = re.compile(r"\b(not (?:be )?an absolute bar|not (?:a )?bar|cannot reject|entitled to (?:further|claim|receive|"
                      r"raise)|coercion|duress|undue influence|under protest|economic pressure|genuine claims?|"
                      r"financial compulsion|not voluntar\w+|claim subsists|is (?:a matter which is )?arbitrable)\b", re.I)
CONTRAST = re.compile(r"\b(however|unless|except|provided that|subject to|notwithstanding|but|only (?:if|when|where)|"
                      r"not exceeding|does not|cannot|not entitled)\b", re.I)
ARGUMENT = re.compile(r"\b(contended|submitted|submission|argued|urged|learned (?:senior )?counsel|contention|"
                      r"it was (?:also )?(?:stated|pleaded)|(?:petitioner|appellant|respondent|plaintiff|defendant)s? "
                      r"(?:claims?|alleges?|says|pleads?))\b", re.I)


@dataclass
class Cited:
    text: str            # display form
    start: int           # offsets in the source text
    end: int
    source: object       # the search Result or page this sentence came from
    coverage: float
    stance: str          # "helps the claim", "limits the claim", "qualifies" or ""
    is_argument: bool    # a party's argument rather than the court's own words


@dataclass
class Answer:
    sentences: list = field(default_factory=list)
    sufficient: bool = False
    coverage: float = 0.0
    note: str = ""


class Answerer:
    def __init__(self, passages):
        df = Counter()
        for p in passages:
            df.update(set(terms(p.text)))
        self.df, self.n = df, len(passages)

    def idf(self, t: str) -> float:
        return math.log(1 + (self.n + 0.5) / (self.df.get(t, 0) + 0.5))

    def question_terms(self, question: str) -> dict:
        tf = Counter(t for t in terms(question) if t not in _ASKING)
        if len(tf) > QUERY_TERMS:  # a petition: party names and other words foreign to the library are not issues
            tf = Counter({t: n for t, n in tf.items() if self.df.get(t, 0) >= 5})
        # weigh by rarity; in a short question, words the library has never seen still count, so an
        # off-topic question scores low
        ranked = sorted(tf, key=lambda t: -(self.idf(t) * (1 + math.log(tf[t]))))[:QUERY_TERMS]
        return {t: self.idf(t) for t in ranked}

    def coverage(self, qt: dict, text: str) -> float:
        have = set(terms(text))
        return sum(w for t, w in qt.items() if t in have) / (sum(qt.values()) or 1)

    def answer(self, question: str, results: list, client_claim: bool = False) -> Answer:
        """`results` are search results in ranked order. With client_claim, sentences are marked
        as helping or limiting a further payment claim, and one limiting sentence is always sought."""
        qt = self.question_terms(question)
        if not qt or not results:
            return Answer(note="No passage matched this question under the current filters.")
        read = results[:PASSAGES_READ]
        needed = MIN_COVERAGE_LONG if len(set(terms(question)) - _ASKING) > QUERY_TERMS else MIN_COVERAGE
        best_passage = max(self.coverage(qt, r.passage.text) for r in read)
        cands = []
        for r in read:
            for s, e in sentences(r.passage.text):
                raw = r.passage.text[s:e]
                words = len(raw.split())
                if not 8 <= words <= 110 or _HEADING.match(raw):
                    continue
                cov = self.coverage(qt, raw)
                if not cov:
                    continue
                arg = bool(ARGUMENT.search(raw))
                score = cov / (1 + 0.08 * (r.rank - 1)) * (0.6 if arg else 1) * (0.8 if words > 70 else 1)
                cands.append((score, Cited(flat(raw), r.passage.start + s, r.passage.start + e, r, cov,
                                           self._stance(raw, client_claim), arg)))
        cands.sort(key=lambda c: -c[0])
        if best_passage < needed or not cands:
            return Answer([c for _, c in cands[:2]], False, best_passage,
                          "The supplied sources do not cover enough of this question to answer it. "
                          "The closest sentences are shown for reference only.")
        picked = self._pick(cands)
        if client_claim and not any(c.stance == "limits the claim" for c in picked):
            limiting = next((c for s, c in cands if c.stance == "limits the claim"), None)
            if limiting:
                picked = picked[:MAX_SENTENCES - 1] + [limiting]
        note = ""
        if client_claim and not any(c.stance == "limits the claim" for c in picked):
            note = "No sentence limiting the claim was found in these passages. That does not mean none exists."
        return Answer(picked, True, best_passage, note)

    @staticmethod
    def _stance(text: str, client_claim: bool) -> str:
        if not client_claim:
            return "qualifies" if CONTRAST.search(text) else ""
        lim, sup = len(LIMITS.findall(text)), len(SUPPORTS.findall(text))
        return "limits the claim" if lim > sup else "helps the claim" if sup else ""

    @staticmethod
    def _pick(cands) -> list:
        picked, per, seen = [], Counter(), []
        floor = cands[0][0] * 0.35
        for score, c in cands:
            pid, words = c.source.passage.passage_id, set(terms(c.text))
            if per[pid] == 2 or any(len(words & w) > 0.6 * min(len(words), len(w)) for w in seen):
                continue
            if score < floor and len(picked) >= 3:
                break
            picked.append(c); per[pid] += 1; seen.append(words)
            if len(picked) == MAX_SENTENCES:
                break
        return picked


# ---------------------------------------------------------------- questions about the client's own files

@dataclass
class FileSentence:
    text: str            # the source sentence, or a plain "not stated" line
    start: int
    end: int
    document_id: str
    version_id: str
    page: int | None     # None when the document says nothing, so there is no sentence to open
    values: list = field(default_factory=list)   # what was asked for, e.g. ("Payment date", "7 April 2026")


@dataclass
class FileAnswer:
    sentences: list = field(default_factory=list)
    note: str = ""


# a reference number such as INV-2026-017, PO-2026-17 or INV2026017
_REF = re.compile(r"\b(?!INR|RS)[A-Z]+(?:[-/][A-Z0-9]+)*[-/]?\d+(?:[-/][A-Z0-9]+)*\b", re.I)
_INVOICE_NO = re.compile(r"\binvoice\s+(?:no\.?|number|#)?\s*#?(\d+)\b(?![,.]\d)", re.I)
_TOTAL = re.compile(r"\b(total|invoice (?:amount|value)|(?:amount|value) of (?:the |this )?invoice)\b", re.I)
_ASK_AMOUNT = re.compile(r"\b(amounts?|how much|sum|total|value)\b", re.I)
_ASK_DATE = re.compile(r"\b(dates?|dated|when|what day|which day)\b", re.I)
_ASK_STATUS = re.compile(r"\bstatus\b|\b(?:fully|partly|partially|completely) paid\b|^\s*(?:is|was|has|have|were|did)\b"
                         r".*\b(?:paid|pay|settled)\b", re.I)
_ASK_PAID = re.compile(r"\b(paid|pay|pays|payments?|receiv\w+|receipt)\b", re.I)
_ASK_UNPAID = re.compile(r"\b(unpaid|outstanding|remain\w*|balance|owed|owes?|still due|not (?:been )?paid)\b", re.I)
_ASK_DUE = re.compile(r"\b(due|deadline)\b", re.I)
_ASK_REASON = re.compile(r"^\s*(?:why|who|whom|whose)\b", re.I)
_ASK_ISSUED = re.compile(r"\b(issued|raised|invoice date|date of (?:the |this )?invoice)\b", re.I)
_SPEAKERS = [("petitioner", re.compile(r"\bpetition(?:er)?\b", re.I)),
             ("respondent", re.compile(r"\b(?:repl(?:y|ies)|respon(?:se|dent))\b", re.I)),
             ("client note", re.compile(r"\bnote\b", re.I))]
_PRIVATE = re.compile(r"internal matter reference|private reference|synthetic assessment", re.I)
# words that shape a payment question but name no other subject
_FRAME = set(terms("document documents file files client state stated say says tell give show mention according record "
                   "invoice amount date dated payment paid pay receive received receipt much many sum total value day due "
                   "deadline issued raised unpaid outstanding remain remaining balance owed owe still full fully partly "
                   "partially completely status settled number petition petitioner reply response respondent note"))


def _same_ref(asked: str, found: str) -> bool:
    if asked.isdigit():  # "invoice 18" matches a reference whose last part is 18 or 018
        last = re.split(r"[-/]", found)[-1]
        return last.isdigit() and int(last) == int(asked)
    return re.sub(r"\W", "", asked).lower() == re.sub(r"\W", "", found).lower()


def _kind(ref: str) -> str:
    return re.match(r"[A-Za-z]*", ref).group(0).lower()


def _about(sents: list, asked: list) -> list:
    """The sentences that concern the asked references. A sentence naming no reference belongs to the
    last one named, so a file about two invoices is split between them."""
    refs = [_REF.findall(s.sentence) for s in sents]
    kinds = {_kind(r) for row in refs for r in row if any(_same_ref(a, r) for a in asked)}
    out, keep = [], True
    for s, row in zip(sents, refs):
        named = [r for r in row if _kind(r) in kinds]
        if named:
            keep = any(_same_ref(a, r) for a in asked for r in named)
        if keep:
            out.append(s)
    return out


def _near(text: str, word: re.Pattern, values: list, after: bool = False):
    """The amount or date closest to a word in one sentence. With after, only values that follow it."""
    m = word.search(text)
    left = [v for v in values if m and (not after or v[1] > m.start())]
    return min(left, key=lambda v: abs(v[1] - m.start()))[0] if left else None


def _fields(sents: list, wanted: list) -> list:
    """(label, shown value or None, the sentence behind it) for each wanted field of one document."""
    from . import payments as pay
    read = pay.read_sentences(sents)
    out = []
    for key in wanted:
        if key in ("status", "amount", "date"):
            f = read[key]
            label = {"status": "Payment status", "amount": "Amount paid", "date": "Payment date"}[key]
            out.append((label, None if f.missing else f.display, f.evidence))
            continue
        label, word, dated = {"total": ("Invoice amount", re.compile(r"\binvoice\b", re.I), False),
                              "unpaid": ("Amount unpaid", pay.UNPAID, False),
                              "due": ("Payment due date", re.compile(r"\bdue\b", re.I), True),
                              "issued": ("Invoice date", re.compile(r"\b(?:issued|raised|dated)\b", re.I), True)}[key]
        hit = (label, None, None)
        for s in sents:
            t = s.sentence
            if key == "total" and (pay.PAID.search(t) or pay.UNPAID.search(t)):
                continue
            if key == "issued" and not re.search(r"\binvoice\b", t, re.I):
                continue
            value = _near(t, word, pay.dates(t) if dated else pay.money_values(t), after=key != "unpaid")
            if value is not None:
                hit = (label, pay.show_date(value) if dated else pay.show_money(value), s)
                break
        out.append(hit)
    return out


def _wanted(question: str, other_subject: bool) -> list:
    """Which payment fields the question asks for. Empty when it is about something else."""
    amount, date = _ASK_AMOUNT.search(question), _ASK_DATE.search(question)
    unpaid, due, issued = (p.search(question) for p in (_ASK_UNPAID, _ASK_DUE, _ASK_ISSUED))
    paid = _ASK_PAID.search(question)
    if _ASK_REASON.search(question):
        return []
    if amount and due and not date:   # "what amount is due?" asks what is still owed
        unpaid, due = due, None
    if other_subject and not ((amount or date) and (paid or unpaid or due or issued or _TOTAL.search(question))
                              or _ASK_STATUS.search(question)):
        return []
    out = []
    if unpaid:
        out.append("unpaid")
    elif _ASK_STATUS.search(question):
        out.append("status")
    if amount and not unpaid:
        if _TOTAL.search(question):
            out.append("total")
        elif paid and not date:
            out.append("amount")
        else:
            out += ["total", "amount"]
    if date:
        out += [k for k, m in (("due", due), ("issued", issued)) if m] or ["date"]
    elif due and not unpaid:
        out.append("due")
    if not out and not other_subject and not paid:
        out = ["total", "amount", "date", "unpaid"]   # "what do the files say about INV-...?"
    return out or (["status", "amount", "date"] if paid and not other_subject else [])


def ask_client_files(access, question: str, k: int = 4) -> FileAnswer:
    """Answer a question from the selected client's current documents.

    A reference number in the question limits the answer to files that mention it; a number in no file
    gets no answer. Payment questions return the value asked for from each file, or "not stated". Other
    questions return the sentences that share enough of their words. Reads only through `access`, so
    another client's files are never opened."""
    from . import payments as pay
    files = []
    for d in access.documents():
        if d["matter_id"] is None:
            continue
        sents = pay.document_sentences(access, d["document_id"])
        if sents:
            files.append(sents)
    asked = list(dict.fromkeys(_REF.findall(question) + _INVOICE_NO.findall(question)))
    # the file's own internal reference line is shown only when that reference is asked for
    files = [[s for s in sents if not _PRIVATE.search(s.sentence)
              or any(_same_ref(a, r) for a in asked for r in _REF.findall(s.sentence))] for sents in files]
    note = ""
    if asked:
        everything = {r for sents in files for s in sents for r in _REF.findall(s.sentence)}
        unknown = [a for a in asked if not any(_same_ref(a, r) for r in everything)]
        if unknown:
            note = (f"{' and '.join(f'Invoice {a}' if a.isdigit() else a for a in unknown)} "
                    f"{'is' if len(unknown) == 1 else 'are'} not mentioned in this client's current files.")
        known = [a for a in asked if a not in unknown]
        if not known:
            return FileAnswer(note=note + " Check the number, or upload the document that mentions it.")
        files = [_about(sents, known) for sents in files
                 if any(_same_ref(a, r) for s in sents for r in _REF.findall(s.sentence) for a in known)]
    plain = _INVOICE_NO.sub(" invoice ", _REF.sub(" ", question))
    for speaker, word in _SPEAKERS:
        if word.search(plain) and any(sents[0].speaker == speaker for sents in files) \
                and not any(w.search(plain) for s, w in _SPEAKERS if s != speaker):
            files = [sents for sents in files if sents[0].speaker == speaker]
            break

    sums = {v for v, _, _ in pay.money_values(plain)}
    if sums:
        with_sum = [sents for sents in files if any(v in sums for s in sents for v, _, _ in pay.money_values(s.sentence))]
        if not with_sum:
            return FileAnswer(note=(note + f" No file of this client mentions {' or '.join(map(pay.show_money, sorted(sums)))}"
                                    + (" for that reference." if asked else ".")).strip())
        files, plain = with_sum, pay.MONEY.sub(" ", plain)

    subject = {w for w in terms(plain) if w not in _FRAME and not w.isdigit()}
    in_files = {w for sents in files for s in sents for w in terms(s.sentence)}
    wanted = _wanted(plain, bool(subject))
    out = []
    if wanted:
        for sents in files:
            by_sentence = {}
            for label, value, ev in _fields(sents, wanted):
                key = (ev.start, ev.page) if ev else None
                by_sentence.setdefault(key, (ev, []))[1].append((label, value or "not stated"))
            for ev, values in by_sentence.values():
                src = ev or sents[0]
                out.append(FileSentence(ev.sentence if ev else "This document does not say.", ev.start if ev else 0,
                                        ev.end if ev else 0, src.document_id, src.version_id, ev.page if ev else None, values))
        if not any(v != "not stated" for f in out for _, v in f.values):
            note = (note + " This client's files do not state that.").strip()
        return FileAnswer(out, note)

    words = subject or set(terms(plain)) - set(terms("document file state say invoice"))
    absent = sorted(words - in_files)
    scored = []
    for s in (s for sents in files for s in sents):
        hit = len(words & set(terms(s.sentence))) / (len(words) or 1)
        if hit >= 0.5:
            dated = bool(_ASK_DATE.search(plain)) and bool(pay.dates(s.sentence))
            scored.append((hit + 0.5 * dated, s))
    scored.sort(key=lambda x: -x[0])
    best = [s for score, s in scored if score >= 0.7 * scored[0][0]][:k]
    if not best:
        note = (note + " This client's files do not answer that.").strip()
    elif absent and not note:
        note = "These are the closest sentences. Some words of the question are not in this client's files."
    return FileAnswer([FileSentence(s.sentence, s.start, s.end, s.document_id, s.version_id, s.page) for s in best], note)
