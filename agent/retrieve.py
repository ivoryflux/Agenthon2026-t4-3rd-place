# SPDX-License-Identifier: MIT
"""Evidence for the model: passages from the documents an entity may cite, within a character budget.

Small documents go in whole. A large one (an SEC filing runs to 1,000,000 characters on one line)
is cut into ~1,500-character passages on sentence boundaries and ranked with BM25 against a query
made of the task prompt, the target, the label definitions and the entity's own row; the best
passages are kept in document order. Standard library only; the text given to the model is
whitespace-normalised (no-break spaces folded), which is fine because claims are built elsewhere.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .unit import Doc, Unit

CHUNK_CHARS = 1500
WHOLE_DOC_CHARS = 6000  # a document this short is given whole
_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it its of on or that the this to was were will
    with which each your their its into than then also any all may per not no do does using only use
    provide give predict prediction support claim claims citations citation corpus frozen evidence
    passage passages cutoff document documents""".split()
)


def normalise(text: str) -> str:
    return _WS.sub(" ", text.replace(" ", " ")).strip()


def terms(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Passage:
    doc_id: str
    order: int
    text: str


def chunks(doc: Doc) -> list[Passage]:
    text = normalise(doc.text)
    out, start, order = [], 0, 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):
            cut = text.rfind(". ", start + CHUNK_CHARS // 2, end)
            end = cut + 1 if cut > 0 else end
        out.append(Passage(doc.doc_id, order, text[start:end].strip()))
        start, order = end, order + 1
    return out


def bm25_rank(passages: list[Passage], query: list[str], k1: float = 1.4, b: float = 0.75) -> list[Passage]:
    if not passages:
        return []
    docs = [Counter(terms(p.text)) for p in passages]
    n = len(docs)
    avg = sum(sum(d.values()) for d in docs) / n or 1.0
    df = Counter(t for d in docs for t in d)
    qset = Counter(query)
    scores = []
    for p, d in zip(passages, docs):
        length = sum(d.values()) or 1
        s = 0.0
        for t, qf in qset.items():
            f = d.get(t)
            if not f:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg)) * (1 + math.log(qf))
        scores.append(s)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    return [passages[i] for i in order]


#: generic words for "what happened and what is expected" in filings and releases
OUTCOME_TERMS = "results compared increase decrease outlook guidance expect expected quarter".split()


def entity_query(unit: Unit, row: dict) -> list[str]:
    """Query terms with repeats as weights: the target's own words x3, the label definitions x2,
    the prompt, the entity's name x2 and row values once."""
    target = unit.task.get("target") or {}
    q = terms(unit.target_name.replace("_", " ")) * 3
    q += terms(" ".join(str(v) for v in (target.get("label_assertions") or {}).values())) * 2
    q += terms(unit.prompt)
    q += terms(str(row.get("name", ""))) * 2
    q += terms(" ".join(str(v) for k, v in row.items() if k not in ("corpus_ref", "name")))
    q += OUTCOME_TERMS
    return q


def select(docs: list[Doc], query: list[str], budget: int) -> list[tuple[Doc, str]]:
    """(doc, excerpt) pairs within `budget` characters, newest documents first."""
    if budget <= 0 or not docs:
        return []
    out: list[tuple[Doc, str]] = []
    small = [d for d in docs if len(d.text) <= WHOLE_DOC_CHARS]
    large = [d for d in docs if len(d.text) > WHOLE_DOC_CHARS]
    used = 0
    for d in sorted(small, key=lambda d: (d.doc_date, d.doc_id), reverse=True):
        text = normalise(d.text)
        if used + len(text) > budget:
            continue
        out.append((d, text))
        used += len(text)
    if large and used < budget:
        ranked = bm25_rank([p for d in large for p in chunks(d)], query)
        keep: dict[str, list[Passage]] = {}
        for p in ranked:
            if used + len(p.text) > budget:
                continue
            keep.setdefault(p.doc_id, []).append(p)
            used += len(p.text)
            if used >= budget * 0.97:
                break
        by_id = {d.doc_id: d for d in large}
        for doc_id in sorted(keep, key=lambda i: (by_id[i].doc_date, i), reverse=True):
            parts = sorted(keep[doc_id], key=lambda p: p.order)
            out.append((by_id[doc_id], " [...] ".join(p.text for p in parts)))
    return out
