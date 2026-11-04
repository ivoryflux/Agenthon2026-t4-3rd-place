# SPDX-License-Identifier: MIT
"""Claims that cannot be false under scorer 5.2.2.

A claim earns nothing (evidence earns credit only through `submitted_reasons`), but every entity
must carry at least one, and a false one costs a share of the unit. So the safe claim is a
word-for-word quote of a span it cites: it passes the figure check whole and is never put to the
NLI judge. It must also cite a document bound to its entity (or shared, or its own task-table
row), stay inside the document, cite at most 8,000 characters, be under 400 judge tokens, and not
be content-free. `verbatim_claim` builds exactly that; `task_row_claim` quotes the entity's own row
of the task table, which is entity-bound by construction and always present.
"""

from __future__ import annotations

import re
import unicodedata

from .unit import TASK_DOC_ID, Unit

#: Characters per claim. 400 judge tokens is the scorer's cap; DeBERTa-v3's tokenizer needs at most
#: about one token per ASCII character on numeric/JSON text, so 300 ASCII characters stays well under.
MAX_CLAIM_CHARS = 300
SPAN_CAP = 8000
_WS = re.compile(r"\s+")

FUNCTION_WORDS = frozenset(
    """a an the and or of for to in on at by with from as is are was were be been being this that
    these those it its it's their there here which who what when where while so such not no nor but
    if into over only also very can could would should will may might must has have had do does did
    done any all some each""".split()
)
META_WORDS = frozenset(
    """pre-cutoff cutoff evidence selected submitted prediction predictions cited citing cite
    document documents relevant passage passages available context contextual only model inference
    establish establishes placeholder forecast forecasts quote quotes grounded model-entailed
    top-retrieved retrieved nearest source sources contains wording fallback excerpt used support
    supports supporting claim claims""".split()
)


def contentful(text: str) -> bool:
    """Conservative: a digit, or a word that is neither a function nor an evidence/meta word."""
    if re.search(r"\d", text):
        return True
    words = [w.strip("-'") for w in re.findall(r"[a-z][a-z\-']*", text.lower())]
    return any(w and w not in FUNCTION_WORDS and w not in META_WORDS for w in words)


def safe_piece(text: str, start: int, end: int, max_chars: int = MAX_CLAIM_CHARS) -> tuple[int, int] | None:
    """Shrink [start, end) to a quotable piece: at most `max_chars`, ASCII, cut at a separator,
    no surrounding whitespace. Returns the new [start, end) or None."""
    end = min(end, start + max_chars)
    piece = text[start:end]
    bad = re.search(r"[^\x20-\x7e]", piece)  # non-ASCII or control: keep the tokenizer count small
    if bad:
        end = start + bad.start()
        piece = text[start:end]
    if end < len(text) and len(piece) >= max_chars // 3:
        cut = max(piece.rfind(", "), piece.rfind(". "), piece.rfind("; "))
        if cut > len(piece) // 3:
            end = start + cut + 1
            piece = text[start:end]
    lead = len(piece) - len(piece.lstrip())
    trail = len(piece) - len(piece.rstrip())
    start, end = start + lead, end - trail
    if end <= start:
        return None
    return start, end


def verbatim_claim(doc_id: str, text: str, start: int, end: int) -> dict | None:
    """A claim that quotes text[start:end] exactly, or None when no safe piece exists."""
    piece_range = safe_piece(text, start, end)
    if piece_range is None:
        return None
    s, e = piece_range
    quote = text[s:e]
    if unicodedata.normalize("NFC", quote) != quote or not contentful(quote) or e - s > SPAN_CAP:
        return None
    return {"doc_id": doc_id, "span_start": s, "span_end": e, "claim": quote}


def task_row_claim(unit: Unit, entity_id: str) -> dict | None:
    if entity_id not in unit.row_ranges:
        return None
    start, end = unit.row_ranges[entity_id]
    return verbatim_claim(TASK_DOC_ID, unit.table_text, start, end)


def is_verbatim(claim_text: str, span: str) -> bool:
    claim = _WS.sub(" ", unicodedata.normalize("NFC", claim_text)).strip()
    return bool(claim) and claim in _WS.sub(" ", span)
