"""Glossary candidates, merging rules, and the durable series glossary.

The automatic pass is deliberately boring and local: it proposes *candidates*
from repetition, not translations. A provider fills in targets; a person
approves them. Nothing here calls a network.

Where candidates come from
    - Latin-script capitalised runs repeated in at least two cues
      ("North Gate", "Mirelle");
    - CJK tokens of two or more characters repeated in at least two cues,
      tokenised with jieba3 (already a dependency of the OCR QA pass);
    - quoted spans in either script ("「北门」", "“the Oath”").
    A candidate keeps the cue ids it appears in, so the UI can show evidence
    and a later glossary edit can name the cues it affects.

Precedence when merging
    A user's `locked` term always wins, then an `approved` one (including the
    durable series glossary), then a provider suggestion, then a bare
    candidate. A `rejected` term is remembered -- so the same nonsense is not
    proposed every week -- but is never sent in a prompt.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass

from core.agent.model import (
    TERM_APPROVED,
    TERM_LOCKED,
    TERM_REJECTED,
    TERM_SUGGESTED,
    Cue,
    Term,
)
from core.runtime.paths import data_dir

MAX_CANDIDATES = 240
SERIES_DIRNAME = "agent"
GLOSSARY_DIRNAME = "glossaries"

LATIN_RUN_RE = re.compile(r"[A-Z][A-Za-z0-9'’-]*(?:\s+(?:of|the|and|de|van|von)?\s*[A-Z][A-Za-z0-9'’-]*)*")
HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
QUOTED_RE = re.compile(r"[「『“\"]([^」』”\"]{1,24})[」』”\"]")

ZH_STOPWORDS = frozenset("""
的 了 是 在 我 你 他 她 它 我们 你们 他们 她们 这 那 这个 那个 什么 怎么 为 把 被 和 与 也 就 都 又
很 太 不 没 没有 有 要 会 能 可以 说 看 想 去 来 上 下 里面 前面 后面 时候 一个 一些 自己 大家 因为 所以
但是 如果 已经 还是 只是 现在 这样 那样 知道 觉得 应该 不要 不是 就是 可能 真的 这里 那里 出来 起来
""".split())
EN_STOPWORDS = frozenset("""
The A An And But Or If Then This That These Those I You He She It We They Me Him Her Us Them My Your His
Her Its Our Their Is Are Was Were Be Been Being Do Does Did Have Has Had Will Would Can Could Should May
Might Must Not No Yes Oh Ah Um Uh Hey Hi Hello Thanks Thank Please Okay OK Mr Mrs Ms Dr Sir Ma'am
""".split())
_SPECIAL_ALLOWED = frozenset({"God", "Lord", "King", "Queen", "Sir", "Madam"})

_TOKENIZER = None
_TOKENIZER_TRIED = False


def _tokenizer():
    """A jieba3 tokenizer, or None. Import/construct lazily: it costs time and
    is not needed for a Latin-only export or for the UI to open."""
    global _TOKENIZER, _TOKENIZER_TRIED
    if _TOKENIZER_TRIED:
        return _TOKENIZER
    _TOKENIZER_TRIED = True
    try:
        import jieba3                                  # noqa: PLC0415 - lazy on purpose

        _TOKENIZER = jieba3.jieba3()
    except Exception:                                  # noqa: BLE001 - optional
        _TOKENIZER = None
    return _TOKENIZER


def _han_tokens(text: str) -> list[str]:
    tokenizer = _tokenizer()
    if tokenizer is None:
        return []
    try:
        return [token for token in tokenizer.cut_text(text) if isinstance(token, str)]
    except Exception:                                  # noqa: BLE001
        return []


def latin_terms(text: str) -> list[str]:
    found: list[str] = []
    for match in LATIN_RUN_RE.finditer(text):
        phrase = " ".join(match.group(0).split())
        if not phrase:
            continue
        words = phrase.split()
        if len(words) == 1 and (words[0] in EN_STOPWORDS or len(words[0]) < 2):
            continue
        if len(words) > 4:
            continue
        if all(word in EN_STOPWORDS for word in words):
            continue
        found.append(phrase)
    return found


def cjk_terms(text: str) -> list[str]:
    found: list[str] = []
    for token in _han_tokens(text):
        if len(token) < 2 or token in ZH_STOPWORDS:
            continue
        if not HAN_RE.search(token):
            continue
        if token.isdigit():
            continue
        found.append(token)
    return found


def build_candidates(cues: list[Cue], *, limit: int = MAX_CANDIDATES) -> list[Term]:
    """Repeated names/phrases from the cue texts, best-supported first."""
    appearances: dict[str, set[str]] = {}
    kinds: dict[str, str] = {}
    for cue in cues:
        text = cue.source_text or cue.text
        seen: set[str] = set()
        for term in latin_terms(text) + cjk_terms(text):
            if term in seen:
                continue
            seen.add(term)
            appearances.setdefault(term, set()).add(cue.id)
            kinds.setdefault(term, "term")
        for quoted in QUOTED_RE.findall(text):
            quoted = quoted.strip()
            if 1 <= len(quoted) <= 24 and quoted not in seen:
                seen.add(quoted)
                appearances.setdefault(quoted, set()).add(cue.id)
                kinds.setdefault(quoted, "title")
    terms: list[Term] = []
    for term, cue_ids in appearances.items():
        if len(cue_ids) < 2:
            continue
        # A one-word capitalised token that is not repeated much is usually a
        # sentence start, not a name; require support or a multi-word phrase.
        if len(term.split()) == 1 and len(term) < 3 and len(cue_ids) < 3:
            continue
        terms.append(Term(source=term, kind=kinds.get(term, "term"), count=len(cue_ids),
                          cue_ids=tuple(sorted(cue_ids)), status=TERM_SUGGESTED))
    terms.sort(key=lambda term: (-term.count, -len(term.source), term.source.casefold()))
    return terms[:limit]


def term_precedence(term: Term) -> int:
    if term.status == TERM_LOCKED:
        return 4
    if term.origin in ("user", "series"):
        return 3
    if term.status == TERM_APPROVED:
        return 2
    if term.status == TERM_REJECTED:
        return -1
    return 1


def merge_glossary(*groups: list[Term]) -> list[Term]:
    """One list, one entry per source term, highest precedence wins.

    Rejected entries survive (as rejected) so the UI can show and undo them;
    `prompt_terms` is what filters them out for a request.
    """
    merged: dict[str, Term] = {}
    for terms in groups:
        for term in terms:
            key = term.source
            current = merged.get(key)
            if current is None or term_precedence(term) > term_precedence(current):
                merged[key] = term
            elif current is not None and term.count > current.count and not current.target:
                merged[key] = Term(source=current.source, target=term.target, kind=term.kind,
                                   status=current.status, count=term.count,
                                   cue_ids=tuple(sorted(set(current.cue_ids) | set(term.cue_ids))),
                                   note=current.note or term.note, origin=current.origin)
    return sorted(merged.values(), key=lambda term: (-term.count, term.source.casefold()))


def prompt_terms(terms: list[Term], limit: int = 160) -> list[Term]:
    """The terms a request may use: approved/locked with a target, best first."""
    usable = [term for term in terms
              if term.status in (TERM_APPROVED, TERM_LOCKED) and term.target.strip()]
    return sorted(usable, key=lambda term: (-term.count, term.source.casefold()))[:limit]


def apply_provider_terms(working: list[Term], provided: list[Term],
                         requested: list[str] | None = None) -> list[Term]:
    """Fold a provider's glossary suggestions into `working`.

    A provider may fill a target for a candidate, or refine its kind. It may
    not replace a user target, resurrect a rejected term, or invent a term
    that was never a candidate unless the prompt listed it. `requested` is the
    set of source terms the prompt asked about.
    """
    known = set(requested) if requested is not None else {term.source for term in working}
    by_source = {term.source: term for term in working}
    for offered in provided:
        if offered.source not in known:
            continue
        current = by_source.get(offered.source)
        if current is None:
            working.append(Term(source=offered.source, target=offered.target.strip(),
                                kind=offered.kind, status=TERM_SUGGESTED,
                                count=offered.count, note=offered.note, origin="agent"))
            continue
        if current.status in (TERM_LOCKED, TERM_REJECTED) or current.origin == "user":
            continue
        if current.origin == "series" and current.status == TERM_APPROVED:
            continue
        if offered.target.strip():
            current.target = offered.target.strip()
        if offered.kind in ("name", "place", "title", "term"):
            current.kind = offered.kind
        if offered.note:
            current.note = offered.note
        if current.status == TERM_SUGGESTED:
            current.count = max(current.count, offered.count)
    return sort_terms(working)


def sort_terms(terms: list[Term]) -> list[Term]:
    return sorted(terms, key=lambda term: (-term_precedence(term), -term.count, term.source.casefold()))


# --------------------------------------------------------------------------
# Durable, series-scoped glossary
# --------------------------------------------------------------------------

def series_id(project_dir: str) -> str:
    """A stable, filesystem-safe name for a series: the folder's own name.

    Explicit on the UI ("Series glossary: <name>") rather than inferred from
    filenames -- the user can see what a saved term belongs to.
    """
    base = os.path.basename(os.path.normpath(project_dir)) or "series"
    safe = re.sub(r"[^0-9A-Za-z._ -]+", "_", base).strip(" ._") or "series"
    return safe[:80]


def series_glossary_path(project_dir: str, data: str | None = None) -> str:
    root = data_dir() if data is None else data
    return os.path.join(str(root), SERIES_DIRNAME, GLOSSARY_DIRNAME, f"{series_id(project_dir)}.json")


def load_series_glossary(path: str) -> list[Term]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return []
    rows = data.get("terms") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return []
    terms: list[Term] = []
    for row in rows:
        term = Term.from_dict(row)
        if term is not None and term.source:
            term.origin = "series"
            if term.status not in (TERM_APPROVED, TERM_LOCKED, TERM_REJECTED):
                term.status = TERM_APPROVED
            terms.append(term)
    return sort_terms(terms)


def save_series_glossary(path: str, terms: list[Term]) -> None:
    """Atomically write the durable terms. Only meaningful statuses are kept."""
    keep = [term for term in terms if term.status in (TERM_APPROVED, TERM_LOCKED, TERM_REJECTED)]
    payload = {"version": 1, "series": os.path.splitext(os.path.basename(path))[0],
               "terms": [term.to_dict() for term in sort_terms(keep)]}
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=".glossary-", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=1)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise