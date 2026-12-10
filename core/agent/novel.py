"""The optional source novel: a local text file, chunked and searched offline.

Attaching a book and letting excerpts leave the machine are separate
decisions (`NovelRef.enabled`). This module only ever reads the local file;
whether a selected excerpt is put in a provider request is decided in
`prompt.py` from that explicit flag.

Encoding
    Chinese novels are often GB18030 rather than UTF-8. The reader tries
    UTF-8 (with BOM) first and falls back to GB18030, then to a lossy UTF-8
    read so a single bad byte cannot make the whole attachment useless --
    `NovelText.encoding` records which route was taken.

Retrieval
    No embeddings and no network: passages are scored by how many of the
    draft's own names/terms they contain (weighted by term length), ties
    broken by position, and only a bounded number of characters is returned.
    That keeps the evidence inspectable: the UI can show exactly which
    passages a run would send.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field

MAX_PASSAGE_CHARS = 700
MIN_PASSAGE_CHARS = 24
MAX_EXCERPTS = 6
MAX_EXCERPT_CHARS = 2400

_SENTENCE_END = re.compile(r"(?<=[。！？!?…；;])\s*")


class NovelError(ValueError):
    pass


@dataclass(frozen=True)
class Excerpt:
    id: str
    text: str
    score: float = 0.0
    terms: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "score": round(self.score, 3), "terms": list(self.terms)}


@dataclass
class NovelText:
    path: str
    digest: str
    text: str
    encoding: str = "utf-8"
    passages: list[str] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return len(self.text)

    def search(self, terms: list[str], *, limit: int = MAX_EXCERPTS,
               max_chars: int = MAX_EXCERPT_CHARS) -> list[Excerpt]:
        """The best passages for `terms`, in reading order, within a budget."""
        wanted = [term.strip() for term in terms if term and term.strip()]
        if not wanted or not self.passages:
            return []
        scored: list[tuple[float, int, tuple[str, ...]]] = []
        for index, passage in enumerate(self.passages):
            hits = tuple(sorted({term for term in wanted if term in passage}))
            if not hits:
                continue
            score = sum(len(term) for term in hits) + 0.25 * sum(passage.count(term) for term in hits)
            scored.append((score, index, hits))
        scored.sort(key=lambda row: (-row[0], row[1]))
        chosen: list[Excerpt] = []
        used = 0
        for score, index, hits in scored[:limit * 3]:
            text = self.passages[index]
            if used + len(text) > max_chars and chosen:
                continue
            if used + len(text) > max_chars:
                text = text[: max(0, max_chars - used)]
            if not text.strip():
                continue
            chosen.append(Excerpt(id=f"n{index:05d}", text=text, score=score, terms=hits))
            used += len(text)
            if len(chosen) >= limit or used >= max_chars:
                break
        return sorted(chosen, key=lambda excerpt: excerpt.id)


def _decode(data: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace"), "utf-8 (lossy)"


def split_passages(text: str) -> list[str]:
    """Paragraphs, then long paragraphs cut at sentence ends."""
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n"))
    passages: list[str] = []
    for block in blocks:
        current = " ".join(line.strip() for line in block.split("\n") if line.strip())
        if len(current) < MIN_PASSAGE_CHARS:
            continue
        while len(current) > MAX_PASSAGE_CHARS:
            cut = MAX_PASSAGE_CHARS
            matches = [match.end() for match in _SENTENCE_END.finditer(current[:MAX_PASSAGE_CHARS + 1])]
            if matches:
                cut = max(matches[-1], MIN_PASSAGE_CHARS)
            passages.append(current[:cut].strip())
            current = current[cut:].strip()
        if len(current) >= MIN_PASSAGE_CHARS:
            passages.append(current)
    return passages


def load(path: str) -> NovelText:
    try:
        data = open(path, "rb").read()
    except OSError as exc:
        raise NovelError(f"cannot read {path}: {exc}") from exc
    if not data:
        raise NovelError("the file is empty")
    text, encoding = _decode(data)
    if not text.strip():
        raise NovelError("the file has no text")
    return NovelText(path=os.path.abspath(path), digest=hashlib.sha256(data).hexdigest(),
                     text=text, encoding=encoding, passages=split_passages(text))