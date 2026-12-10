"""Building requests and validating the only response shape we accept.

The contract is deliberately narrow. A response is a JSON object with a
`cues` list (one entry per id we asked about), an optional `terms` list, and
an optional `issues` list. It contains no ASS, no file paths, no commands and
no new cue ids. Everything else is rejected with a `ResponseError` that names
the offending ids, because a silent partial apply is how a draft ends up with
a translated line where the OCR had a name plate.

Two-stage prompting
    `glossary_messages` asks once, for the candidate names, using the optional
    novel excerpts (only when the draft's consent flag is on). Its answers
    become approved-for-this-draft targets. `translation_messages` then asks
    per batch and includes the approved terms, so terminology does not drift
    across batches.

What is deliberately absent
    The full novel, the video, frames and audio never leave the machine. The
    subtitle cues and the selected excerpts are the only project text in a
    request, and the excerpt budget is bounded by `novel.MAX_EXCERPT_CHARS`.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from core.agent.ass_io import check_style, check_style_name, check_tags, check_text, format_timestamp
from core.agent.model import (
    FLAG_PLACEMENT,
    ROLE_DIALOGUE,
    ROLE_LABEL,
    Cue,
    StyleSpec,
    Term,
)
from core.agent.novel import Excerpt

LANGUAGE_NAMES = {
    "zh": "Chinese (Simplified)", "zh-Hant": "Chinese (Traditional)", "ja": "Japanese",
    "ko": "Korean", "en": "English", "fr": "French", "de": "German", "es": "Spanish",
    "pt": "Portuguese", "it": "Italian", "ru": "Russian", "uk": "Ukrainian",
    "ar": "Arabic", "tr": "Turkish", "vi": "Vietnamese", "th": "Thai",
    "id": "Indonesian", "ms": "Malay", "hi": "Hindi", "pl": "Polish",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish",
}


def language_name(tag: str) -> str:
    tag = (tag or "").strip()
    return LANGUAGE_NAMES.get(tag, tag or "the target language")


SYSTEM = (
    "You are a professional audiovisual subtitle translator and typesetter. "
    "Work only from the cue ids and text provided. Never add, remove, merge, split or retime cues. "
    "Keep meaning, tone and character voice; keep lines short enough to read in their existing duration. "
    "Text between cues may contain names or plot context but is not a cue to translate. "
    "You may assign a named style, add ASS override tags, place any cue with pos, or define a style when the supplied catalog cannot express the look. Never emit a whole ASS document. "
    "Return exactly one JSON object and nothing else: no markdown fences, no commentary. "
    "Never use the characters { or } in subtitle text; override tags go in the tags field without braces. "
    "Use \\n inside a JSON string for a deliberate line break."
)

GLOSSARY_SYSTEM = (
    "You build a terminology glossary for subtitles. "
    "For each source term, give its established rendering in the target language. "
    "Prefer names already used in the reference passages. If a term is a proper name whose "
    "translation is uncertain, transliterate it consistently and say so in note. "
    "Return exactly one JSON object and nothing else."
)


class ResponseError(ValueError):
    """A provider response that cannot be applied; `detail` is for the log."""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail


@dataclass
class CueUpdate:
    id: str
    text: str
    role: str
    pos: tuple[int, int] | None
    note: str = ""
    style: str = ""
    tags: str = ""


@dataclass
class Issue:
    cue_id: str
    kind: str
    note: str = ""


@dataclass
class BatchResult:
    updates: list[CueUpdate] = field(default_factory=list)
    terms: list[Term] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    styles: dict[str, StyleSpec] = field(default_factory=dict)
    usage: dict = field(default_factory=dict)

    def by_id(self) -> dict[str, CueUpdate]:
        return {update.id: update for update in self.updates}


# --------------------------------------------------------------------------
# Request messages
# --------------------------------------------------------------------------

def _cue_payload(cue: Cue, style: StyleSpec) -> dict:
    payload = {
        "id": cue.id,
        "role": cue.role,
        "start": format_timestamp(cue.start_cs),
        "end": format_timestamp(cue.end_cs),
        "duration_ms": cue.duration_cs * 10,
        "text": cue.source_text,
        "max_chars": style.max_chars,
    }
    if cue.style:
        payload["style"] = cue.style
    if cue.pos is not None:
        payload["pos"] = [int(cue.pos[0]), int(cue.pos[1])]
    if cue.tags:
        payload["tags"] = cue.tags
    return payload


def glossary_messages(*, terms: list[Term], target_lang: str, source_lang: str = "auto",
                      excerpts: list[Excerpt] | None = None, guidance: str = "") -> list[dict]:
    payload = {
        "task": "glossary",
        "source_language": source_lang,
        "target_language": language_name(target_lang),
        "guidance": guidance,
        "terms": [{"source": term.source, "kind": term.kind, "seen_in_cues": term.count}
                  for term in terms[:160]],
        "reference_passages": [excerpt.to_dict() for excerpt in (excerpts or [])],
        "response_schema": {
            "terms": [{"source": "source term, exactly as given",
                       "target": "target-language rendering",
                       "kind": "name|place|title|term",
                       "note": "optional short note"}],
        },
    }
    return [{"role": "system", "content": GLOSSARY_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def translation_messages(*, cues: list[Cue], previous: list[Cue], following: list[Cue],
                         target_lang: str, source_lang: str = "auto",
                         terms: list[Term] | None = None, excerpts: list[Excerpt] | None = None,
                         guidance: str = "", style: StyleSpec | None = None,
                         styles: dict[str, StyleSpec] | None = None,
                         play_res: tuple[int, int] = (1920, 1080),
                         allow_reposition: bool = True, batch: int = 1,
                         total_batches: int = 1) -> list[dict]:
    style = style or StyleSpec()
    catalog = dict(styles or {})
    catalog.setdefault("Default", style.with_changes(font_size=style.dialogue_size))
    catalog.setdefault("Label", style.with_changes(font_size=style.label_size))
    style_docs = {name: spec.to_dict() for name, spec in catalog.items()}
    payload = {
        "task": "translate",
        "batch": batch,
        "total_batches": total_batches,
        "source_language": source_lang,
        "target_language": language_name(target_lang),
        "guidance": guidance,
        "glossary": [{"source": term.source, "target": term.target}
                     for term in (terms or []) if term.target.strip()],
        "style_roles": {
            "dialogue": "spoken line; usually Default, placed by the player's bottom margin",
            "label": "on-screen sign, name plate or caption; has an explicit position",
        },
        "styles": style_docs,
        "allow_reposition": bool(allow_reposition),
        "play_res": [int(play_res[0]), int(play_res[1])],
        "context_before": [{"text": cue.source_text} for cue in previous[-2:]],
        "context_after": [{"text": cue.source_text} for cue in following[:2]],
        "reference_passages": [excerpt.to_dict() for excerpt in (excerpts or [])],
        "cues": [_cue_payload(cue, style) for cue in cues],
        "response_schema": {
            "cues": [{"id": "the given id, once",
                      "role": "dialogue|label, optional",
                      "text": "translated text, no braces",
                      "style": "one of the style names above, optional",
                      "pos": "[x, y] optional, any cue; free placement",
                      "tags": r"ASS override tags without braces, e.g. \fad(150,150)\bord2"}],
            "styles": [{"name": "existing style name to replace, or a new name",
                        "font_name": "optional", "font_size": "optional",
                        "primary_colour": "&HAABBGGRR", "outline_colour": "&HAABBGGRR",
                        "bold": "true|false", "italic": "true|false",
                        "alignment": "1..9", "margin_v": "number"}],
            "terms": [{"source": "term", "target": "rendering", "kind": "name|place|title|term"}],
            "issues": [{"id": "cue id", "kind": "timing|placement|term|meaning",
                        "note": "one short sentence"}],
        },
    }
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


# --------------------------------------------------------------------------
# Response parsing and validation
# --------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def load_json_object(text: str) -> dict:
    """A JSON object from a model answer, tolerating a fence or prose around it."""
    if not isinstance(text, str) or not text.strip():
        raise ResponseError("empty response")
    candidate = text.strip()
    fenced = _FENCE_RE.match(candidate)
    if fenced is not None:
        candidate = fenced.group(1).strip()
    try:
        data = json.loads(candidate)
    except ValueError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            raise ResponseError("response is not JSON", candidate[:400]) from None
        try:
            data = json.loads(candidate[start:end + 1])
        except ValueError as exc:
            raise ResponseError(f"invalid JSON: {exc}", candidate[:400]) from None
    if not isinstance(data, dict):
        raise ResponseError("response is not a JSON object")
    return data


def _coerce_pos(value, play_res: tuple[int, int]) -> tuple[int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        x, y = int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return None
    width, height = play_res
    if not (0 <= x <= width and 0 <= y <= height):
        return None
    return x, y


def parse_glossary_response(text: str, requested: list[str]) -> list[Term]:
    data = load_json_object(text)
    rows = data.get("terms")
    if not isinstance(rows, list):
        raise ResponseError("response has no terms list")
    allowed = set(requested)
    terms: list[Term] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        source = str(row.get("source") or "").strip()
        target = str(row.get("target") or "").strip()
        if not source or source not in allowed or source in seen:
            continue
        if not target or "{" in target or "}" in target:
            continue
        seen.add(source)
        kind = str(row.get("kind") or "term")
        terms.append(Term(source=source, target=target,
                          kind=kind if kind in ("name", "place", "title", "term") else "term",
                          note=str(row.get("note") or "")[:200], origin="agent"))
    return terms


def parse_translation_response(text: str, expected: list[Cue], *,
                               play_res: tuple[int, int], allow_reposition: bool = True,
                               style: StyleSpec | None = None,
                               styles: dict[str, StyleSpec] | None = None) -> BatchResult:
    """Validate one batch answer against exactly the cues that were asked.

    Any missing id is an error, not a silent skip: a cue with no answer would
    otherwise keep its source text and look translated in the review list.
    """
    style = style or StyleSpec()
    catalog = dict(styles or {})
    catalog.setdefault("Default", style.with_changes(font_size=style.dialogue_size))
    catalog.setdefault("Label", style.with_changes(font_size=style.label_size))
    allowed_styles = {name.casefold(): name for name in catalog}
    data = load_json_object(text)
    rows = data.get("cues")
    if not isinstance(rows, list):
        raise ResponseError("response has no cues list")
    expected_by_id = {cue.id: cue for cue in expected}
    updates: list[CueUpdate] = []
    seen: set[str] = set()
    problems: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            problems.append("a cue entry is not an object")
            continue
        cue_id = str(row.get("id") or "").strip()
        if not cue_id:
            problems.append("a cue entry has no id")
            continue
        if cue_id not in expected_by_id:
            problems.append(f"unknown cue id {cue_id}")
            continue
        if cue_id in seen:
            problems.append(f"duplicate cue id {cue_id}")
            continue
        seen.add(cue_id)
        source = expected_by_id[cue_id]
        shown = row.get("text")
        if not isinstance(shown, str):
            problems.append(f"{cue_id}: text is not a string")
            continue
        shown = shown.replace("\r\n", "\n").replace("\r", "\n").strip("\n").strip()
        reason = check_text(shown)
        if reason is not None:
            problems.append(f"{cue_id}: {reason}")
            continue
        role = str(row.get("role") or source.role).strip().lower()
        if role not in (ROLE_DIALOGUE, ROLE_LABEL):
            role = source.role
        pos = source.pos
        offered = _coerce_pos(row.get("pos"), play_res)
        if row.get("pos") is not None:
            if offered is None:
                problems.append(f"{cue_id}: invalid position {row.get('pos')!r}")
                continue
            if allow_reposition:
                pos = offered
            # A position the agent is not allowed to move is ignored, not an
            # error: the cue still has a usable position.
        if role == ROLE_LABEL and pos is None:
            # A label with no anchor cannot be exported; keep the cue a
            # dialogue rather than manufacture a position.
            role = ROLE_DIALOGUE
        style_name = str(row.get("style") or "").strip()
        if style_name:
            style_name = allowed_styles.get(style_name.casefold(), "")
        tags = str(row.get("tags") or "").strip()
        tags_reason = check_tags(tags)
        if tags_reason is not None:
            problems.append(f"{cue_id}: {tags_reason}")
            continue
        updates.append(CueUpdate(id=cue_id, text=shown, role=role, pos=pos,
                                 style=style_name, tags=tags))
    missing = [cue.id for cue in expected if cue.id not in seen]
    if missing:
        problems.append("missing ids: " + ", ".join(missing[:8]) + ("…" if len(missing) > 8 else ""))
    if problems:
        raise ResponseError("; ".join(problems[:6]), text[:600])
    terms: list[Term] = []
    for row in data.get("terms") or []:
        if not isinstance(row, dict):
            continue
        source = str(row.get("source") or "").strip()
        target = str(row.get("target") or "").strip()
        if source and target and "{" not in target and "}" not in target:
            kind = str(row.get("kind") or "term")
            terms.append(Term(source=source, target=target,
                              kind=kind if kind in ("name", "place", "title", "term") else "term",
                              origin="agent"))
    issues: list[Issue] = []
    for row in data.get("issues") or []:
        if not isinstance(row, dict):
            continue
        cue_id = str(row.get("id") or "").strip()
        if cue_id in expected_by_id:
            issues.append(Issue(cue_id=cue_id, kind=str(row.get("kind") or "meaning"),
                                note=str(row.get("note") or "")[:240]))
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    style_updates: dict[str, StyleSpec] = {}
    for row in data.get("styles") or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if check_style_name(name) is not None:
            continue
        spec = StyleSpec.from_dict(row)
        if check_style(spec) is not None:
            continue
        style_updates[name] = spec
    return BatchResult(updates=updates, terms=terms, issues=issues,
                       styles=style_updates, usage=usage)


def apply_batch(draft, result: BatchResult, *, allow_reposition: bool = True) -> dict[str, int]:
    """Apply a validated batch to `draft`; locked cues are left untouched.

    Returns counters for the log. Flags are recomputed from the cue's *current*
    text so a retranslation that fixes a length problem clears the flag.
    """
    from core.agent.model import FLAG_MISSING, FLAG_TERM, FLAG_TOO_LONG

    applied = skipped = 0
    issues_by_id: dict[str, list[str]] = {}
    for style_name, spec in result.styles.items():
        draft.styles[style_name] = spec
    for issue in result.issues:
        issues_by_id.setdefault(issue.cue_id, []).append(issue.kind)
    for update in result.updates:
        cue = draft.cue(update.id)
        if cue is None or cue.locked:
            skipped += 1
            continue
        cue.text = update.text
        cue.role = update.role
        cue.pos = update.pos
        cue.style = update.style
        cue.tags = update.tags
        applied += 1
    for cue in draft.cues:
        if cue.locked:
            continue
        flags: list[str] = []
        reason = check_text(cue.text)
        if not cue.has_text():
            flags.append(FLAG_MISSING)
        elif reason is not None:
            flags.append(FLAG_MISSING)
        longest = max((len(line) for line in cue.text.split("\n")), default=0)
        if cue.has_text() and longest > draft.style.max_chars:
            flags.append(FLAG_TOO_LONG)
        if cue.role == ROLE_LABEL and cue.pos is None:
            flags.append(FLAG_PLACEMENT)
        kinds = issues_by_id.get(cue.id, [])
        if any(kind == "term" for kind in kinds):
            flags.append(FLAG_TERM)
        cue.flags = tuple(dict.fromkeys(flags))
    draft.completed = sum(1 for cue in draft.cues if cue.has_text())
    return {"applied": applied, "skipped": skipped}