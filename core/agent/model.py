"""The agent's own model: cues, drafts, styles, and the configuration objects.

Why a model separate from `core.project`
    `core.project` describes the OCR *job*: crop, brightness, keep ranges,
    review state. The agent works after that job is finished and owns a
    different thing -- a cue list whose text and label anchors may be edited
    without ever changing the OCR output or its Done badge. Keeping the two
    models apart is what lets the agent be cancelled, discarded or exported
    without touching a single OCR value.

What a cue promises
    `id` is stable for one source digest: it is the source event ordinal
    (`c0007`), never the text, so a retranslated draft can still be matched to
    the cue it belongs to. `start_cs` / `end_cs` are the source's exact
    centiseconds and no agent stage may change them -- a translation that does
    not fit is flagged, not retimed. `role` decides which style the exporter
    uses and whether a position is meaningful.

Locking
    A `locked` cue is never changed by a provider response, a glossary edit or
    a retranslate request. `edited` records a user edit so a later automatic
    pass can report it as overwritten instead of doing so silently.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

ROLE_DIALOGUE = "dialogue"
ROLE_LABEL = "label"
ROLES = (ROLE_DIALOGUE, ROLE_LABEL)

STATUS_EMPTY = "empty"
STATUS_READY = "ready"          # source parsed, no draft generated yet
STATUS_RUNNING = "running"
STATUS_DRAFT = "draft"          # agreed work exists; review + export are possible
STATUS_EXPORTED = "exported"
STATUS_FAILED = "failed"
STATUSES = (STATUS_EMPTY, STATUS_READY, STATUS_RUNNING, STATUS_DRAFT, STATUS_EXPORTED, STATUS_FAILED)

TERM_SUGGESTED = "suggested"
TERM_APPROVED = "approved"
TERM_LOCKED = "locked"
TERM_REJECTED = "rejected"
TERM_STATUSES = (TERM_SUGGESTED, TERM_APPROVED, TERM_LOCKED, TERM_REJECTED)

FLAG_UNTRANSLATED = "untranslated"
FLAG_MISSING = "missing"            # the provider returned no text for this cue
FLAG_TOO_LONG = "too_long"
FLAG_PLACEMENT = "placement"
FLAG_TERM = "term"
FLAGS = (FLAG_UNTRANSLATED, FLAG_MISSING, FLAG_TOO_LONG, FLAG_PLACEMENT, FLAG_TERM)


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _bool(value: Any) -> bool:
    return bool(value)


@dataclass(frozen=True)
class StyleSpec:
    """One fully described ASS style: the app's look, and now the user's.

    The defaults produce the same `Default` and `Label` styles the exporter
    always wrote. Every field can be edited locally, and a style can be named
    and assigned to cues. The agent may choose a style *name* or propose a
    style definition, but the exporter still validates and clamps every value
    before it reaches a file.
    """

    font_name: str = "Arial"
    dialogue_size: int = 48
    label_size: int = 36
    primary_colour: str = "&H00FFFFFF"
    outline_colour: str = "&H00000000"
    back_colour: str = "&H00000000"
    outline: float = 2.0
    shadow: float = 2.0
    margin_v: int = 30
    margin_lr: int = 10
    max_chars: int = 42              # per line; a longer cue gets FLAG_TOO_LONG
    # Per-style control. A style created only from the two sizes above keeps
    # ASS's defaults; these fields are what make "Default" and "Label" fully
    # editable, and what a named style is built from.
    font_size: int = 0                # 0 -> dialogue_size (kept for old drafts)
    bold: bool = False
    italic: bool = False
    underline: bool = False
    strikeout: bool = False
    border_style: int = 1             # 1 outline+shadow, 3 opaque box
    alignment: int = 2                # ASS numpad: 1 bottom-left .. 9 top-right
    spacing: float = 0.0
    angle: float = 0.0
    scale_x: int = 100
    scale_y: int = 100
    encoding: int = 1

    def resolved_size(self) -> int:
        return int(self.font_size or self.dialogue_size)

    def to_dict(self) -> dict:
        return {
            "font_name": self.font_name,
            "dialogue_size": self.dialogue_size,
            "label_size": self.label_size,
            "primary_colour": self.primary_colour,
            "outline_colour": self.outline_colour,
            "back_colour": self.back_colour,
            "outline": self.outline,
            "shadow": self.shadow,
            "margin_v": self.margin_v,
            "margin_lr": self.margin_lr,
            "max_chars": self.max_chars,
            "font_size": self.font_size,
            "bold": self.bold,
            "italic": self.italic,
            "underline": self.underline,
            "strikeout": self.strikeout,
            "border_style": self.border_style,
            "alignment": self.alignment,
            "spacing": self.spacing,
            "angle": self.angle,
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "encoding": self.encoding,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "StyleSpec":
        if not isinstance(data, dict):
            return cls()
        base = cls()
        return cls(
            font_name=_text(data.get("font_name")) or base.font_name,
            dialogue_size=max(8, _int(data.get("dialogue_size"), base.dialogue_size)),
            label_size=max(8, _int(data.get("label_size"), base.label_size)),
            primary_colour=_text(data.get("primary_colour")) or base.primary_colour,
            outline_colour=_text(data.get("outline_colour")) or base.outline_colour,
            back_colour=_text(data.get("back_colour")) or base.back_colour,
            outline=float(data.get("outline", base.outline) or 0),
            shadow=float(data.get("shadow", base.shadow) or 0),
            margin_v=max(0, _int(data.get("margin_v"), base.margin_v)),
            margin_lr=max(0, _int(data.get("margin_lr"), base.margin_lr)),
            max_chars=max(8, _int(data.get("max_chars"), base.max_chars)),
            font_size=max(0, min(512, _int(data.get("font_size"), base.font_size))),
            bold=_bool(data.get("bold")),
            italic=_bool(data.get("italic")),
            underline=_bool(data.get("underline")),
            strikeout=_bool(data.get("strikeout")),
            border_style=3 if _int(data.get("border_style"), base.border_style) == 3 else 1,
            alignment=max(1, min(9, _int(data.get("alignment"), base.alignment))),
            spacing=max(-100.0, min(100.0, float(data.get("spacing", base.spacing) or 0.0))),
            angle=max(-360.0, min(360.0, float(data.get("angle", base.angle) or 0.0))),
            scale_x=max(10, min(400, _int(data.get("scale_x"), base.scale_x))),
            scale_y=max(10, min(400, _int(data.get("scale_y"), base.scale_y))),
            encoding=max(0, min(255, _int(data.get("encoding"), base.encoding))),
        )

    def with_changes(self, **changes) -> "StyleSpec":
        return replace(self, **changes)


@dataclass
class Term:
    """One glossary entry and everything that justifies it.

    `source` is the term as it appears in the subtitles, `target` the agreed
    translation. A `locked` term is sent to every later batch and can never be
    replaced by a provider; an `approved` one is durable for the series; a
    `suggested` one is usable only in the draft that proposed it.
    """

    source: str
    target: str = ""
    kind: str = "term"                 # name | place | title | term
    status: str = TERM_SUGGESTED
    count: int = 0
    cue_ids: tuple[str, ...] = ()
    note: str = ""
    origin: str = "agent"              # agent | user | series

    def uses(self) -> int:
        return self.count

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "kind": self.kind,
            "status": self.status,
            "count": self.count,
            "cue_ids": list(self.cue_ids),
            "note": self.note,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Term | None":
        if not isinstance(data, dict):
            return None
        source = _text(data.get("source")).strip()
        if not source:
            return None
        status = _text(data.get("status")) or TERM_SUGGESTED
        if status not in TERM_STATUSES:
            status = TERM_SUGGESTED
        kind = _text(data.get("kind")) or "term"
        raw_ids = data.get("cue_ids")
        ids = tuple(str(value) for value in raw_ids if isinstance(value, (str, int))) if isinstance(raw_ids, list) else ()
        return cls(
            source=source,
            target=_text(data.get("target")).strip(),
            kind=kind if kind in ("name", "place", "title", "term") else "term",
            status=status,
            count=max(0, _int(data.get("count"), len(ids))),
            cue_ids=ids,
            note=_text(data.get("note")),
            origin=_text(data.get("origin")) or "agent",
        )


@dataclass
class NovelRef:
    """The optional source novel: a local file, its digest and consent.

    `enabled` is *not* inferred from `path` being set. Attaching a book and
    allowing excerpts to leave the machine are two separate decisions, and
    only the second one sends text to a provider.
    """

    path: str = ""
    digest: str = ""
    chars: int = 0
    enabled: bool = False
    excerpts: int = 0
    error: str = ""

    def to_dict(self) -> dict:
        return {"path": self.path, "digest": self.digest, "chars": self.chars,
                "enabled": self.enabled, "excerpts": self.excerpts, "error": self.error}

    @classmethod
    def from_dict(cls, data: Any) -> "NovelRef":
        if not isinstance(data, dict):
            return cls()
        return cls(path=_text(data.get("path")), digest=_text(data.get("digest")),
                   chars=max(0, _int(data.get("chars"))), enabled=_bool(data.get("enabled")),
                   excerpts=max(0, _int(data.get("excerpts"))), error=_text(data.get("error")))


@dataclass
class Cue:
    id: str
    start_cs: int
    end_cs: int
    role: str
    source_text: str
    text: str = ""
    pos: tuple[int, int] | None = None
    locked: bool = False
    edited: bool = False
    flags: tuple[str, ...] = ()
    source_style: str = "Default"
    style: str = ""                   # named style; empty -> role default
    tags: str = ""                    # ASS override tags, without the braces

    @property
    def duration_cs(self) -> int:
        return max(0, self.end_cs - self.start_cs)

    def has_text(self) -> bool:
        return bool(self.text.strip())

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start_cs": self.start_cs,
            "end_cs": self.end_cs,
            "role": self.role,
            "source_text": self.source_text,
            "text": self.text,
            "pos": list(self.pos) if self.pos is not None else None,
            "locked": self.locked,
            "edited": self.edited,
            "flags": list(self.flags),
            "source_style": self.source_style,
            "style": self.style,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Cue | None":
        if not isinstance(data, dict):
            return None
        cue_id = _text(data.get("id")).strip()
        if not cue_id:
            return None
        role = _text(data.get("role"))
        if role not in ROLES:
            role = ROLE_DIALOGUE
        raw_pos = data.get("pos")
        pos = None
        if isinstance(raw_pos, (list, tuple)) and len(raw_pos) == 2:
            pos = (_int(raw_pos[0]), _int(raw_pos[1]))
        flags = tuple(str(flag) for flag in data.get("flags", []) if str(flag) in FLAGS) \
            if isinstance(data.get("flags"), list) else ()
        # A checkpoint with a missing or non-numeric timing cannot be lined up
        # with a frame; drop that cue instead of silently placing it at zero.
        try:
            start_cs = int(data.get("start_cs"))
            end_cs = int(data.get("end_cs"))
        except (TypeError, ValueError):
            return None
        if start_cs < 0 or end_cs < start_cs:
            return None
        return cls(
            id=cue_id,
            start_cs=start_cs,
            end_cs=end_cs,
            role=role,
            source_text=_text(data.get("source_text")),
            text=_text(data.get("text")),
            pos=pos,
            locked=_bool(data.get("locked")),
            edited=_bool(data.get("edited")),
            flags=flags,
            source_style=_text(data.get("source_style")) or "Default",
            style=_text(data.get("style")).strip(),
            tags=_text(data.get("tags")).strip(),
        )


@dataclass
class Draft:
    """The agent's work on one video, checkpointed as one JSON document."""

    version: int = 1
    project_key: str = ""              # layout.config_path, so a draft cannot leak across projects
    video_name: str = ""
    source_path: str = ""
    source_digest: str = ""
    imported: bool = False
    source_lang: str = "auto"
    target_lang: str = "en"
    play_res: tuple[int, int] = (1920, 1080)
    style: StyleSpec = field(default_factory=StyleSpec)
    styles: dict[str, StyleSpec] = field(default_factory=dict)
    cues: list[Cue] = field(default_factory=list)
    glossary: list[Term] = field(default_factory=list)
    novel: NovelRef = field(default_factory=NovelRef)
    status: str = STATUS_EMPTY
    run_id: str = ""
    completed: int = 0
    revision: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    preset_id: str = ""
    preset_name: str = ""
    model: str = ""
    exported_path: str = ""
    exported_digest: str = ""
    last_error: str = ""

    # --- queries -----------------------------------------------------------

    def cue(self, cue_id: str) -> Cue | None:
        return next((cue for cue in self.cues if cue.id == cue_id), None)

    def cue_index(self, cue_id: str) -> int | None:
        return next((index for index, cue in enumerate(self.cues) if cue.id == cue_id), None)

    def style_catalog(self) -> dict[str, StyleSpec]:
        """Every style the exporter may write, with Default and Label always
        present. A custom style overrides a built-in of the same name."""
        default = self.style.with_changes(font_size=self.style.dialogue_size,
                                          bold=self.style.bold, italic=self.style.italic)
        label = self.style.with_changes(font_size=self.style.label_size)
        catalog = {"Default": default, "Label": label}
        catalog.update({name: spec for name, spec in self.styles.items() if name.strip()})
        return catalog

    def style_name_for(self, cue: Cue) -> str:
        if cue.style and cue.style in self.style_catalog():
            return cue.style
        return "Label" if cue.role == ROLE_LABEL else "Default"

    def style_for(self, cue: Cue) -> StyleSpec:
        return self.style_catalog()[self.style_name_for(cue)]

    def issues(self) -> list[Cue]:
        return [cue for cue in self.cues if cue.flags]

    def untranslated(self) -> list[Cue]:
        return [cue for cue in self.cues if not cue.has_text()]

    def counts(self) -> dict[str, int]:
        return {
            "cues": len(self.cues),
            "dialogue": sum(1 for cue in self.cues if cue.role == ROLE_DIALOGUE),
            "labels": sum(1 for cue in self.cues if cue.role == ROLE_LABEL),
            "issues": sum(1 for cue in self.cues if cue.flags),
            "untranslated": sum(1 for cue in self.cues if not cue.has_text()),
        }

    def is_usable(self) -> bool:
        return bool(self.cues) and any(cue.has_text() for cue in self.cues)

    def touch(self) -> None:
        self.revision += 1
        self.updated_at = time.time()

    # --- JSON --------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "project_key": self.project_key,
            "video_name": self.video_name,
            "source_path": self.source_path,
            "source_digest": self.source_digest,
            "imported": self.imported,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "play_res": list(self.play_res),
            "style": self.style.to_dict(),
            "styles": {name: spec.to_dict() for name, spec in self.styles.items()},
            "cues": [cue.to_dict() for cue in self.cues],
            "glossary": [term.to_dict() for term in self.glossary],
            "novel": self.novel.to_dict(),
            "status": self.status,
            "run_id": self.run_id,
            "completed": self.completed,
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "preset_id": self.preset_id,
            "preset_name": self.preset_name,
            "model": self.model,
            "exported_path": self.exported_path,
            "exported_digest": self.exported_digest,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Draft | None":
        if not isinstance(data, dict):
            return None
        raw_res = data.get("play_res")
        play_res = (1920, 1080)
        if isinstance(raw_res, (list, tuple)) and len(raw_res) == 2:
            width, height = _int(raw_res[0]), _int(raw_res[1])
            if width > 0 and height > 0:
                play_res = (width, height)
        status = _text(data.get("status"))
        cues = [cue for cue in (Cue.from_dict(item) for item in data.get("cues", [])) if cue] \
            if isinstance(data.get("cues"), list) else []
        glossary = [term for term in (Term.from_dict(item) for item in data.get("glossary", [])) if term] \
            if isinstance(data.get("glossary"), list) else []
        return cls(
            version=_int(data.get("version"), 1),
            project_key=_text(data.get("project_key")),
            video_name=_text(data.get("video_name")),
            source_path=_text(data.get("source_path")),
            source_digest=_text(data.get("source_digest")),
            imported=_bool(data.get("imported")),
            source_lang=_text(data.get("source_lang")) or "auto",
            target_lang=_text(data.get("target_lang")) or "en",
            play_res=play_res,
            style=StyleSpec.from_dict(data.get("style")),
            styles={str(name): StyleSpec.from_dict(spec)
                    for name, spec in (data.get("styles") or {}).items()
                    if isinstance(name, str) and name.strip()} if isinstance(data.get("styles"), dict) else {},
            cues=cues,
            glossary=glossary,
            novel=NovelRef.from_dict(data.get("novel")),
            status=status if status in STATUSES else STATUS_READY,
            run_id=_text(data.get("run_id")),
            completed=max(0, _int(data.get("completed"))),
            revision=max(0, _int(data.get("revision"))),
            created_at=float(data.get("created_at") or time.time()),
            updated_at=float(data.get("updated_at") or time.time()),
            preset_id=_text(data.get("preset_id")),
            preset_name=_text(data.get("preset_name")),
            model=_text(data.get("model")),
            exported_path=_text(data.get("exported_path")),
            exported_digest=_text(data.get("exported_digest")),
            last_error=_text(data.get("last_error")),
        )


# --------------------------------------------------------------------------
# Configuration: a connection is not a preset
# --------------------------------------------------------------------------

@dataclass
class Connection:
    """How to reach one provider. The API key is *not* here: `credential_id`
    names an entry in `secrets`, so this document can be exported and shown
    without leaking anything."""

    id: str
    name: str = "Provider"
    endpoint: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    protocol: str = "openai"          # openai | anthropic
    credential_id: str = "default"
    timeout_s: float = 120.0
    max_output_tokens: int = 4096

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "endpoint": self.endpoint,
                "model": self.model, "protocol": self.protocol,
                "credential_id": self.credential_id,
                "timeout_s": self.timeout_s, "max_output_tokens": self.max_output_tokens}

    @classmethod
    def from_dict(cls, data: Any) -> "Connection | None":
        if not isinstance(data, dict):
            return None
        ident = _text(data.get("id")).strip()
        if not ident:
            return None
        return cls(id=ident, name=_text(data.get("name")) or ident,
                   endpoint=_text(data.get("endpoint")) or "https://api.openai.com/v1",
                   model=_text(data.get("model")) or "gpt-4o-mini",
                   protocol=_text(data.get("protocol")) if _text(data.get("protocol")) in ("openai", "anthropic") else "openai",
                   credential_id=_text(data.get("credential_id")) or "default",
                   timeout_s=float(data.get("timeout_s") or 120.0),
                   max_output_tokens=max(256, _int(data.get("max_output_tokens"), 4096)))


@dataclass
class Preset:
    """A reusable editing recipe. `stages` decides what a run does."""

    id: str
    name: str = "Translate to English"
    connection_id: str = ""
    source_lang: str = "auto"
    target_lang: str = "en"
    stages: tuple[str, ...] = ("glossary", "translate", "style")
    guidance: str = ""
    batch_size: int = 20
    style: StyleSpec = field(default_factory=StyleSpec)
    allow_reposition: bool = True

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "connection_id": self.connection_id,
                "source_lang": self.source_lang, "target_lang": self.target_lang,
                "stages": list(self.stages), "guidance": self.guidance,
                "batch_size": self.batch_size, "style": self.style.to_dict(),
                "allow_reposition": self.allow_reposition}

    @classmethod
    def from_dict(cls, data: Any) -> "Preset | None":
        if not isinstance(data, dict):
            return None
        ident = _text(data.get("id")).strip()
        if not ident:
            return None
        raw_stages = data.get("stages")
        stages = tuple(str(stage) for stage in raw_stages
                       if str(stage) in ("glossary", "translate", "style")) \
            if isinstance(raw_stages, list) else ("glossary", "translate", "style")
        return cls(id=ident, name=_text(data.get("name")) or ident,
                   connection_id=_text(data.get("connection_id")),
                   source_lang=_text(data.get("source_lang")) or "auto",
                   target_lang=_text(data.get("target_lang")) or "en",
                   stages=stages or ("style",),
                   guidance=_text(data.get("guidance")),
                   batch_size=min(60, max(1, _int(data.get("batch_size"), 20))),
                   style=StyleSpec.from_dict(data.get("style")),
                   allow_reposition=_bool(data.get("allow_reposition", True)))


DEFAULT_CONNECTION_ID = "default"
DEFAULT_PRESET_ID = "default"


def default_connection() -> Connection:
    return Connection(id=DEFAULT_CONNECTION_ID, name="OpenAI-compatible", credential_id=DEFAULT_CONNECTION_ID)


def default_preset() -> Preset:
    return Preset(id=DEFAULT_PRESET_ID, name="Translate to English", connection_id=DEFAULT_CONNECTION_ID)