r"""Read a finished ASS into cues, and write a validated draft back as ASS.

The two directions deliberately do not share a serialiser. Reading accepts
what a real player accepts -- OCR Manager's own output first of all -- and
keeps the cues' identity, order and exact centiseconds. Writing emits one
small, fully controlled document built from `StyleSpec`; nothing from the
source file except timings, cue roles, positions and text reaches it.

Why the exporter owns the header
    The OCR output's header is produced by `videocr.utils.format_ass_header`,
    and its exact bytes are part of the golden tests. The agent must not
    depend on that header's style block, both because a multi-range run can
    install a header whose `Label` style later QA renamed to `Default`, and
    because a translated draft needs its own font/size choices. The exporter
    therefore writes its own `Default` and `Label` styles and never edits the
    source document.

Cue identity
    `c0001` is the first Dialogue event with visible text, `c0002` the next.
    It is derived only from the source's own order, so it is stable across a
    reload, a retranslation and a resumed run. Timings are never re-derived:
    they are parsed once and copied through.

Text that the exporter refuses
    `{` and `}` open ASS override tags, so provider or user text containing
    them is rejected rather than escaped: escaping would turn an accidental
    `{\pos(1,2)}` into something a player might honour. Newlines are the only
    control character allowed, and they become `\\N`.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from core.agent.model import (
    FLAG_PLACEMENT,
    FLAG_TOO_LONG,
    ROLE_DIALOGUE,
    ROLE_LABEL,
    Cue,
    Draft,
    StyleSpec,
)

CANON_EVENT_FIELDS = ("Layer", "Start", "End", "Style", "Name",
                      "MarginL", "MarginR", "MarginV", "Effect", "Text")
CANON_STYLE_FIELDS = ("Name", "Fontname", "Fontsize", "PrimaryColour", "SecondaryColour",
                      "OutlineColour", "BackColour", "Bold", "Italic", "Underline",
                      "StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle", "BorderStyle",
                      "Outline", "Shadow", "Alignment", "MarginL", "MarginR", "MarginV",
                      "Encoding")

TIMESTAMP_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")
TAG_BLOCK_RE = re.compile(r"\{([^}]*)\}")
POS_RE = re.compile(r"\\pos\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
LINE_BREAK_RE = re.compile(r"\\[Nn]")
HARD_SPACE_RE = re.compile(r"\\h")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
COLOUR_RE = re.compile(r"&[Hh][0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?&?")


class AssError(ValueError):
    """The source is not an ASS document this reader can use."""


class ExportError(ValueError):
    """The draft cannot be exported safely; `problems` names every cue."""

    def __init__(self, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.problems = list(problems or [])


@dataclass(frozen=True)
class SourceCue:
    id: str
    start_cs: int
    end_cs: int
    role: str
    text: str
    pos: tuple[int, int] | None
    style: str
    layer: int = 0
    tags: str = ""


@dataclass
class AssSource:
    path: str
    digest: str
    play_res: tuple[int, int]
    cues: list[SourceCue] = field(default_factory=list)
    styles: dict[str, dict[str, str]] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        return {"cues": len(self.cues),
                "dialogue": sum(1 for cue in self.cues if cue.role == ROLE_DIALOGUE),
                "labels": sum(1 for cue in self.cues if cue.role == ROLE_LABEL)}

    def to_cues(self) -> list[Cue]:
        """Fresh draft cues: text starts as the source text, so a style-only
        pass or a preview has something to show before translation."""
        return [Cue(id=cue.id, start_cs=cue.start_cs, end_cs=cue.end_cs, role=cue.role,
                    source_text=cue.text, text=cue.text, pos=cue.pos, source_style=cue.style,
                    tags=cue.tags)
                for cue in self.cues]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

def parse_timestamp(text: str) -> int:
    """`H:MM:SS.cc` to centiseconds; AssError when it is not that shape."""
    match = TIMESTAMP_RE.match(text.strip())
    if match is None:
        raise AssError(f"not an ASS timestamp: {text!r}")
    hours, minutes, seconds, centis = (int(part) for part in match.groups())
    return ((hours * 60 + minutes) * 60 + seconds) * 100 + centis


def format_timestamp(centiseconds: int) -> str:
    centiseconds = max(0, int(centiseconds))
    seconds, centis = divmod(centiseconds, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def visible_text(raw: str) -> str:
    """The text a player draws: override blocks removed, breaks kept."""
    text = TAG_BLOCK_RE.sub("", raw)
    text = LINE_BREAK_RE.sub("\n", text)
    text = HARD_SPACE_RE.sub(" ", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def leading_position(raw: str) -> tuple[int, int] | None:
    """The `\\pos(x,y)` of the cue's leading override block, if any.

    Only the leading block is inspected. A `\\pos` buried after visible text is
    not where the line is drawn, and treating it as the anchor would move a
    label the source never moved.
    """
    match = re.match(r"^\s*\{([^}]*)\}", raw)
    if match is None:
        return None
    found = POS_RE.search(match.group(1))
    if found is None:
        return None
    return int(found.group(1)), int(found.group(2))


def leading_tags(raw: str) -> str:
    """Override tags of the leading block, with `\\pos` removed.

    Position travels in `Cue.pos`; every other leading tag (`\\fad`, `\\bord`,
    `\\blur`, ...) is an effect and is kept so an import can round-trip it.
    """
    match = re.match(r"^\s*\{([^}]*)\}", raw)
    if match is None:
        return ""
    return POS_RE.sub("", match.group(1)).strip()


def _split_fields(payload: str, count: int) -> list[str]:
    parts = payload.split(",", count - 1)
    while len(parts) < count:
        parts.append("")
    return [part.strip() for part in parts[:-1]] + [parts[-1].strip()]


def _read_style(values: list[str], fields: list[str]) -> tuple[str, dict[str, str]]:
    row = dict(zip(fields, values))
    name = row.get("Name", "")
    return name, row


def parse_ass_text(text: str, *, path: str = "", digest: str = "") -> AssSource:
    play_res_x, play_res_y = 1920, 1080
    styles: dict[str, dict[str, str]] = {}
    cues: list[SourceCue] = []
    section = ""
    event_fields = list(CANON_EVENT_FIELDS)
    style_fields = list(CANON_STYLE_FIELDS)
    ordinal = 0

    for raw_line in text.splitlines():
        line = raw_line.strip("\ufeff").rstrip()
        if not line.strip():
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section == "script info":
            key, _, value = line.partition(":")
            if key.strip().lower() == "playresx":
                try:
                    play_res_x = int(value.strip())
                except ValueError:
                    pass
            elif key.strip().lower() == "playresy":
                try:
                    play_res_y = int(value.strip())
                except ValueError:
                    pass
            continue
        if section == "v4+ styles":
            if line.lower().startswith("format:"):
                style_fields = [part.strip() for part in line.split(":", 1)[1].split(",")]
                continue
            if line.lower().startswith("style:"):
                values = _split_fields(line.split(":", 1)[1].lstrip(), len(style_fields))
                name, row = _read_style(values, style_fields)
                if name:
                    styles[name] = row
            continue
        if section == "events":
            if line.lower().startswith("format:"):
                event_fields = [part.strip() for part in line.split(":", 1)[1].split(",")]
                continue
            if not line.lower().startswith("dialogue:"):
                continue
            values = _split_fields(line.split(":", 1)[1].lstrip(), len(event_fields))
            row = dict(zip(event_fields, values))
            try:
                start_cs = parse_timestamp(row.get("Start", ""))
                end_cs = parse_timestamp(row.get("End", ""))
            except AssError:
                continue
            text_value = row.get("Text", "")
            shown = visible_text(text_value)
            if not shown:
                continue
            ordinal += 1
            position = leading_position(text_value)
            style_name = row.get("Style", "") or "Default"
            # A bare \pos on Default/Label is the OCR pipeline's label
            # convention. A named style with \pos is a positioned dialogue
            # cue: the agent now lets a line be moved without relabelling it,
            # and re-importing our own export must not turn that into a label.
            named_style = style_name.casefold() not in ("", "default", "label")
            role = ROLE_LABEL if (style_name.casefold() == "label"
                                  or (position is not None and not named_style)) else ROLE_DIALOGUE
            try:
                layer = int(row.get("Layer") or 0)
            except ValueError:
                layer = 0
            cues.append(SourceCue(id=f"c{ordinal:04d}", start_cs=max(0, start_cs),
                                  end_cs=max(0, end_cs), role=role, text=shown,
                                  pos=position, style=style_name, layer=layer,
                                  tags=leading_tags(text_value)))

    if not cues:
        raise AssError("no Dialogue events with text")
    if play_res_x <= 0 or play_res_y <= 0:
        play_res_x, play_res_y = 1920, 1080
    return AssSource(path=path, digest=digest, play_res=(play_res_x, play_res_y),
                     cues=cues, styles=styles)


def read_ass(path: str) -> AssSource:
    try:
        data = open(path, "rb").read()
    except OSError as exc:
        raise AssError(f"cannot read {path}: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("utf-8", "replace")
    return parse_ass_text(text, path=path, digest=digest)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def check_text(text: str) -> str | None:
    """None when `text` is safe, else the reason it is not."""
    if not isinstance(text, str) or not text.strip():
        return "empty text"
    if "{" in text or "}" in text:
        return "contains ASS braces"
    if CONTROL_RE.search(text):
        return "contains a control character"
    if len(text) > 2000:
        return "longer than 2000 characters"
    return None


def text_flags(cue: Cue, style: StyleSpec) -> tuple[str, ...]:
    """The review flags a cue's current text earns (never mutates it)."""
    flags: list[str] = []
    if not cue.has_text():
        return ()
    longest = max((len(line) for line in cue.text.split("\n")), default=0)
    if longest > style.max_chars:
        flags.append(FLAG_TOO_LONG)
    if cue.role == ROLE_LABEL and cue.pos is None:
        flags.append(FLAG_PLACEMENT)
    return tuple(flags)


def position_is_sane(pos: tuple[int, int], play_res: tuple[int, int]) -> bool:
    width, height = play_res
    x, y = pos
    return 0 <= x <= width and 0 <= y <= height


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def check_tags(tags: str) -> str | None:
    """None when override-tag text is safe to place inside `{...}`."""
    if not isinstance(tags, str):
        return "effects are not text"
    if "{" in tags or "}" in tags:
        return "effects contain ASS braces"
    if "\n" in tags or "\r" in tags or CONTROL_RE.search(tags):
        return "effects contain a line break or control character"
    if len(tags) > 500:
        return "effects longer than 500 characters"
    return None


def check_style_name(name: str) -> str | None:
    """None when a style name can sit in an ASS style row unchanged."""
    if not isinstance(name, str) or not name.strip():
        return "style name is empty"
    if len(name) > 64:
        return "style name longer than 64 characters"
    if any(ch in name for ch in ",\r\n{}[]"):
        return "style name contains a comma, bracket or line break"
    if name != name.strip():
        return "style name has leading or trailing space"
    return None


def check_style(spec: StyleSpec) -> str | None:
    """None when every non-numeric ASS style field is safe to write."""
    if any(ch in spec.font_name for ch in ",\r\n{}"):
        return "font name contains a comma, brace or line break"
    for label, value in (("primary", spec.primary_colour), ("outline", spec.outline_colour),
                         ("back", spec.back_colour)):
        if not COLOUR_RE.fullmatch(value or ""):
            return f"{label} colour is not &H followed by six or eight hex digits"
    return None


def style_line(name: str, spec: StyleSpec, size: int | None = None) -> str:
    resolved = int(size or spec.resolved_size())
    fields = [
        name, spec.font_name, str(resolved), spec.primary_colour, "&H000000FF",
        spec.outline_colour, spec.back_colour,
        "-1" if spec.bold else "0", "-1" if spec.italic else "0",
        "-1" if spec.underline else "0", "-1" if spec.strikeout else "0",
        str(int(spec.scale_x)), str(int(spec.scale_y)), f"{spec.spacing:g}",
        f"{spec.angle:g}", str(int(spec.border_style)),
        f"{spec.outline:g}", f"{spec.shadow:g}", str(int(spec.alignment)),
        str(int(spec.margin_lr)), str(int(spec.margin_lr)), str(int(spec.margin_v)), str(int(spec.encoding)),
    ]
    return "Style: " + ",".join(fields)


def escape_text(text: str) -> str:
    return text.replace("\n", "\\N")


def export_ass(draft: Draft) -> str:
    """The draft as one complete ASS document (UTF-8 text, LF line ends)."""
    problems: list[str] = []
    seen: set[str] = set()
    catalog = draft.style_catalog()
    for name, spec in catalog.items():
        name_reason = check_style_name(name)
        if name_reason is not None:
            problems.append(f"style {name!r}: {name_reason}")
        spec_reason = check_style(spec)
        if spec_reason is not None:
            problems.append(f"style {name!r}: {spec_reason}")
    for cue in draft.cues:
        if cue.id in seen:
            problems.append(f"{cue.id}: duplicate cue id")
            continue
        seen.add(cue.id)
        reason = check_text(cue.text)
        if reason is None and not cue.text.strip():
            reason = "empty text"
        if reason is not None:
            problems.append(f"{cue.id}: {reason}")
        tags_reason = check_tags(cue.tags)
        if tags_reason is not None:
            problems.append(f"{cue.id}: {tags_reason}")
        if cue.style and cue.style not in catalog:
            problems.append(f"{cue.id}: unknown style {cue.style!r}")
        if cue.end_cs < cue.start_cs:
            problems.append(f"{cue.id}: end before start")
        if cue.pos is not None and not position_is_sane(cue.pos, draft.play_res):
            problems.append(f"{cue.id}: position {cue.pos} outside {draft.play_res[0]}x{draft.play_res[1]}")
        if cue.role == ROLE_LABEL and cue.pos is None:
            problems.append(f"{cue.id}: label without a position")
    if not draft.cues:
        raise ExportError("the draft has no cues", problems)
    if problems:
        raise ExportError(f"{len(problems)} cue(s) cannot be exported safely", problems)

    width, height = draft.play_res
    lines = [
        "[Script Info]",
        "Title: Subtitle Agent draft",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: " + ", ".join(CANON_STYLE_FIELDS),
    ]
    for name, spec in catalog.items():
        lines.append(style_line(name, spec))
    lines += [
        "",
        "[Events]",
        "Format: " + ", ".join(CANON_EVENT_FIELDS),
    ]
    for cue in draft.cues:
        style = draft.style_name_for(cue)
        parts: list[str] = []
        if cue.pos is not None:
            parts.append(f"\\pos({int(cue.pos[0])},{int(cue.pos[1])})")
        if cue.tags.strip():
            parts.append(cue.tags.strip())
        prefix = "{" + "".join(parts) + "}" if parts else ""
        body = escape_text(cue.text.strip())
        lines.append(f"Dialogue: 0,{format_timestamp(cue.start_cs)},{format_timestamp(cue.end_cs)},"
                     f"{style},,0,0,0,,{prefix}{body}")
    return "\n".join(lines) + "\n"


def parse_export(text: str) -> AssSource:
    """Read an exported document back -- the exporter's own round-trip check."""
    return parse_ass_text(text, path="<export>")