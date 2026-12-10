"""Agent artifacts: draft checkpoints, the settings file, and export targets.

Where things live
    draft      `<project cache>/agent/<video>-<hash>/draft.json`. The cache is
               already pruned by `episode_cache` for episodes, which is the
               point: a draft is reproducible and may be discarded. A user's
               *approved* glossary is not kept here (see `glossary.py`).
    settings   `%LOCALAPPDATA%\\ocr-manager\\agent\\settings.json`, next to the
               logs, never inside a project folder.
    export     `<video dir>/agent/<tag>/<stem>.agent.<tag>.ass`.

Why the export has its own directory
    A suffix alone is not enough. OCR of `ep.agent.mp4` writes
    `ep.agent.en.ass`; a suffix-only agent target would be the same name for
    a *different* video. The `agent/` directory keeps the namespaces apart on
    every case-insensitive Windows filesystem, and a preflight refuses to
    replace a file the agent did not write.

Atomicity
    Every write goes to a uniquely named sibling, is flushed and fsynced, and
    is then `os.replace`d. An interrupted run leaves the previous checkpoint
    intact and at most one temp file, which the next write removes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass

from core.agent.model import (
    DEFAULT_CONNECTION_ID,
    DEFAULT_PRESET_ID,
    Connection,
    Draft,
    Preset,
    default_connection,
    default_preset,
)
from core.project.layout import ProjectLayout
from core.runtime.paths import data_dir

logger = logging.getLogger(__name__)

AGENT_DIRNAME = "agent"
DRAFT_FILENAME = "draft.json"
SETTINGS_FILENAME = "settings.json"
EXPORT_SUFFIX = ".agent"
_SAFE = re.compile(r"[^0-9A-Za-z._ -]+")


class DraftError(RuntimeError):
    pass


class ExportCollision(RuntimeError):
    def __init__(self, path: str):
        super().__init__(f"{path} already exists and was not written by the agent")
        self.path = path


@dataclass(frozen=True)
class AgentPaths:
    root: str
    draft_path: str
    export_dir: str
    export_path: str


def _safe_stem(name: str, limit: int = 40) -> str:
    stem = _SAFE.sub("_", os.path.splitext(os.path.basename(name))[0]).strip(" ._") or "video"
    return stem[:limit]


def _name_hash(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def paths_for(layout: ProjectLayout, video_name: str) -> AgentPaths:
    root = os.path.join(layout.cache_dir, AGENT_DIRNAME, f"{_safe_stem(video_name)}-{_name_hash(video_name)}")
    tag = layout.output_tag
    stem = _safe_stem(video_name)
    export_dir = os.path.join(layout.video_dir, AGENT_DIRNAME, tag)
    export_name = f"{stem}{EXPORT_SUFFIX}.{tag}.ass"
    return AgentPaths(root=root, draft_path=os.path.join(root, DRAFT_FILENAME),
                      export_dir=export_dir, export_path=os.path.join(export_dir, export_name))


# --------------------------------------------------------------------------
# Atomic text writes
# --------------------------------------------------------------------------

def atomic_write_text(path: str, text: str) -> None:
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=".agent-", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def save_draft(path: str, draft: Draft) -> None:
    draft.touch()
    atomic_write_text(path, json.dumps(draft.to_dict(), ensure_ascii=False, indent=1))


def load_draft(path: str) -> Draft | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("unreadable agent draft %s (%s)", path, exc)
        return None
    return Draft.from_dict(data)


def delete_draft(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.warning("could not delete the agent draft %s (%s)", path, exc)
        return False


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_preflight(path: str, draft: Draft) -> str:
    """"new", "replace" or raise `ExportCollision`.

    "replace" is only for a path this draft exported before *and* whose bytes
    still match the digest recorded then -- so a user's edit of the exported
    file is not silently thrown away.
    """
    folder = os.path.dirname(path)
    wanted = os.path.basename(path).casefold()
    if os.path.isdir(folder):
        for entry in os.listdir(folder):
            if entry.casefold() == wanted and entry != os.path.basename(path):
                raise ExportCollision(os.path.join(folder, entry))
    if not os.path.exists(path):
        return "new"
    try:
        with open(path, "rb") as handle:
            digest = _digest(handle.read())
    except OSError as exc:
        raise ExportCollision(path) from exc
    same_target = draft.exported_path and os.path.normcase(draft.exported_path) == os.path.normcase(path)
    if same_target and draft.exported_digest and digest == draft.exported_digest:
        return "replace"
    raise ExportCollision(path)


def publish_export(path: str, text: str, draft: Draft) -> str:
    """Write `text` to `path` atomically and record the digest on the draft."""
    mode = export_preflight(path, draft)
    atomic_write_text(path, text)
    with open(path, "rb") as handle:
        digest = _digest(handle.read())
    draft.exported_path = path
    draft.exported_digest = digest
    draft.status = "exported"
    logger.info("agent export %s (%s)", path, mode)
    return digest


# --------------------------------------------------------------------------
# Settings (connections + presets)
# --------------------------------------------------------------------------

@dataclass
class Settings:
    connections: list[Connection]
    presets: list[Preset]
    last_preset_id: str = DEFAULT_PRESET_ID

    def connection(self, ident: str) -> Connection | None:
        return next((connection for connection in self.connections if connection.id == ident), None)

    def preset(self, ident: str) -> Preset | None:
        return next((preset for preset in self.presets if preset.id == ident), None)


def settings_path(root: str | None = None) -> str:
    base = data_dir() if root is None else root
    return os.path.join(str(base), AGENT_DIRNAME, SETTINGS_FILENAME)


def default_settings() -> Settings:
    return Settings(connections=[default_connection()], presets=[default_preset()])


def load_settings(path: str | None = None) -> Settings:
    path = settings_path() if path is None else path
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return default_settings()
    except (OSError, ValueError) as exc:
        logger.warning("unreadable agent settings %s (%s): using defaults", path, exc)
        return default_settings()
    if not isinstance(data, dict):
        return default_settings()
    connections = [connection for connection in
                   (Connection.from_dict(row) for row in data.get("connections", [])) if connection]
    presets = [preset for preset in
               (Preset.from_dict(row) for row in data.get("presets", [])) if preset]
    if not connections:
        connections = [default_connection()]
    if not presets:
        presets = [default_preset()]
    last = str(data.get("last_preset_id") or "")
    if not any(preset.id == last for preset in presets):
        last = presets[0].id
    return Settings(connections=connections, presets=presets, last_preset_id=last)


def save_settings(settings: Settings, path: str | None = None) -> None:
    path = settings_path() if path is None else path
    payload = {
        "version": 1,
        "connections": [connection.to_dict() for connection in settings.connections],
        "presets": [preset.to_dict() for preset in settings.presets],
        "last_preset_id": settings.last_preset_id,
    }
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=1))