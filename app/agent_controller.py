"""`AgentController`: the one Qt object the Subtitle Agent views talk to.

It owns the bound file, the draft, the presets/connections file and the
background runner. Like `ProjectController` it mutates its model on the GUI
thread only and receives worker events through a `SimpleQueue` drained by a
timer; unlike it, it never writes the OCR project, its review state or its
output.

Lifecycle
    bind(name)        attach to one video of the open project
    start()           submit an `AgentJob` (resume or fresh)
    cancel()          cooperative, keeps completed batches
    export()          validate, write a separate ASS, record its digest
    discard()         delete the checkpoint and go back to "ready"

Staleness
    A draft records the source ASS digest it was built from. If OCR installs
    a new file, `source_stale()` turns true and the view says so; starting a
    run then refreshes from the new source instead of attaching old edits.
"""
from __future__ import annotations

import logging
import os
import queue
import time
import uuid
from typing import Callable

from PySide6.QtCore import QObject, QTimer, Signal

from core.agent import ass_io, glossary, novel, prompt, store
from core.agent.job import AgentJob, AgentRequest
from core.agent.model import (
    FLAG_PLACEMENT,
    FLAG_TOO_LONG,
    ROLE_DIALOGUE,
    ROLE_LABEL,
    STATUS_DRAFT,
    STATUS_EXPORTED,
    STATUS_READY,
    TERM_APPROVED,
    TERM_LOCKED,
    TERM_REJECTED,
    Connection,
    Cue,
    Draft,
    Preset,
    Term,
)
from core.agent.provider import AnthropicProvider, OpenAICompatibleProvider
from core.agent.runner import AgentRunner
from core.agent.secrets import SecretError, get_key, key_source, save_key as store_key
from core.jobs.runner import JobEvent
from core.project.layout import layout_of

logger = logging.getLogger(__name__)

DRAIN_INTERVAL_MS = 50
SAVE_DEBOUNCE_MS = 700
SOURCE_MISSING = "No finished OCR subtitles for this file yet."


def default_provider(connection: Connection, key: str):
    """The adapter matching `Connection.protocol`, so the setting alone picks
    the wire format."""
    if connection.protocol == "anthropic":
        return AnthropicProvider(connection, key)
    return OpenAICompatibleProvider(connection, key)


class AgentController(QObject):
    bound_changed = Signal()            # bound file/source/draft object replaced
    draft_changed = Signal()            # cue/glossary/style values changed
    run_changed = Signal()              # running, status or progress text changed
    progress_changed = Signal(float, str)
    failed = Signal(str)                # a user-facing problem
    notified = Signal(str)              # a short confirmation
    exported = Signal(str)
    settings_changed = Signal()
    frame_ready = Signal(str, float)    # file, time: the controller has pixels

    def __init__(self, controller, parent: QObject | None = None, *,
                 runner_factory: Callable[[Callable[[JobEvent], None]], object] | None = None,
                 provider_factory: Callable[[Connection, str], object] | None = None,
                 secrets_store=None, settings_path: str | None = None,
                 require_key: bool = True):
        super().__init__(parent)
        self._controller = controller
        self._events: queue.SimpleQueue[JobEvent] = queue.SimpleQueue()
        self._runner = (runner_factory or AgentRunner)(self._events.put)
        self._provider_factory = provider_factory or default_provider
        self._secrets = secrets_store
        self._require_key = require_key
        self._settings_path = settings_path
        self._name: str | None = None
        self._paths: store.AgentPaths | None = None
        self._draft: Draft | None = None
        self._source_path = ""
        self._source_error = ""
        self._running = False
        self._run_job_id = 0
        self._run_id = ""
        self._progress = 0.0
        self._phase = ""
        self._settings = store.load_settings(settings_path)
        self._dirty = False

        self._drain_timer = QTimer(self)
        self._drain_timer.setInterval(DRAIN_INTERVAL_MS)
        self._drain_timer.timeout.connect(self.drain_events)
        self._drain_timer.start()
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DEBOUNCE_MS)
        self._save_timer.timeout.connect(self._save_now)

        for signal in (controller.project_opened, controller.project_closed):
            signal.connect(lambda *_args: self.unbind())
        controller.run_changed.connect(self._on_run_changed)
        controller.file_changed.connect(self._on_file_changed)
        controller.frame_ready.connect(self.frame_ready)

    # --- binding -----------------------------------------------------------

    def project(self):
        return self._controller.project

    def name(self) -> str | None:
        return self._name

    def draft(self) -> Draft | None:
        return self._draft

    def is_bound(self) -> bool:
        return self._name is not None and self._paths is not None

    def is_running(self) -> bool:
        return self._running

    def progress(self) -> float:
        return self._progress

    def phase(self) -> str:
        return self._phase

    def source_path(self) -> str:
        return self._source_path

    def video_path(self) -> str:
        if not self._name:
            return ""
        try:
            return self._controller.video_path(self._name) or ""
        except Exception:                               # noqa: BLE001 - no project
            return ""

    def source_error(self) -> str:
        return self._source_error

    def has_source(self) -> bool:
        return bool(self._source_path) and os.path.isfile(self._source_path)

    def source_stale(self) -> bool:
        draft = self._draft
        if draft is None or not draft.source_digest or not self.has_source():
            return False
        try:
            digest = ass_io.read_ass(self._source_path).digest
        except ass_io.AssError:
            return True
        return digest != draft.source_digest

    # --- frames ------------------------------------------------------------

    def duration(self) -> float:
        """The bound video's duration, or 0 when the project has not read it."""
        if not self._name:
            return 0.0
        try:
            return float(self._controller.entry(self._name).media.duration or 0.0)
        except Exception:                                   # noqa: BLE001 - no project
            return 0.0

    def frame(self, seconds: float):
        if not self._name:
            return None
        try:
            return self._controller.frame(self._name, max(0.0, float(seconds)))
        except Exception:                                   # noqa: BLE001 - no project
            return None

    def request_frames(self, times: list[float]) -> None:
        if not self._name:
            return
        try:
            self._controller.request_frames(self._name, [max(0.0, float(t)) for t in times])
        except Exception:                                   # noqa: BLE001 - no project
            pass

    def frame_pending(self, seconds: float) -> bool:
        if not self._name:
            return False
        try:
            return bool(self._controller.frame_pending(self._name, max(0.0, float(seconds))))
        except Exception:                                   # noqa: BLE001 - no project
            return False

    def frame_unavailable(self, seconds: float) -> bool:
        if not self._name:
            return False
        try:
            return bool(self._controller.frame_unavailable(self._name, max(0.0, float(seconds))))
        except Exception:                                   # noqa: BLE001 - no project
            return False

    def counts(self) -> dict[str, int]:
        return self._draft.counts() if self._draft is not None else {
            "cues": 0, "dialogue": 0, "labels": 0, "issues": 0, "untranslated": 0}

    def bind(self, name: str | None = None) -> bool:
        """Attach to one video; False when there is nothing to bind."""
        project = self._controller.project
        if project is None:
            return False
        name = name or self._controller.episode_name() or (self._controller.names() or [None])[0]
        if not name or name not in project.files:
            return False
        layout = layout_of(project)
        paths = store.paths_for(layout, name)
        if self._dirty:
            self._save_now()
        self._name = name
        self._paths = paths
        self._source_error = ""
        self._progress = 0.0
        self._phase = ""
        draft = store.load_draft(paths.draft_path)
        if draft is not None and (draft.video_name != name or draft.project_key not in ("", layout.config_path)):
            draft = None                                    # another project's or file's checkpoint
        self._draft = draft
        self._source_path = draft.source_path if draft is not None and draft.source_path else self._output_path(name)
        if draft is None:
            self._draft = self._ready_draft(name)
        elif not self.has_source() and draft.imported:
            self._source_error = "The imported ASS is no longer at that path."
        elif not self.has_source() and not draft.imported:
            self._source_error = SOURCE_MISSING
        self.bound_changed.emit()
        return True

    def unbind(self) -> None:
        if self._dirty:
            self._save_now()
        self._name = None
        self._paths = None
        self._draft = None
        self._source_path = ""
        self.bound_changed.emit()

    def refresh(self) -> None:
        """Re-read the source after a run, and keep an existing draft."""
        if not self.is_bound():
            return
        output = self._output_path(self._name)
        if not self.has_source() and output:
            self._source_path = output
            self._source_error = ""
        elif self._draft is None and output:
            self._draft = self._ready_draft(self._name)
        self.bound_changed.emit()

    def _output_path(self, name: str) -> str:
        try:
            path = self._controller.output_path(name)
        except Exception:                                   # noqa: BLE001 - no project
            return ""
        return path if os.path.isfile(path) else ""

    def _ready_draft(self, name: str) -> Draft | None:
        path = self._output_path(name)
        if not path:
            self._source_error = SOURCE_MISSING
            return None
        try:
            source = ass_io.read_ass(path)
        except ass_io.AssError as exc:
            self._source_error = f"The OCR output could not be read: {exc}"
            return None
        project = self._controller.project
        return Draft(
            project_key=layout_of(project).config_path if project is not None else "",
            video_name=name, source_path=path, source_digest=source.digest,
            play_res=source.play_res, cues=source.to_cues(), status=STATUS_READY,
        )

    def _on_run_changed(self) -> None:
        """A run started, progressed or ended. Only a finished run can have
        produced the source ASS, so do not rebuild the draft on every tick."""
        if not self.is_bound():
            return
        snapshot = self._controller.run_snapshot()
        if snapshot is not None and not snapshot.finished:
            return
        self.refresh()

    def _on_file_changed(self, name: str) -> None:
        if self.is_bound() and name == self._name and self._draft is None:
            self.refresh()

    # --- source import -----------------------------------------------------

    def import_source(self, path: str) -> bool:
        """Use an existing ASS for this video (for example one written before
        the agent existed). The import is recorded on the draft; nothing is
        copied or modified."""
        if not self.is_bound():
            return False
        try:
            source = ass_io.read_ass(path)
        except ass_io.AssError as exc:
            self.failed.emit(f"That file is not a usable ASS: {exc}")
            return False
        project = self._controller.project
        draft = Draft(
            project_key=layout_of(project).config_path if project is not None else "",
            video_name=self._name, source_path=os.path.abspath(path),
            source_digest=source.digest, imported=True, play_res=source.play_res,
            cues=source.to_cues(), status=STATUS_READY,
        )
        self._draft = draft
        self._source_path = draft.source_path
        self._source_error = ""
        self._persist()
        self.bound_changed.emit()
        self.notified.emit("Imported ASS for review")
        return True

    # --- settings ----------------------------------------------------------

    def settings(self) -> store.Settings:
        return self._settings

    def presets(self) -> list[Preset]:
        return list(self._settings.presets)

    def connections(self) -> list[Connection]:
        return list(self._settings.connections)

    def preset(self, preset_id: str | None = None) -> Preset | None:
        return self._settings.preset(preset_id or self._settings.last_preset_id)

    def connection(self, connection_id: str | None = None) -> Connection | None:
        preset = self.preset()
        return self._settings.connection(connection_id or (preset.connection_id if preset else ""))

    def set_last_preset(self, preset_id: str) -> None:
        if self._settings.preset(preset_id) is None:
            return
        self._settings.last_preset_id = preset_id
        store.save_settings(self._settings, self._settings_path)
        self.settings_changed.emit()

    def save_settings(self, settings: store.Settings) -> None:
        self._settings = settings
        store.save_settings(settings, self._settings_path)
        self.settings_changed.emit()
        self.run_changed.emit()

    def key_status(self, credential_id: str) -> str:
        return key_source(credential_id, self._secrets)

    def language_choices(self) -> list[tuple[str, str]]:
        """(tag, display name) for the target-language selector."""
        names = dict(prompt.LANGUAGE_NAMES)
        for tag in ("zh", "zh-Hant", "en", "ja", "ko"):
            names.setdefault(tag, tag)
        return sorted(((tag, name) for tag, name in names.items()), key=lambda pair: pair[1].casefold())

    def provider_for(self, connection: Connection):
        return self._provider_factory(connection, get_key(connection.credential_id, self._secrets) or "")

    def save_key(self, credential_id: str, key: str) -> bool:
        try:
            store_key(credential_id, key, self._secrets)
        except SecretError as exc:
            self.failed.emit(str(exc))
            return False
        self.notified.emit("API key saved")
        self.settings_changed.emit()
        return True

    # --- run ---------------------------------------------------------------

    def start(self, *, preset_id: str | None = None, restart: bool = False) -> bool:
        if not self.is_bound() or self._running:
            return False
        # A pending debounce must land before the worker takes over the
        # checkpoint file, or the timer could write the pre-edit draft after
        # the job has already saved its first batch.
        self._save_timer.stop()
        self._save_now()
        if not self.has_source():
            self.failed.emit(self._source_error or SOURCE_MISSING)
            return False
        preset = self.preset(preset_id)
        if preset is None:
            self.failed.emit("Choose a preset in Subtitle Agent setup.")
            return False
        connection = self._settings.connection(preset.connection_id)
        if connection is None:
            self.failed.emit("That preset has no provider connection. Add one in Agent setup.")
            return False
        key = get_key(connection.credential_id, self._secrets)
        if not key and self._require_key:
            self.failed.emit("Add an API key for this connection in Agent setup.")
            return False
        if self.source_stale() and self._draft is not None and self._draft.is_usable():
            logger.info("agent: source changed; starting from the new file")
            restart = True
        try:
            source_digest = ass_io.read_ass(self._source_path).digest if self.has_source() else ""
        except ass_io.AssError as exc:
            self.failed.emit(f"The source ASS could not be read: {exc}")
            return False

        draft = self._draft
        resume = bool(draft is not None and draft.is_usable() and not restart
                      and draft.status in (STATUS_DRAFT, STATUS_EXPORTED)
                      and draft.source_digest == source_digest and source_digest)
        if not resume:
            draft = None
        previous = self._draft
        self._run_id = uuid.uuid4().hex
        project = self._controller.project
        base = layout_of(project) if project is not None else None
        request = AgentRequest(
            source_path=self._source_path,
            draft_path=self._paths.draft_path,
            project_dir=base.video_dir if base is not None else "",
            project_key=base.config_path if base is not None else "",
            video_name=self._name,
            preset=preset,
            connection=connection,
            provider=self._provider_factory(connection, key or ""),
            series_glossary_path=glossary.series_glossary_path(
                base.video_dir if base is not None else ""),
            source_digest=source_digest,
            run_id=self._run_id,
            novel_path=previous.novel.path if previous is not None else "",
            novel_enabled=previous.novel.enabled if previous is not None else False,
            source_lang=preset.source_lang,
            target_lang=preset.target_lang,
            base_draft=(self._draft if self._draft is not None and self._draft.source_digest == source_digest
                        else None),
            resume=resume,
        )
        job = AgentJob(request)
        try:
            self._run_job_id = self._runner.submit(job)
        except Exception as exc:                            # noqa: BLE001 - reported, not raised
            self.failed.emit(str(exc))
            return False
        self._running = True
        self._progress = 0.0
        self._phase = "Starting"
        self.run_changed.emit()
        return True

    def cancel(self) -> None:
        if not self._running:
            return
        self._phase = "Cancelling…"
        self.run_changed.emit()
        cancel_all = getattr(self._runner, "cancel_all", None)
        if callable(cancel_all):
            cancel_all()

    def drain_events(self) -> None:
        for _ in range(200):
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            if event.job_id and self._run_job_id and event.job_id != self._run_job_id:
                continue
            try:
                self._handle_event(event)
            except Exception:                               # noqa: BLE001 - one bad event must not stop the drain
                logger.exception("could not handle agent event %r", event.type)

    def _handle_event(self, event: JobEvent) -> None:
        if event.type == "progress":
            self._progress = float(event.progress or 0.0)
            self._phase = event.message or self._phase
            self.progress_changed.emit(self._progress, self._phase)
            return
        if event.type == "log":
            logger.debug("agent: %s", event.message.strip())
            return
        if event.type == "agent_checkpoint":
            result = event.result if isinstance(event.result, dict) else {}
            path = str(result.get("path") or "")
            if path and self._paths is not None and os.path.normcase(path) == os.path.normcase(self._paths.draft_path):
                loaded = store.load_draft(path)
                if loaded is not None:
                    self._draft = loaded
                    self.draft_changed.emit()
            return
        if event.type == "finished":
            self._load_checkpoint()
            self._running = False
            self._progress = 1.0
            self._phase = "Draft ready"
            self.run_changed.emit()
            self.notified.emit("Draft ready to review")
            return
        if event.type == "failed":
            self._load_checkpoint()
            self._running = False
            self._phase = "Failed"
            self.run_changed.emit()
            first = (event.error or "the agent run failed").strip().splitlines()[0]
            self.failed.emit(first)
            return
        if event.type == "cancelled":
            self._load_checkpoint()
            self._running = False
            self._phase = "Cancelled — completed batches kept"
            self.run_changed.emit()
            self.notified.emit("Run cancelled; completed batches were kept")
            return

    def _load_checkpoint(self) -> None:
        if self._paths is None:
            return
        loaded = store.load_draft(self._paths.draft_path)
        if loaded is not None:
            self._draft = loaded
            self.draft_changed.emit()

    # --- cues --------------------------------------------------------------

    def cue(self, cue_id: str) -> Cue | None:
        return self._draft.cue(cue_id) if self._draft is not None else None

    def set_cue_text(self, cue_id: str, text: str) -> bool:
        cue = self.cue(cue_id)
        if cue is None or cue.locked:
            return False
        text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        if "{" in text or "}" in text:
            self.failed.emit("Subtitle text cannot contain { or }.")
            return False
        reason = ass_io.check_text(text)
        if reason is not None:
            self.failed.emit(f"That text cannot be used: {reason}")
            return False
        cue.text = text.strip()
        cue.edited = True
        self._reflag(cue)
        self._mark_dirty()
        self.draft_changed.emit()
        return True

    def set_cue_locked(self, cue_id: str, locked: bool) -> None:
        cue = self.cue(cue_id)
        if cue is None:
            return
        cue.locked = bool(locked)
        self._mark_dirty()
        self.draft_changed.emit()

    def set_cue_role(self, cue_id: str, role: str) -> None:
        cue = self.cue(cue_id)
        if cue is None or cue.locked or role not in (ROLE_DIALOGUE, ROLE_LABEL):
            return
        if role == ROLE_LABEL and cue.pos is None:
            self.failed.emit("A label needs a position; drag its marker on the preview first.")
            return
        cue.role = role
        cue.edited = True
        self._reflag(cue)
        self._mark_dirty()
        self.draft_changed.emit()

    def set_cue_pos(self, cue_id: str, x: int, y: int) -> None:
        cue = self.cue(cue_id)
        draft = self._draft
        if cue is None or draft is None or cue.locked:
            return
        if not ass_io.position_is_sane((int(x), int(y)), draft.play_res):
            return
        cue.pos = (int(x), int(y))
        if cue.role == ROLE_LABEL:
            cue.flags = tuple(flag for flag in cue.flags if flag != FLAG_PLACEMENT)
        cue.edited = True
        self._mark_dirty()
        self.draft_changed.emit()

    def clear_cue_pos(self, cue_id: str) -> None:
        cue = self.cue(cue_id)
        if cue is None or cue.locked:
            return
        cue.pos = None
        cue.edited = True
        self._reflag(cue)
        self._mark_dirty()
        self.draft_changed.emit()

    def set_cue_style(self, cue_id: str, name: str) -> None:
        cue = self.cue(cue_id)
        draft = self._draft
        if cue is None or draft is None or cue.locked:
            return
        name = (name or "").strip()
        if name and name not in draft.style_catalog():
            return
        cue.style = name
        cue.edited = True
        self._mark_dirty()
        self.draft_changed.emit()

    def set_cue_tags(self, cue_id: str, tags: str) -> bool:
        cue = self.cue(cue_id)
        if cue is None or cue.locked:
            return False
        reason = ass_io.check_tags(tags or "")
        if reason is not None:
            self.failed.emit(f"Those effects cannot be used: {reason}")
            return False
        cue.tags = (tags or "").strip()
        cue.edited = True
        self._mark_dirty()
        self.draft_changed.emit()
        return True

    def style_names(self) -> list[str]:
        return list(self._draft.style_catalog()) if self._draft is not None else ["Default", "Label"]

    def style_spec(self, name: str):
        return self._draft.style_catalog().get(name) if self._draft is not None else None

    def set_style(self, name: str | None = None, *, max_chars: int | None = None,
                  **changes) -> None:
        """Edit the base style, or one named style when `name` is given.

        `set_style(font_name=...)` keeps its old meaning for the two built-in
        styles; a name edits (or creates) a style in `draft.styles`. `max_chars`
        is always a draft-wide review threshold, not a style field.
        """
        if self._draft is None:
            return
        if name is not None:
            name = (name or "").strip()
            reason = ass_io.check_style_name(name)
            if reason is not None:
                self.failed.emit(f"That style name cannot be used: {reason}")
                return
        if max_chars is not None:
            self._draft.style = self._draft.style.with_changes(max_chars=int(max_chars))
        if name is None:
            candidate = self._draft.style.with_changes(**changes)
            reason = ass_io.check_style(candidate)
            if reason is not None:
                self.failed.emit(f"That style cannot be used: {reason}")
                return
            self._draft.style = candidate
        else:
            current = self._draft.style_catalog().get(name, self._draft.style)
            candidate = current.with_changes(**changes)
            reason = ass_io.check_style(candidate)
            if reason is not None:
                self.failed.emit(f"That style cannot be used: {reason}")
                return
            self._draft.styles[name] = candidate
        for cue in self._draft.cues:
            self._reflag(cue)
        self._mark_dirty()
        self.draft_changed.emit()

    def remove_style(self, name: str) -> None:
        draft = self._draft
        if draft is None or name in ("Default", "Label"):
            return
        draft.styles.pop(name, None)
        for cue in draft.cues:
            if cue.style == name:
                cue.style = ""
        self._mark_dirty()
        self.draft_changed.emit()

    def _reflag(self, cue: Cue) -> None:
        draft = self._draft
        if draft is None:
            return
        flags: list[str] = []
        if cue.has_text():
            longest = max((len(line) for line in cue.text.split("\n")), default=0)
            if longest > draft.style.max_chars:
                flags.append(FLAG_TOO_LONG)
        if cue.role == ROLE_LABEL and cue.pos is None:
            flags.append(FLAG_PLACEMENT)
        keep = tuple(flag for flag in cue.flags if flag in ("term", "meaning"))
        cue.flags = tuple(dict.fromkeys((*flags, *keep)))

    # --- glossary ----------------------------------------------------------

    def set_term(self, source: str, target: str | None = None, status: str | None = None) -> None:
        draft = self._draft
        if draft is None:
            return
        term = next((item for item in draft.glossary if item.source == source), None)
        if term is None:
            return
        if target is not None:
            term.target = target.strip()
        if status in (TERM_APPROVED, TERM_LOCKED, TERM_REJECTED):
            term.status = status
        term.origin = "user" if term.origin == "agent" else term.origin
        if term.status in (TERM_APPROVED, TERM_LOCKED):
            self._save_series(draft)
        self._mark_dirty()
        self.draft_changed.emit()

    def add_term(self, source: str, target: str) -> bool:
        draft = self._draft
        source, target = (source or "").strip(), (target or "").strip()
        if draft is None or not source:
            return False
        if any(term.source == source for term in draft.glossary):
            self.failed.emit("That term is already in the glossary.")
            return False
        draft.glossary = glossary.merge_glossary(draft.glossary, [
            Term(source=source, target=target, status=TERM_LOCKED, kind="term", origin="user")])
        self._save_series(draft)
        self._mark_dirty()
        self.draft_changed.emit()
        return True

    def remove_term(self, source: str) -> None:
        if self._draft is None:
            return
        self._draft.glossary = [term for term in self._draft.glossary if term.source != source]
        self._mark_dirty()
        self.draft_changed.emit()

    def series_glossary_path(self) -> str:
        project = self._controller.project
        if project is None:
            return ""
        return glossary.series_glossary_path(layout_of(project).video_dir)

    def _save_series(self, draft: Draft) -> None:
        path = self.series_glossary_path()
        if not path:
            return
        try:
            glossary.save_series_glossary(path, draft.glossary)
        except OSError as exc:
            logger.warning("could not save the series glossary: %s", exc)
            self.failed.emit(f"Could not save the series glossary: {exc}")

    # --- novel -------------------------------------------------------------

    def attach_novel(self, path: str) -> bool:
        draft = self._draft
        if draft is None:
            return False
        try:
            book = novel.load(path)
        except novel.NovelError as exc:
            self.failed.emit(f"That novel could not be read: {exc}")
            return False
        draft.novel = novel.NovelRef(path=book.path, digest=book.digest, chars=book.chars,
                                     enabled=draft.novel.enabled, excerpts=0)
        self._mark_dirty()
        self.draft_changed.emit()
        self.notified.emit(f"Novel attached ({book.chars:,} characters)")
        return True

    def set_novel_enabled(self, enabled: bool) -> None:
        if self._draft is None:
            return
        self._draft.novel.enabled = bool(enabled)
        self._mark_dirty()
        self.draft_changed.emit()

    def novel_preview(self, limit: int = 4) -> list[dict]:
        draft = self._draft
        if draft is None or not draft.novel.path or not os.path.isfile(draft.novel.path):
            return []
        try:
            book = novel.load(draft.novel.path)
        except novel.NovelError:
            return []
        terms = [term.source for term in draft.glossary[:40]]
        return [excerpt.to_dict() for excerpt in book.search(terms, limit=limit)]

    # --- export / discard --------------------------------------------------

    def export(self) -> bool:
        draft = self._draft
        if draft is None or not draft.is_usable():
            self.failed.emit("There is nothing to export yet.")
            return False
        if self._paths is None:
            return False
        try:
            text = ass_io.export_ass(draft)
            ass_io.parse_export(text)                       # round-trip before publishing
            store.publish_export(self._paths.export_path, text, draft)
        except ass_io.ExportError as exc:
            detail = "\n".join(exc.problems[:6])
            self.failed.emit(f"{exc}\n{detail}" if detail else str(exc))
            return False
        except store.ExportCollision as exc:
            self.failed.emit(f"{exc.path} already exists and was not written by the agent. "
                             "Move it aside, or export after renaming it.")
            return False
        except OSError as exc:
            self.failed.emit(f"Could not write the export: {exc}")
            return False
        self._persist(immediate=True)
        self.bound_changed.emit()
        self.exported.emit(draft.exported_path)
        self.notified.emit(f"Exported {os.path.basename(draft.exported_path)}")
        return True

    def discard(self) -> None:
        if self._running:
            self.cancel()
        if self._paths is not None:
            store.delete_draft(self._paths.draft_path)
        self._draft = self._ready_draft(self._name) if self._name else None
        self._dirty = False
        self.bound_changed.emit()

    def export_path(self) -> str:
        return self._paths.export_path if self._paths is not None else ""

    def draft_path(self) -> str:
        return self._paths.draft_path if self._paths is not None else ""

    # --- saving ------------------------------------------------------------

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._save_timer.start()

    def _save_now(self) -> None:
        if self._dirty and self._draft is not None and self._paths is not None:
            try:
                store.save_draft(self._paths.draft_path, self._draft)
                self._dirty = False
            except OSError as exc:
                logger.warning("could not save the agent draft: %s", exc)

    def _persist(self, *, immediate: bool = False) -> None:
        if immediate:
            self._dirty = True
            self._save_now()
        else:
            self._mark_dirty()

    # --- shutdown ----------------------------------------------------------

    def shutdown(self, timeout: float = 3.0) -> None:
        self._save_timer.stop()
        self._save_now()
        self._drain_timer.stop()
        try:
            self._runner.shutdown(timeout)
        except Exception:                                   # noqa: BLE001 - closing must not raise
            logger.exception("agent runner shutdown failed")