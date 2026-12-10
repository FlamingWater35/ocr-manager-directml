"""The Subtitle Agent page: a workbench page, not a separate application.

The page follows the review workbench's own composition -- one stage head,
a stage, and a fixed-width inspector -- so moving between reviewing the OCR
and reviewing a translation does not change the shape of the window. The top
bar, the queue rail and the activity strip stay exactly where they are; the
agent only replaces the stage and the inspector.

Two states, one page
    With no usable source the stage is an empty state: what to do next, and
    the provider's status. With a draft the stage is the picture above the
    cue list, and the inspector is the selected cue. There is no setup bar
    across the top and no second header: setup lives in a dialog, the novel
    lives in the inspector, and the draft's own actions sit in the stage
    head where every other tab's toolbar sits.

The page never touches `core`. It talks to `AgentController`, which owns the
draft, the settings and the runner.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.agent_controller import SOURCE_MISSING
from app.theme import tokens
from app.views.agent.common import muted_label, text_label
from app.views.agent.cues import CuePanel
from app.views.agent.frames import FrameStrip
from app.views.agent.inspector import AgentInspector
from app.views.agent.preview import AgentPreview
from app.views.agent.settings import AgentSettingsDialog
from app.views.banner import Banner
from app.widgets.base import Badge, Button, ElidedLabel, ProgressBar, repolish

NOTICE_MS = 8000
EMPTY_WIDTH = 600                   # mockup px, like the open-folder empty state


def draft_state(draft) -> tuple[str, str]:
    """(badge text, badge tone) for a draft, in the workbench's vocabulary."""
    if draft is None:
        return "No source", "default"
    if draft.status == "running":
        return "Working", "warn"
    if draft.status == "failed":
        return "Failed", "bad"
    if draft.status == "exported":
        return "Exported", "good"
    if draft.is_usable():
        return "Draft", "warn"
    return "No source", "default"


class AgentEmptyState(QWidget):
    """What the stage says when there is nothing to edit yet.

    The same shape as the open-folder state: a headline, one honest sentence
    about why there is nothing, the next action in amber, and the secondary
    path beside it. The provider status is a footnote with its own way in,
    because a missing key is the most likely reason the amber button cannot
    work yet -- and it must be visible before the user presses it.
    """

    import_requested = Signal()
    review_requested = Signal()
    setup_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("AgentEmpty")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(tokens.px(24), tokens.px(24), tokens.px(24), tokens.px(24))
        layout.setSpacing(tokens.px(10))
        layout.addStretch(1)
        self.title = text_label("No subtitles to edit yet", size=tokens.pt(19), weight=650,
                                center=True, wrap=True)
        self.title.setObjectName("AgentEmptyTitle")
        self.body = muted_label("", size=tokens.FONT_SIZE_BODY, wrap=True, center=True)
        self.body.setFixedWidth(tokens.px(EMPTY_WIDTH))
        self.body.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.error = text_label("", color=tokens.WARN, size=tokens.FONT_SIZE_SM, wrap=True,
                                center=True)
        self.error.setFixedWidth(tokens.px(EMPTY_WIDTH))
        self.error.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.error.hide()
        for widget in (self.title, self.body, self.error):
            layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignHCenter)

        buttons = QHBoxLayout()
        buttons.setSpacing(tokens.px(8))
        buttons.addStretch(1)
        self.review_button = Button("Open review", "primary")
        self.import_button = Button("Import ASS…")
        self.setup_button = Button("Set up provider")
        self.review_button.clicked.connect(self.review_requested)
        self.import_button.clicked.connect(self.import_requested)
        self.setup_button.clicked.connect(self.setup_requested)
        for button in (self.review_button, self.import_button, self.setup_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.provider = muted_label("", size=tokens.FONT_SIZE_XS, wrap=True, center=True)
        self.provider.setFixedWidth(tokens.px(EMPTY_WIDTH))
        self.provider.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.provider, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)

    def set_state(self, body: str, error: str, provider: str,
                  primary: str = "review") -> None:
        self.body.setText(body)
        self.error.setText(error)
        self.error.setVisible(bool(error))
        self.provider.setText(provider)
        buttons = {"review": self.review_button,
                   "setup": self.setup_button,
                   "import": self.import_button}
        for name, button in buttons.items():
            button.set_variant("primary" if name == primary else "ghost")


class AgentView(QWidget):
    back_requested = Signal()
    open_review_requested = Signal()

    def __init__(self, agent, parent: QWidget | None = None, *, animated: bool = True):
        super().__init__(parent)
        self.setObjectName("AgentPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._agent = agent
        self._animated = animated
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(lambda: self._set_notice(""))
        self._build()
        self._connect()
        self.refresh()

    # --- construction ------------------------------------------------------

    def _build(self) -> None:
        self.head = self._build_head()
        self.banner = Banner()
        self.workspace = self._build_workspace()
        self.setup = AgentEmptyState()
        self.body = QStackedWidget()
        self.body.setObjectName("AgentBody")
        self.body.addWidget(self.setup)
        self.body.addWidget(self.workspace)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.head)
        layout.addWidget(self.banner)
        layout.addWidget(self.body, 1)

    def _build_head(self) -> QWidget:
        head = QWidget()
        head.setObjectName("AgentHead")
        head.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        column = QVBoxLayout(head)
        column.setContentsMargins(tokens.px(12), tokens.px(9), tokens.px(12), tokens.px(8))
        column.setSpacing(tokens.px(6))

        identity = QHBoxLayout()
        identity.setSpacing(tokens.px(8))
        self.back_button = Button("Back to review", "ghost", small=True)
        self.back_button.setToolTip("Back to the review tabs (Esc)")
        self.scope_label = QLabel("SUBTITLE AGENT")
        self.scope_label.setObjectName("AgentScope")
        self.file_label = ElidedLabel(mode=Qt.TextElideMode.ElideMiddle)
        self.file_label.setObjectName("AgentFile")
        self.file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.file_label.setMinimumWidth(0)
        self.state_badge = Badge("No source", "default")
        identity.addWidget(self.back_button)
        identity.addSpacing(tokens.px(4))
        identity.addWidget(self.scope_label)
        identity.addWidget(self.file_label, 1)
        identity.addWidget(self.state_badge)
        identity.addStretch(0)
        self.setup_button = Button("Setup", "ghost", small=True)
        self.setup_button.setToolTip("Provider connections, presets and the API key")
        self.import_button = Button("Import", "ghost", small=True)
        self.import_button.setToolTip("Review and translate an existing ASS file")
        identity.addWidget(self.setup_button)
        identity.addWidget(self.import_button)
        column.addLayout(identity)

        actions = QHBoxLayout()
        actions.setSpacing(tokens.px(6))
        self.source_label = QLabel("")
        self.source_label.setObjectName("AgentSource")
        self.source_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.source_label.setMinimumWidth(0)
        actions.addWidget(self.source_label, 1)
        self.preset_combo = QComboBox()
        self.preset_combo.setObjectName("AgentPresetCombo")
        self.preset_combo.setMinimumContentsLength(7)
        self.preset_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumWidth(tokens.px(150))
        self.target_label = QLabel("")
        self.target_label.setObjectName("AgentTarget")
        self.run_button = Button("Generate", "primary")
        self.run_button.setToolTip("Run the selected preset on this source")
        self.cancel_button = Button("Cancel", "ghost")
        self.cancel_button.hide()
        self.export_button = Button("Export")
        self.export_button.setToolTip("Write a separate .ass beside the video")
        self.open_export_button = Button("Folder", "ghost", small=True)
        self.open_export_button.setToolTip("Open the folder holding the exported file")
        self.open_export_button.hide()
        actions.addWidget(self.preset_combo)
        actions.addWidget(self.target_label)
        for button in (self.run_button, self.cancel_button, self.export_button,
                       self.open_export_button):
            actions.addWidget(button)
        column.addLayout(actions)

        progress = QHBoxLayout()
        progress.setSpacing(tokens.px(8))
        self.progress = ProgressBar()
        self.phase_label = muted_label("", size=tokens.FONT_SIZE_XS)
        progress.addWidget(self.progress, 1)
        progress.addWidget(self.phase_label, 0)
        self.progress_row = QWidget()
        self.progress_row.setLayout(progress)
        self.progress_row.setContentsMargins(0, 0, 0, 0)
        self.progress_row.hide()
        column.addWidget(self.progress_row)

        self.notice_label = QLabel("")
        self.notice_label.setObjectName("AgentNotice")
        self.notice_label.setWordWrap(True)
        self.notice_label.hide()
        column.addWidget(self.notice_label)
        return head

    def _build_workspace(self) -> QWidget:
        self.preview = AgentPreview(animated=self._animated)
        preview_box = QWidget()
        preview_box.setObjectName("AgentPreviewBox")
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(tokens.px(12), tokens.px(12), tokens.px(12), tokens.px(4))
        preview_layout.setSpacing(tokens.px(4))
        preview_layout.addWidget(self.preview, 1)
        self.frame_strip = FrameStrip(self._agent)
        self.frame_strip.setFixedHeight(tokens.px(86))
        preview_layout.addWidget(self.frame_strip)
        self.preview_hint = muted_label(
            "Select a cue to play it here. Drag the amber marker to move it; click a frame to seek.",
            size=tokens.FONT_SIZE_XS, wrap=True)
        preview_layout.addWidget(self.preview_hint)

        self.cues = CuePanel()
        self.inspector = AgentInspector(self._agent)
        self.inspector.setFixedWidth(tokens.INSPECTOR_WIDTH)

        stage = QWidget()
        stage.setObjectName("AgentStage")
        stage.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        stage_column = QVBoxLayout(stage)
        stage_column.setContentsMargins(0, 0, 0, 0)
        stage_column.setSpacing(0)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setObjectName("AgentStageSplit")
        split.addWidget(preview_box)
        split.addWidget(self.cues)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([tokens.px(430), tokens.px(270)])
        stage_column.addWidget(split, 1)

        body = QWidget()
        body.setObjectName("AgentWorkspace")
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(stage, 1)
        row.addWidget(self.inspector)
        return body

    def _connect(self) -> None:
        self.back_button.clicked.connect(self.back_requested)
        self.setup_button.clicked.connect(self.open_settings)
        self.import_button.clicked.connect(self.import_ass)
        self.setup.import_requested.connect(self.import_ass)
        self.setup.review_requested.connect(self.open_review_requested)
        self.setup.setup_requested.connect(self.open_settings)
        self.run_button.clicked.connect(self._on_run)
        self.cancel_button.clicked.connect(self._agent.cancel)
        self.export_button.clicked.connect(self._on_export)
        self.open_export_button.clicked.connect(self._open_export_folder)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self.cues.cue_selected.connect(self._on_cue_selected)
        self.cues.cue_activated.connect(self._on_cue_activated)
        self.preview.position_edited.connect(self._agent.set_cue_pos)
        self.frame_strip.seek_requested.connect(self.preview.seek)
        self.preview.player.seeked.connect(self.frame_strip.refresh)
        self._agent.bound_changed.connect(self.refresh)
        self._agent.draft_changed.connect(self.refresh_light)
        self._agent.run_changed.connect(self._on_run_changed)
        self._agent.progress_changed.connect(self._on_progress)
        self._agent.failed.connect(self._on_failed)
        self._agent.notified.connect(self._on_notified)
        self._agent.exported.connect(self._on_exported)
        self._agent.settings_changed.connect(self._reload_presets)

    # --- public ------------------------------------------------------------

    def bind(self, name: str) -> bool:
        # The inspector's debounce must land on the file it was typed in,
        # before AgentController.bind points the draft at another episode.
        self.inspector.flush()
        return self._agent.bind(name)

    def set_active(self, active: bool) -> None:
        self.preview.set_active(active)

    def shutdown(self) -> None:
        self.preview.shutdown()

    def open_settings(self) -> None:
        dialog = AgentSettingsDialog(self._agent, self)
        if dialog.exec():
            self._reload_presets()
            self.refresh()

    # --- refreshing --------------------------------------------------------

    def refresh(self) -> None:
        draft = self._agent.draft()
        name = self._agent.name() or ""
        self.file_label.set_full_text(name or "No file")
        self.file_label.setToolTip(name)
        self._reload_presets()
        self._sync_source_text()
        self._sync_preview_and_cues()
        self._sync_setup()
        self._sync_buttons()
        self.inspector.refresh()
        if draft is not None and draft.exported_path:
            self.open_export_button.show()
            self.export_button.setText("Export again")

    def refresh_light(self) -> None:
        self._sync_source_text()
        self._sync_preview_and_cues()
        self._sync_setup()
        self._sync_buttons()
        self.inspector.refresh()

    def _sync_source_text(self) -> None:
        draft = self._agent.draft()
        counts = self._agent.counts()
        if draft is None:
            error = self._agent.source_error()
            self.source_label.setText(error or "No source selected")
            self.source_label.setToolTip(error)
            self.setup.set_state(
                "Run OCR to make timed subtitles, or import an existing ASS file. "
                "The agent writes its own draft and never changes the OCR output.",
                error,
                self._provider_text())
            return
        where = "Imported" if draft.imported else "From OCR"
        source = os.path.basename(draft.source_path) if draft.source_path else "no file"
        stale = " · source changed" if self._agent.source_stale() else ""
        self.source_label.setText(
            f"{where} · {source} · {counts['cues']} cues · {counts['labels']} labels · "
            f"{counts['issues']} flagged{stale}")
        self.source_label.setToolTip(draft.source_path)

    def _provider_text(self) -> str:
        preset = self._agent.preset()
        connection = self._agent.connection()
        if preset is None:
            return "No preset configured."
        if connection is None:
            return "This preset has no provider connection yet."
        status = self._agent.key_status(connection.credential_id)
        where = {"environment": "API key from the environment",
                 "credential store": "API key saved",
                 "missing": "No API key yet"}.get(status, status)
        return f"Provider: {connection.endpoint} · {where}"

    def _provider_missing(self) -> bool:
        preset = self._agent.preset()
        if preset is None:
            return True
        connection = self._agent.connection()
        return connection is None or self._agent.key_status(connection.credential_id) == "missing"

    def _sync_preview_and_cues(self) -> None:
        draft = self._agent.draft()
        video = self._agent.video_path()
        self.preview.set_source(video)
        if draft is None:
            self.preview.player.surface.set_placeholder("No source for this file")
            self.preview.set_draft([], (1920, 1080), None, None, editable=False)
            self.frame_strip.clear()
            self.cues.set_cues([])
            return
        self.preview.set_draft(draft.cues, draft.play_res, draft.style,
                               draft.style_catalog(), editable=not self._agent.is_running())
        # Keep the cue the inspector is on, not whichever row the list reset
        # to: a draft change while a cue is being edited must not move it.
        keep = self.inspector.cue_id() or self.cues.current_id()
        if keep is not None:
            self.cues.set_cues(draft.cues, keep=keep)
            current = keep
        else:
            self.cues.set_cues(draft.cues)
            current = self.cues.current_id()
        if current is None and draft.cues:
            current = draft.cues[0].id
            self.cues.select(current)
        if self.inspector.cue_id() != current:
            self.inspector.set_cue(current)
        self.preview.set_selected(current)
        cue = next((item for item in draft.cues if item.id == current), None)
        self.frame_strip.refresh((cue.start_cs / 100.0) if cue is not None else 0.0)
        self.preview_hint.setVisible(bool(draft.cues))

    def _sync_setup(self) -> None:
        draft = self._agent.draft()
        usable = draft is not None and draft.is_usable()
        self.body.setCurrentWidget(self.workspace if usable else self.setup)
        self.import_button.setEnabled(not self._agent.is_running())
        self.setup.import_button.setEnabled(not self._agent.is_running())
        if not usable:
            # The body already says there is no source; repeating the generic
            # sentence underneath it reads like a second, different failure.
            error = self._agent.source_error()
            draft = self._agent.draft()
            self.setup.set_state(
                "Run OCR to make timed subtitles, or import an existing ASS file. "
                "The agent writes its own draft and never changes the OCR output.",
                "" if error == SOURCE_MISSING else error,
                self._provider_text(),
                "setup" if draft is not None and self._provider_missing() else "review")

    def _sync_buttons(self) -> None:
        draft = self._agent.draft()
        running = self._agent.is_running()
        usable = draft is not None and draft.is_usable()
        worked = draft is not None and draft.status in ("draft", "exported")
        text, tone = draft_state(draft)
        self.state_badge.set_state(text, tone)
        self.run_button.setVisible(not running)
        self.cancel_button.setVisible(running)
        self.run_button.setEnabled(not running and self._agent.has_source())
        self.cancel_button.setEnabled(running)
        self.run_button.setText("Regenerate" if worked else "Generate")
        self.export_button.setEnabled(bool(usable) and not running)
        if draft is not None and draft.exported_path:
            self.open_export_button.show()
            self.export_button.setText("Export again")
        else:
            self.open_export_button.hide()
            self.export_button.setText("Export")
        self.preset_combo.setEnabled(not running)
        self.setup_button.setEnabled(not running)
        self.back_button.setEnabled(True)
        self.inspector.set_running(running)

    def _on_run_changed(self) -> None:
        self.progress_row.setVisible(self._agent.is_running())
        if self._agent.is_running():
            self.banner.hide()
            self._set_notice("")
        self._sync_buttons()

    def _on_progress(self, fraction: float, phase: str) -> None:
        self.progress.set_value(fraction)
        self.phase_label.setText(phase)

    def _on_failed(self, text: str) -> None:
        self.banner.show_message("Agent could not finish", text, "bad")
        self._set_notice("")

    def _on_notified(self, text: str) -> None:
        self._set_notice(text)

    def _on_exported(self, path: str) -> None:
        self.open_export_button.show()
        self.export_button.setText("Export again")
        self._set_notice(f"Exported {os.path.basename(path)}")

    def _set_notice(self, text: str) -> None:
        self._notice_timer.stop()
        self.notice_label.setText(text)
        self.notice_label.setVisible(bool(text))
        repolish(self.notice_label)
        if text:
            self._notice_timer.start(NOTICE_MS)
            self.banner.hide()

    # --- presets -----------------------------------------------------------

    def _reload_presets(self) -> None:
        settings = self._agent.settings()
        wanted = settings.last_preset_id
        ids = [self.preset_combo.itemData(row) for row in range(self.preset_combo.count())]
        if ids == [preset.id for preset in settings.presets]:
            for row, preset in enumerate(settings.presets):
                if self.preset_combo.itemText(row) != preset.name:
                    self.preset_combo.setItemText(row, preset.name)
            if self.preset_combo.currentData() != wanted:
                index = self.preset_combo.findData(wanted)
                self.preset_combo.blockSignals(True)
                self.preset_combo.setCurrentIndex(max(0, index))
                self.preset_combo.blockSignals(False)
            self._sync_target_label()
            return
        self.preset_combo.blockSignals(True)
        try:
            self.preset_combo.clear()
            for preset in settings.presets:
                self.preset_combo.addItem(preset.name, preset.id)
            index = self.preset_combo.findData(wanted)
            self.preset_combo.setCurrentIndex(max(0, index))
        finally:
            self.preset_combo.blockSignals(False)
        self._sync_target_label()

    def _sync_target_label(self) -> None:
        preset = self._agent.preset()
        if preset is None:
            self.target_label.setText("")
            return
        self.target_label.setText(f"→ {preset.target_lang}")

    def _on_preset_changed(self, _index: int) -> None:
        preset_id = self.preset_combo.currentData()
        if preset_id:
            self._agent.set_last_preset(preset_id)
        self._sync_target_label()
        if not (self._agent.draft() is not None and self._agent.draft().is_usable()):
            self.setup.set_state(
                "Run OCR to make timed subtitles, or import an existing ASS file. "
                "The agent writes its own draft and never changes the OCR output.",
                self._agent.source_error(),
                self._provider_text())

    # --- actions -----------------------------------------------------------

    def _on_run(self) -> None:
        preset_id = self.preset_combo.currentData()
        draft = self._agent.draft()
        restart = bool(draft is not None and draft.status in ("draft", "exported")
                       and draft.is_usable() and not draft.untranslated())
        if restart:
            answer = QMessageBox.question(
                self, "Regenerate draft",
                "Build this draft again from the source?\n\n"
                "Cue text and label positions produced by the agent are replaced, and the "
                "current draft is overwritten as the run progresses. Locked cues are kept.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._agent.start(preset_id=preset_id, restart=restart)
        self._sync_buttons()

    def import_ass(self) -> None:
        start = os.path.dirname(self._agent.video_path()) if self._agent.video_path() else ""
        path, _filter = QFileDialog.getOpenFileName(
            self, "Import subtitles for this file", start, "ASS subtitles (*.ass);;All files (*)")
        if path:
            self._agent.import_source(path)
            self.refresh()

    def attach_novel(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, "Attach source novel", "", "Text files (*.txt *.md);;All files (*)")
        if path:
            self._agent.attach_novel(path)
            self.refresh()

    def _on_export(self) -> None:
        self._agent.export()

    def _open_export_folder(self) -> None:
        draft = self._agent.draft()
        if draft is None or not draft.exported_path:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(draft.exported_path)))

    # --- selection ---------------------------------------------------------

    def _on_cue_selected(self, cue_id: str) -> None:
        self.inspector.set_cue(cue_id)
        self.preview.set_selected(cue_id)

    def _on_cue_activated(self, cue_id: str) -> None:
        self.inspector.set_cue(cue_id)
        self.inspector.show_cue()
        self.preview.set_selected(cue_id, seek=True)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.back_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)