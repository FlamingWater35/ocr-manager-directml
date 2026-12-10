"""Agent setup: connections (where the model lives) and presets (how to edit).

The dialog keeps the two concepts visibly separate because they fail
differently: a bad endpoint breaks every preset that uses it, while a bad
target language or guidance only spoils one recipe.

Secrets
    The API key box is write-only. Saving it goes through
    `AgentController.save_key` into Windows Credential Manager (or the
    environment), never into `settings.json`, a draft, or a log line. The
    status line says where a key would come from, so "not configured" and
    "configured" are never confused.
"""
from __future__ import annotations

import threading
import uuid

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.agent_controller import Connection, Preset
from app.theme import tokens
from app.views.agent.common import muted_label, text_label
from app.widgets.base import Button, SectionHeader

NEW_PRESET_NAME = "New preset"
TEST_PROMPT = [{"role": "user", "content": 'Reply with exactly {"ok": true} and nothing else.'}]


class _Tester(QObject):
    finished = Signal(bool, str)

    def start(self, provider) -> None:
        threading.Thread(target=self._run, args=(provider,), name="agent-test", daemon=True).start()

    def _run(self, provider) -> None:
        try:
            response = provider.complete(TEST_PROMPT, max_tokens=32)
            self.finished.emit(True, f"Connected in {response.latency_s:.1f} s")
        except Exception as exc:                        # noqa: BLE001 - reported in the dialog
            self.finished.emit(False, str(exc).splitlines()[0][:300])


class AgentSettingsDialog(QDialog):
    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("AgentSettings")
        self.setWindowTitle("Subtitle Agent setup")
        self.setMinimumSize(tokens.px(720), tokens.px(596))
        self._controller = controller
        self._loading = False
        self._tester = _Tester(self)
        self._tester.finished.connect(self._on_test_finished)
        self._settings = controller.settings()
        self._current: Preset | None = None

        self.preset_list = QListWidget()
        self.preset_list.setObjectName("AgentPresetList")
        self.preset_list.currentItemChanged.connect(self._on_preset_selected)
        add = Button("Add", small=True)
        duplicate = Button("Duplicate", "ghost", small=True)
        remove = Button("Delete", "ghost", small=True)
        add.clicked.connect(self._add_preset)
        duplicate.clicked.connect(self._duplicate_preset)
        remove.clicked.connect(self._delete_preset)
        list_buttons = QHBoxLayout()
        list_buttons.setSpacing(tokens.px(4))
        for button in (add, duplicate, remove):
            list_buttons.addWidget(button)
        list_buttons.addStretch(1)

        left = QVBoxLayout()
        left.setContentsMargins(tokens.px(8), tokens.px(10), tokens.px(9), tokens.px(10))
        left.setSpacing(tokens.px(6))
        left.addWidget(SectionHeader("Presets"))
        left.addWidget(self.preset_list, 1)
        left.addLayout(list_buttons)
        left_widget = QWidget()
        left_widget.setObjectName("AgentSettingsNav")
        left_widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        left_widget.setLayout(left)
        left_widget.setFixedWidth(tokens.px(196))

        self.name = QLineEdit()
        self.source_lang = QComboBox()
        self.source_lang.setEditable(True)
        self.target_lang = QComboBox()
        self.target_lang.setEditable(True)
        for tag, label in controller.language_choices():
            self.source_lang.addItem(f"{label}  ({tag})", tag)
            self.target_lang.addItem(f"{label}  ({tag})", tag)
        self.source_lang.insertItem(0, "Auto-detect", "auto")
        self.connection = QComboBox()
        self.connection.currentIndexChanged.connect(self._on_connection_changed)
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 60)
        self.guidance = QPlainTextEdit()
        self.guidance.setObjectName("AgentGuidance")
        self.guidance.setPlaceholderText("Tone, register, character names to keep in original form…")
        self.guidance.setMaximumHeight(tokens.px(56))
        self.stage_glossary = QCheckBox("Build a glossary first")
        self.stage_translate = QCheckBox("Translate the cues")
        self.stage_style = QCheckBox("Fit subtitle positions")
        self.allow_reposition = QCheckBox("Allow the agent to reposition any cue")

        preset_form = QFormLayout()
        preset_form.setContentsMargins(0, 0, 0, 0)
        preset_form.setSpacing(tokens.px(5))
        preset_form.addRow("Name", self.name)
        preset_form.addRow("From", self.source_lang)
        preset_form.addRow("To", self.target_lang)
        preset_form.addRow("Connection", self.connection)
        preset_form.addRow("Cues per request", self.batch_size)
        preset_form.addRow("Guidance", self.guidance)
        stages = QHBoxLayout()
        for box in (self.stage_glossary, self.stage_translate, self.stage_style):
            stages.addWidget(box)
        stages.addStretch(1)
        preset_form.addRow("Stages", _wrap(stages))
        preset_form.addRow("", self.allow_reposition)

        self.protocol = QComboBox()
        self.protocol.addItem("OpenAI-compatible", "openai")
        self.protocol.addItem("Anthropic-compatible", "anthropic")
        self.endpoint = QLineEdit()
        self.endpoint.setPlaceholderText("https://api.example.com/v1")
        self.model = QLineEdit()
        self.credential_id = QLineEdit()
        self.credential_id.setPlaceholderText("default")
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText("Paste a key to save it in Windows Credential Manager")
        self.key_status = muted_label("", size=tokens.FONT_SIZE_XS, wrap=True)
        save_key = Button("Save key", small=True)
        save_key.clicked.connect(self._on_save_key)
        self.test_button = Button("Test connection", "ghost", small=True)
        self.test_button.clicked.connect(self._on_test)
        self.test_status = muted_label("", size=tokens.FONT_SIZE_XS, wrap=True)

        connection_form = QFormLayout()
        connection_form.setContentsMargins(0, 0, 0, 0)
        connection_form.setSpacing(tokens.px(5))
        connection_form.addRow("Protocol", self.protocol)
        connection_form.addRow("Endpoint", self.endpoint)
        connection_form.addRow("Model", self.model)
        connection_form.addRow("Credential name", self.credential_id)
        connection_form.addRow("API key", self.api_key)
        key_row = QHBoxLayout()
        key_row.addWidget(save_key)
        key_row.addWidget(self.test_button)
        key_row.addStretch(1)
        connection_form.addRow("", _wrap(key_row))
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.setSpacing(tokens.px(8))
        status_row.addWidget(self.key_status, 1)
        status_row.addWidget(self.test_status)
        connection_form.addRow("", _wrap(status_row))

        right = QVBoxLayout()
        right.setContentsMargins(tokens.px(14), tokens.px(12), tokens.px(14), tokens.px(12))
        right.setSpacing(tokens.px(8))
        right.addWidget(SectionHeader("Preset"))
        right.addLayout(preset_form)
        line = QWidget()
        line.setObjectName("AgentSettingsRule")
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {tokens.LINE};")
        right.addSpacing(tokens.px(4))
        right.addWidget(line)
        right.addSpacing(tokens.px(4))
        right.addWidget(SectionHeader("Connection"))
        right.addLayout(connection_form)
        right.addStretch(1)
        right_widget = QWidget()
        right_widget.setObjectName("AgentSettingsContent")
        right_widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        right_widget.setLayout(right)
        scroll = QScrollArea()
        scroll.setObjectName("AgentSettingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(right_widget)
        _mark_form_labels(preset_form)
        _mark_form_labels(connection_form)

        body = QWidget()
        body.setObjectName("AgentSettingsBody")
        body.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        body_row = QHBoxLayout(body)
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)
        body_row.addWidget(left_widget)
        body_row.addWidget(scroll, 1)

        head = QWidget()
        head.setObjectName("AgentSettingsHead")
        head.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        head_row = QHBoxLayout(head)
        head_row.setContentsMargins(tokens.px(14), tokens.px(9), tokens.px(14), tokens.px(9))
        head_row.setSpacing(tokens.px(12))
        title = text_label("Subtitle Agent setup", size=tokens.FONT_SIZE_PROJ,
                           weight=tokens.FONT_WEIGHT_PROJ)
        title.setObjectName("AgentSettingsTitle")
        head_row.addWidget(title)
        scope = QLabel("MODEL CONNECTIONS & PRESETS")
        scope.setObjectName("AgentSettingsScope")
        head_row.addWidget(scope, 1)
        close = Button("✕", "ghost")
        close.setToolTip("Close (Esc)")
        close.clicked.connect(self.reject)
        head_row.addWidget(close)

        footer = QWidget()
        footer.setObjectName("AgentSettingsFooter")
        footer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        footer_row = QHBoxLayout(footer)
        footer_row.setContentsMargins(tokens.px(14), tokens.px(8), tokens.px(14), tokens.px(8))
        footer_row.setSpacing(tokens.px(8))
        footer_row.addWidget(muted_label(
            "Settings stay on this PC. Keys go to Windows Credential Manager, never a draft "
            "or the log.", size=tokens.FONT_SIZE_XS))
        footer_row.addStretch(1)
        self.cancel_button = Button("Cancel", "ghost")
        self.cancel_button.clicked.connect(self.reject)
        self.save_button = Button("Save", "primary")
        self.save_button.setDefault(True)
        self.save_button.setAutoDefault(True)
        self.save_button.clicked.connect(self._on_save)
        footer_row.addWidget(self.cancel_button)
        footer_row.addWidget(self.save_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(head)
        layout.addWidget(body, 1)
        layout.addWidget(footer)

        for widget in (self.name,):
            widget.textEdited.connect(self._on_field_edited)
        for box in (self.stage_glossary, self.stage_translate, self.stage_style, self.allow_reposition):
            box.toggled.connect(self._on_field_edited)
        self.batch_size.valueChanged.connect(self._on_field_edited)
        self.endpoint.textEdited.connect(self._on_connection_edited)
        self.protocol.currentIndexChanged.connect(self._on_protocol_changed)
        self.model.textEdited.connect(self._on_connection_edited)
        self.credential_id.textEdited.connect(self._on_connection_edited)

        self._fill_presets(controller.settings().last_preset_id)

    # --- preset list -------------------------------------------------------

    def _fill_presets(self, select_id: str) -> None:
        self._loading = True
        try:
            self.preset_list.clear()
            for preset in self._settings.presets:
                item = QListWidgetItem(preset.name)
                item.setData(Qt.ItemDataRole.UserRole, preset.id)
                self.preset_list.addItem(item)
                if preset.id == select_id:
                    self.preset_list.setCurrentItem(item)
        finally:
            self._loading = False
        self._on_preset_selected(self.preset_list.currentItem(), None)

    def _preset_by_id(self, preset_id: str) -> Preset | None:
        return next((preset for preset in self._settings.presets if preset.id == preset_id), None)

    def _on_preset_selected(self, current: QListWidgetItem | None, _previous) -> None:
        if self._loading or current is None:
            return
        preset = self._preset_by_id(current.data(Qt.ItemDataRole.UserRole))
        if preset is None:
            return
        self._current = preset
        self._load_preset(preset)

    def _load_preset(self, preset: Preset) -> None:
        self._loading = True
        try:
            self.name.setText(preset.name)
            _select_data(self.source_lang, preset.source_lang)
            _select_data(self.target_lang, preset.target_lang)
            self.connection.clear()
            for connection in self._settings.connections:
                self.connection.addItem(connection.name, connection.id)
            _select_data(self.connection, preset.connection_id)
            self.batch_size.setValue(preset.batch_size)
            self.guidance.setPlainText(preset.guidance)
            self.stage_glossary.setChecked("glossary" in preset.stages)
            self.stage_translate.setChecked("translate" in preset.stages)
            self.stage_style.setChecked("style" in preset.stages)
            self.allow_reposition.setChecked(preset.allow_reposition)
            self._load_connection(self._settings.connection(preset.connection_id))
        finally:
            self._loading = False

    def _load_connection(self, connection: Connection | None) -> None:
        blank = connection is None
        index = self.protocol.findData("openai" if blank else (connection.protocol or "openai"))
        self.protocol.setCurrentIndex(max(0, index))
        self.endpoint.setText("" if blank else connection.endpoint)
        self.model.setText("" if blank else connection.model)
        self.credential_id.setText("" if blank else connection.credential_id)
        self._on_protocol_changed()
        self.api_key.clear()
        self.test_status.setText("")
        credential = "default" if blank else connection.credential_id
        source = self._controller.key_status(credential)
        where = {"environment": "from the environment",
                 "credential store": "saved in Credential Manager",
                 "missing": "missing — paste one below"}.get(source, source)
        self.key_status.setText("Key: " + where)
        self.key_status.setStyleSheet(
            f"color: {tokens.OK if source != 'missing' else tokens.WARN}; background: transparent;")

    def _on_connection_changed(self, _index: int) -> None:
        if self._loading:
            return
        self._apply_form_to_models()
        self._load_connection(self._settings.connection(self.connection.currentData()))

    def _on_connection_edited(self, *_args) -> None:
        if self._loading:
            return
        connection = self._settings.connection(self.connection.currentData())
        if connection is None:
            return
        connection.protocol = self.protocol.currentData() or "openai"
        connection.endpoint = self.endpoint.text().strip() or connection.endpoint
        connection.model = self.model.text().strip() or connection.model
        connection.credential_id = self.credential_id.text().strip() or "default"

    def _on_protocol_changed(self, *_args) -> None:
        anthropic = self.protocol.currentData() == "anthropic"
        self.endpoint.setPlaceholderText(
            "https://api.anthropic.com" if anthropic else "https://api.example.com/v1")
        self.model.setPlaceholderText(
            "claude-sonnet-4-5" if anthropic else "gpt-4.1-mini")
        self._on_connection_edited()

    def _on_field_edited(self, *_args) -> None:
        if not self._loading:
            self._apply_form_to_models()

    def _apply_form_to_models(self) -> None:
        preset = self._current
        if preset is None:
            return
        preset.name = self.name.text().strip() or preset.name
        preset.connection_id = self.connection.currentData() or preset.connection_id
        preset.source_lang = _combo_tag(self.source_lang) or "auto"
        preset.target_lang = _combo_tag(self.target_lang) or preset.target_lang
        preset.batch_size = self.batch_size.value()
        preset.guidance = self.guidance.toPlainText()
        stages = tuple(name for name, box in (("glossary", self.stage_glossary),
                                              ("translate", self.stage_translate),
                                              ("style", self.stage_style)) if box.isChecked())
        preset.stages = stages or ("style",)
        preset.allow_reposition = self.allow_reposition.isChecked()
        item = self.preset_list.currentItem()
        if item is not None:
            item.setText(preset.name)

    def _add_preset(self) -> None:
        self._apply_form_to_models()
        base = self._current or self._settings.presets[0]
        preset = Preset(id=f"preset-{uuid.uuid4().hex[:8]}", name=NEW_PRESET_NAME,
                        connection_id=base.connection_id, source_lang=base.source_lang,
                        target_lang=base.target_lang, stages=base.stages,
                        guidance=base.guidance, batch_size=base.batch_size, style=base.style,
                        allow_reposition=base.allow_reposition)
        self._settings.presets.append(preset)
        self._fill_presets(preset.id)

    def _duplicate_preset(self) -> None:
        if self._current is None:
            return
        self._apply_form_to_models()
        base = self._current
        from dataclasses import replace

        preset = replace(base, id=f"preset-{uuid.uuid4().hex[:8]}", name=f"{base.name} copy")
        self._settings.presets.append(preset)
        self._fill_presets(preset.id)

    def _delete_preset(self) -> None:
        if self._current is None or len(self._settings.presets) <= 1:
            return
        self._settings.presets = [preset for preset in self._settings.presets
                                  if preset.id != self._current.id]
        self._current = None
        self._fill_presets(self._settings.presets[0].id)

    # --- actions -----------------------------------------------------------

    def _on_save_key(self) -> None:
        key = self.api_key.text().strip()
        if not key:
            self.test_status.setText("Paste a key first.")
            return
        credential = self.credential_id.text().strip() or "default"
        if self._controller.save_key(credential, key):
            self.api_key.clear()
            self._load_connection(self._settings.connection(self.connection.currentData()))

    def _on_test(self) -> None:
        self._apply_form_to_models()
        connection = self._settings.connection(self.connection.currentData())
        if connection is None:
            self.test_status.setText("Choose a connection first.")
            return
        self.test_button.setEnabled(False)
        self.test_status.setStyleSheet(f"color: {tokens.DIM}; background: transparent;")
        self.test_status.setText("Testing…")
        self._tester.start(self._controller.provider_for(connection))

    def _on_test_finished(self, ok: bool, message: str) -> None:
        self.test_button.setEnabled(True)
        self.test_status.setStyleSheet(
            f"color: {tokens.OK if ok else tokens.BAD}; background: transparent;")
        self.test_status.setText(message)

    def _on_save(self) -> None:
        if self._current is None and not self._settings.presets:
            self.reject()
            return
        self._apply_form_to_models()
        self._settings.last_preset_id = (self._current.id if self._current
                                         else self._settings.presets[0].id)
        self._controller.save_settings(self._settings)
        self.accept()

    def preset_id(self) -> str:
        return self._current.id if self._current else ""


def _mark_form_labels(form: QFormLayout) -> None:
    """Give form labels the dim, small role the inspector uses.

    QFormLayout creates its labels itself, so the property has to be set after
    the rows exist; the QSS rule keys off `formLabel="true"` rather than a
    per-label style sheet, which keeps the text size in one place.
    """
    for row in range(form.rowCount()):
        item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
        if item is not None and item.widget() is not None:
            item.widget().setProperty("formLabel", True)


def _wrap(layout) -> QWidget:
    widget = QWidget()
    layout.setContentsMargins(0, 0, 0, 0)
    widget.setLayout(layout)
    return widget


def _combo_tag(combo: QComboBox) -> str:
    data = combo.currentData()
    if data:
        return str(data)
    text = combo.currentText().strip()
    if text.endswith(")") and "(" in text:
        return text[text.rfind("(") + 1:-1].strip()
    return text


def _select_data(combo: QComboBox, value: str) -> None:
    index = combo.findData(value)
    if index >= 0:
        combo.setCurrentIndex(index)
        return
    combo.setEditText(value)