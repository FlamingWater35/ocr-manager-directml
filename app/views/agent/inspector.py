"""The agent's inspector: Cue / Style / Glossary / Reference.

The inspector is where a generated draft becomes the user's draft. It calls
`AgentController` commands directly (it is a view, but an app-layer
controller is the allowed dependency) and never touches `core` itself.

Editing is deliberately explicit
    The cue text box saves on a short debounce, and a rejected value (ASS
    braces, empty text) is reported inline instead of being silently dropped.
    A locked cue disables the text box, the role selector and the anchor, and
    says so -- the same contract the agent honours.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.theme import tokens
from app.views.agent.common import muted_label, text_label
from app.views.inspector_sections import Section, note_label
from app.widgets.base import Button, ElidedLabel, SectionHeader, SegmentedControl

SAVE_DEBOUNCE_MS = 450
STATUS_TEXT = {"suggested": "Suggested", "approved": "Approved", "locked": "Locked",
               "rejected": "Rejected"}
STATUS_COLOUR = {"suggested": tokens.DIM, "approved": tokens.OK, "locked": tokens.ACC,
                 "rejected": tokens.DIM2}


class AgentInspector(QWidget):
    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("AgentInspector")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._controller = controller
        self._cue_id: str | None = None
        self._loading = False
        self._running = False
        self._glossary_signature = None
        self._novel_signature = None

        self.head = Section()
        self.scope_label = QLabel("◆ CURRENT CUE")
        self.scope_label.setObjectName("AgentScope")
        self.timing = ElidedLabel("")
        self.timing.setObjectName("AgentCueTime")
        self.cue_meta = QLabel("")
        self.cue_meta.setObjectName("Note")
        self.head.body.addWidget(self.scope_label)
        self.head.body.addSpacing(tokens.px(3))
        self.head.body.addWidget(self.timing)
        self.head.body.addWidget(self.cue_meta)

        self.tabs = SegmentedControl(["Cue", "Style", "Terms", "Novel"])
        self.tabs.current_changed.connect(lambda _index: self._flush_text())
        self.pages = QStackedWidget()
        self.pages.setObjectName("AgentPages")
        self.cue_page = self._build_cue_page()
        self.style_page = self._build_style_page()
        self.glossary_page = self._build_glossary_page()
        self.reference_page = self._build_reference_page()
        for page in (self.cue_page, self.style_page, self.glossary_page, self.reference_page):
            scroll = QScrollArea()
            scroll.setObjectName("AgentPageScroll")
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
        self.tabs.current_changed.connect(self.pages.setCurrentIndex)

        tab_holder = QWidget()
        tab_holder.setObjectName("AgentTabHolder")
        tab_layout = QHBoxLayout(tab_holder)
        tab_layout.setContentsMargins(tokens.px(12), tokens.px(8), tokens.px(12), tokens.px(2))
        tab_layout.setSpacing(0)
        tab_layout.addWidget(self.tabs)
        tab_layout.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.head)
        layout.addWidget(tab_holder)
        layout.addWidget(self.pages, 1)
        self.pages.setCurrentIndex(0)

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DEBOUNCE_MS)
        self._save_timer.timeout.connect(self._commit_text)

    # --- construction ------------------------------------------------------

    def _build_cue_page(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(tokens.px(12), tokens.px(8), tokens.px(12), tokens.px(10))
        column.setSpacing(tokens.px(6))

        self.source = QLabel("")
        self.source.setObjectName("AgentSourceLine")
        self.source.setWordWrap(True)
        self.source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.flags = text_label("", color=tokens.WARN, size=tokens.FONT_SIZE_XS, wrap=True)
        column.addWidget(self.source)
        column.addWidget(self.flags)
        column.addWidget(SectionHeader("Translation"))

        self.editor = QPlainTextEdit()
        self.editor.setObjectName("AgentEditor")
        self.editor.setPlaceholderText("Translated subtitle text")
        self.editor.setMinimumHeight(tokens.px(82))
        self.editor.setTabChangesFocus(True)
        self.editor.textChanged.connect(self._on_text_changed)
        column.addWidget(self.editor, 1)

        self.counter = muted_label("", size=tokens.FONT_SIZE_XS)
        column.addWidget(self.counter)
        self.inline_error = text_label("", color=tokens.BAD, size=tokens.FONT_SIZE_XS, wrap=True)
        self.inline_error.setVisible(False)
        column.addWidget(self.inline_error)

        self.lock = QCheckBox("Lock this cue")
        self.lock.setToolTip("The agent will not change this cue")
        self.lock.setObjectName("AgentCheck")
        self.lock.toggled.connect(self._on_lock_toggled)
        column.addWidget(self.lock)

        column.addWidget(SectionHeader("Placement"))
        role_row = QHBoxLayout()
        role_row.setSpacing(tokens.px(6))
        role_row.addWidget(muted_label("Role", size=tokens.FONT_SIZE_SM))
        self.role = QComboBox()
        self.role.addItem("Dialogue", "dialogue")
        self.role.addItem("Label / sign", "label")
        self.role.currentIndexChanged.connect(self._on_role_changed)
        role_row.addWidget(self.role, 1)
        column.addLayout(role_row)

        style_row = QHBoxLayout()
        style_row.setSpacing(tokens.px(6))
        style_row.addWidget(muted_label("Style", size=tokens.FONT_SIZE_SM))
        self.cue_style = QComboBox()
        self.cue_style.setToolTip("The named ASS style this cue is drawn with")
        self.cue_style.currentIndexChanged.connect(self._on_cue_style_changed)
        style_row.addWidget(self.cue_style, 1)
        column.addLayout(style_row)

        self.effects = QLineEdit()
        self.effects.setObjectName("AgentEffects")
        self.effects.setPlaceholderText(r"ASS tags, e.g. \fad(150,150)\bord2")
        self.effects.setToolTip("Override tags without braces; the preview approximates them")
        self.effects.editingFinished.connect(self._on_effects_changed)
        column.addWidget(self.effects)

        pos_row = QHBoxLayout()
        pos_row.setSpacing(tokens.px(4))
        pos_row.addWidget(muted_label("Anchor", size=tokens.FONT_SIZE_SM))
        self.pos_x = QSpinBox()
        self.pos_x.setRange(0, 7680)
        self.pos_x.setPrefix("x ")
        self.pos_y = QSpinBox()
        self.pos_y.setRange(0, 4320)
        self.pos_y.setPrefix("y ")
        for spin in (self.pos_x, self.pos_y):
            # The arrows are hidden in the agent stylesheet, the same way
            # Folder settings hides them, so the number keeps its space.
            spin.setFixedWidth(tokens.px(76))
            spin.valueChanged.connect(self._on_position_spin)
            pos_row.addWidget(spin)
        self.clear_pos = Button("Auto", "ghost", small=True)
        self.clear_pos.setToolTip("Remove the explicit position and use the style's anchor")
        self.clear_pos.clicked.connect(self._on_clear_position)
        pos_row.addWidget(self.clear_pos)
        pos_row.addStretch(1)
        self.pos_hint = muted_label("drag marker", size=tokens.FONT_SIZE_XS)
        self.pos_hint.setToolTip("Drag the amber marker on the preview to place this cue")
        pos_row.addWidget(self.pos_hint)
        column.addLayout(pos_row)
        column.addStretch(1)
        return page

    def _build_style_page(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(tokens.px(12), tokens.px(8), tokens.px(12), tokens.px(10))
        column.setSpacing(tokens.px(6))
        column.addWidget(SectionHeader("Subtitle style"))
        column.addWidget(note_label("Written into the exported ASS. The OCR output is not changed."))

        picker = QHBoxLayout()
        picker.setSpacing(tokens.px(6))
        self.style_pick = QComboBox()
        self.style_pick.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.style_pick.setMinimumContentsLength(6)
        self.style_pick.currentIndexChanged.connect(self._on_style_picked)
        picker.addWidget(self.style_pick, 1)
        self.style_add = Button("New", "ghost", small=True)
        self.style_add.setToolTip("Create a named style")
        self.style_add.clicked.connect(self._on_add_style)
        self.style_delete = Button("Delete", "ghost", small=True)
        self.style_delete.setToolTip("Delete this named style (Default and Label stay)")
        self.style_delete.clicked.connect(self._on_delete_style)
        picker.addWidget(self.style_add)
        picker.addWidget(self.style_delete)
        column.addLayout(picker)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(tokens.px(5))
        # The inspector is 402 px wide. Side-by-side labels and fields cannot
        # fit every control (the weight row is the widest), so labels sit above
        # their fields and the form's minimum width is the widest single
        # control instead of the sum of two columns.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.style_font = QLineEdit()
        self.style_size = _spin(8, 160, 48)
        self.style_primary = QLineEdit()
        self.style_primary.setPlaceholderText("&H00FFFFFF")
        self.style_outline_colour = QLineEdit()
        self.style_outline_colour.setPlaceholderText("&H00000000")
        self.style_back_colour = QLineEdit()
        self.style_back_colour.setPlaceholderText("&H00000000")
        self.style_bold = QCheckBox("Bold")
        self.style_italic = QCheckBox("Italic")
        self.style_underline = QCheckBox("Underline")
        self.style_strikeout = QCheckBox("Strikeout")
        self.style_scale_x = _spin(10, 400, 100)
        self.style_scale_y = _spin(10, 400, 100)
        self.style_encoding = _spin(0, 255, 1)
        self.style_encoding.setToolTip("ASS style encoding field; 1 is the default.")
        self.style_alignment = QComboBox()
        self.style_alignment.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.style_alignment.setMinimumContentsLength(9)
        for label, value in (("Bottom left", 1), ("Bottom centre", 2), ("Bottom right", 3),
                             ("Middle left", 4), ("Middle centre", 5), ("Middle right", 6),
                             ("Top left", 7), ("Top centre", 8), ("Top right", 9)):
            self.style_alignment.addItem(label, value)
        self.style_margin_v = _spin(0, 500, 30)
        self.style_outline = _double_spin(0.0, 20.0, 2.0)
        self.style_shadow = _double_spin(0.0, 20.0, 2.0)
        self.style_spacing = _double_spin(-100.0, 100.0, 0.0)
        self.style_angle = _double_spin(-360.0, 360.0, 0.0)
        self.style_border = QComboBox()
        self.style_border.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.style_border.setMinimumContentsLength(8)
        self.style_border.addItem("Outline + shadow", 1)
        self.style_border.addItem("Opaque box", 3)
        self.max_chars = _spin(8, 200, 42)
        form.addRow("Font", self.style_font)
        form.addRow("Size", self.style_size)
        form.addRow("Primary", self.style_primary)
        form.addRow("Outline", self.style_outline_colour)
        form.addRow("Back", self.style_back_colour)
        form.addRow("Weight", _wrap_row(self.style_bold, self.style_italic))
        form.addRow("", _wrap_row(self.style_underline, self.style_strikeout))
        form.addRow("Alignment", self.style_alignment)
        form.addRow("Margin", self.style_margin_v)
        form.addRow("Width", self.style_outline)
        form.addRow("Shadow", self.style_shadow)
        form.addRow("Border", self.style_border)
        form.addRow("Spacing", self.style_spacing)
        form.addRow("Angle", self.style_angle)
        form.addRow("Scale X / Y", _wrap_row(self.style_scale_x, self.style_scale_y))
        form.addRow("Encoding", self.style_encoding)
        form.addRow("Max chars", self.max_chars)
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if label is not None and label.widget() is not None:
                label.widget().setProperty("formLabel", True)
        column.addLayout(form)

        for widget in (self.style_size, self.style_margin_v,
                       self.max_chars, self.style_scale_x, self.style_scale_y,
                       self.style_encoding):
            widget.valueChanged.connect(self._on_style_changed)
        self.style_alignment.currentIndexChanged.connect(self._on_style_changed)
        for box in (self.style_bold, self.style_italic, self.style_underline,
                    self.style_strikeout):
            box.toggled.connect(self._on_style_changed)
        for widget in (self.style_outline, self.style_shadow, self.style_spacing,
                       self.style_angle):
            widget.valueChanged.connect(self._on_style_changed)
        for widget in (self.style_bold, self.style_italic):
            widget.toggled.connect(self._on_style_changed)
        self.style_border.currentIndexChanged.connect(self._on_style_changed)
        for widget in (self.style_font, self.style_primary, self.style_outline_colour,
                       self.style_back_colour):
            widget.editingFinished.connect(self._on_style_changed)
        column.addStretch(1)
        return page

    def _build_glossary_page(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(tokens.px(12), tokens.px(8), tokens.px(12), tokens.px(10))
        column.setSpacing(tokens.px(5))
        column.addWidget(SectionHeader("Series glossary"))

        add_row = QHBoxLayout()
        add_row.setSpacing(tokens.px(4))
        self.term_source = QLineEdit()
        self.term_source.setPlaceholderText("Source term")
        self.term_target = QLineEdit()
        self.term_target.setPlaceholderText("Translation")
        self.term_add = Button("Add", small=True)
        self.term_add.clicked.connect(self._on_add_term)
        add_row.addWidget(self.term_source, 1)
        add_row.addWidget(self.term_target, 1)
        add_row.addWidget(self.term_add)
        column.addLayout(add_row)

        self.table = QTableWidget(0, 3)
        self.table.setObjectName("AgentGlossary")
        self.table.setHorizontalHeaderLabels(["Term", "Target", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.DoubleClicked
                                   | QTableWidget.EditTrigger.SelectedClicked)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._on_term_edited)
        column.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(tokens.px(4))
        self.term_approve = Button("Approve", small=True)
        self.term_lock = Button("Lock", small=True)
        self.term_reject = Button("Reject", small=True)
        self.term_remove = Button("Remove", "ghost", small=True)
        self.term_approve.clicked.connect(lambda: self._set_selected_status("approved"))
        self.term_lock.clicked.connect(lambda: self._set_selected_status("locked"))
        self.term_reject.clicked.connect(lambda: self._set_selected_status("rejected"))
        self.term_remove.clicked.connect(self._remove_selected_term)
        for button in (self.term_approve, self.term_lock, self.term_reject, self.term_remove):
            buttons.addWidget(button)
        buttons.addStretch(1)
        column.addLayout(buttons)
        column.addWidget(muted_label("Approved and locked terms are saved for this series and "
                                     "sent with every later batch.", size=tokens.FONT_SIZE_XS,
                                     wrap=True))
        self.table.itemSelectionChanged.connect(self._sync_term_buttons)
        self._sync_term_buttons()
        return page

    def _build_reference_page(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(tokens.px(12), tokens.px(8), tokens.px(12), tokens.px(10))
        column.setSpacing(tokens.px(6))
        column.addWidget(SectionHeader("Source novel"))
        column.addWidget(note_label(
            "The novel stays on this machine. Excerpts are returned only when consent is ticked, "
            "and never more than a few paragraphs per batch."))
        self.novel_path = muted_label("No source novel attached", size=tokens.FONT_SIZE_XS, wrap=True)
        column.addWidget(self.novel_path)
        buttons = QHBoxLayout()
        self.novel_attach = Button("Attach text…", small=True)
        self.novel_attach.clicked.connect(self._on_attach_novel)
        self.novel_preview = Button("Show excerpts", "ghost", small=True)
        self.novel_preview.clicked.connect(self._refresh_novel)
        buttons.addWidget(self.novel_attach)
        buttons.addWidget(self.novel_preview)
        buttons.addStretch(1)
        column.addLayout(buttons)
        self.novel_consent = QCheckBox("Allow novel excerpts")
        self.novel_consent.setToolTip("Send the selected passages with provider requests")
        self.novel_consent.setObjectName("AgentCheck")
        self.novel_consent.toggled.connect(self._on_consent_toggled)
        column.addWidget(self.novel_consent)
        self.novel_excerpts = QPlainTextEdit()
        self.novel_excerpts.setObjectName("AgentExcerpts")
        self.novel_excerpts.setReadOnly(True)
        self.novel_excerpts.setPlaceholderText("Attach a novel and press “Show excerpts”.")
        column.addWidget(self.novel_excerpts, 1)
        return page

    # --- public ------------------------------------------------------------

    def set_cue(self, cue_id: str | None) -> None:
        if cue_id != self._cue_id:
            self._flush_text()
        self._cue_id = cue_id
        self._load_cue(force=True)

    def cue_id(self) -> str | None:
        return self._cue_id

    def flush(self) -> None:
        """Commit a pending edit against the cue it belongs to.

        The page calls this before rebinding to another file: the controller
        can point at a new draft in the same tick, and a timer that survives
        the switch would write the old file's text into the new file's cue.
        """
        self._flush_text()

    def _flush_text(self) -> None:
        """Commit an edit still inside the debounce window.

        Called before the cue changes: without it, a fast click on another row
        would let the timer fire against the *new* cue id and the old edit
        would be lost (the new editor text equals the new cue, so the late
        commit is a silent no-op).
        """
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._commit_text()

    def hideEvent(self, event) -> None:
        self._flush_text()
        super().hideEvent(event)

    def set_running(self, running: bool) -> None:
        if running:
            self._flush_text()
        self._running = bool(running)
        self._sync_enabled()

    def refresh(self) -> None:
        self._sync_enabled()
        self._load_cue(force=False)
        self._load_style(force=False)
        self._load_glossary()
        self._load_novel()

    def show_cue(self) -> None:
        """Bring the cue page forward (a double-clicked row asks for it)."""
        self.tabs.set_current(0)
        self.pages.setCurrentIndex(0)

    # --- cue page ----------------------------------------------------------

    def _load_cue(self, *, force: bool) -> None:
        cue = self._controller.cue(self._cue_id) if self._cue_id else None
        self._loading = True
        try:
            if cue is None:
                self.timing.set_full_text("")
                self.cue_meta.setText("")
                self.source.setText("")
                self.flags.setText("")
                self.editor.clear()
                self.editor.setEnabled(False)
                self.lock.setEnabled(False)
                self.role.setEnabled(False)
                self.cue_style.setEnabled(False)
                self.effects.setEnabled(False)
                self.clear_pos.setEnabled(False)
                self.pos_x.setEnabled(False)
                self.pos_y.setEnabled(False)
                self.counter.setText("")
                return
            self.timing.set_full_text(f"{_clock(cue.start_cs)} → {_clock(cue.end_cs)}  ·  "
                                f"{(cue.end_cs - cue.start_cs) / 100:.2f} s")
            self.cue_meta.setText(
                ("Label" if cue.role == "label" else "Dialogue")
                + ("  ·  locked" if cue.locked else "  ·  editable"))
            self.source.setText(cue.source_text.replace("\n", " / "))
            self.flags.setText("Flags: " + ", ".join(cue.flags) if cue.flags else "")
            if force or self.editor.toPlainText() != cue.text:
                self.editor.setPlainText(cue.text)
            self.lock.setChecked(cue.locked)
            index = self.role.findData(cue.role)
            if index >= 0 and index != self.role.currentIndex():
                self.role.setCurrentIndex(index)
            names = self._controller.style_names()
            self.cue_style.blockSignals(True)
            try:
                self.cue_style.clear()
                self.cue_style.addItem("Role default", "")
                for name in names:
                    self.cue_style.addItem(name, name)
                index = self.cue_style.findData(cue.style)
                self.cue_style.setCurrentIndex(max(0, index))
            finally:
                self.cue_style.blockSignals(False)
            if not self.effects.hasFocus():
                self.effects.setText(cue.tags)
            play_res = self._controller.draft().play_res if self._controller.draft() else (1920, 1080)
            self.pos_x.setRange(0, play_res[0])
            self.pos_y.setRange(0, play_res[1])
            if cue.pos is not None:
                self.pos_x.setValue(cue.pos[0])
                self.pos_y.setValue(cue.pos[1])
            self._update_counter(cue)
            self._sync_enabled()
        finally:
            self._loading = False

    def _sync_enabled(self) -> None:
        cue = self._controller.cue(self._cue_id) if self._cue_id else None
        editable = cue is not None and not cue.locked and not self._running
        self.editor.setEnabled(editable)
        self.lock.setEnabled(cue is not None and not self._running)
        self.role.setEnabled(editable)
        self.cue_style.setEnabled(editable)
        self.effects.setEnabled(editable)
        self.pos_x.setEnabled(editable)
        self.pos_y.setEnabled(editable)
        self.clear_pos.setEnabled(editable and cue is not None and cue.pos is not None)
        self.pos_hint.setVisible(cue is not None)
        term_editable = not self._running
        for widget in (self.term_add, self.term_source, self.term_target):
            widget.setEnabled(term_editable)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers if self._running
                                   else QTableWidget.EditTrigger.DoubleClicked
                                   | QTableWidget.EditTrigger.SelectedClicked)
        self.novel_attach.setEnabled(not self._running)
        self.novel_consent.setEnabled(not self._running)
        for widget in (self.style_pick, self.style_add, self.style_font, self.style_size,
                       self.style_primary, self.style_outline_colour, self.style_back_colour,
                       self.style_bold, self.style_italic, self.style_underline,
                       self.style_strikeout, self.style_alignment,
                       self.style_margin_v, self.style_outline, self.style_shadow,
                       self.style_border, self.style_spacing, self.style_angle,
                       self.style_scale_x, self.style_scale_y, self.style_encoding,
                       self.max_chars):
            widget.setEnabled(not self._running)
        name = self.style_pick.currentData() or ""
        self.style_delete.setVisible(name not in ("", "Default", "Label"))
        self.style_delete.setEnabled(not self._running and name not in ("", "Default", "Label"))
        self._sync_term_buttons()

    def _on_text_changed(self) -> None:
        cue = self._controller.cue(self._cue_id) if self._cue_id else None
        if self._loading or cue is None:
            return
        text = self.editor.toPlainText()
        if "{" in text or "}" in text:
            self._show_error("Subtitle text cannot contain { or }.")
            return
        self._show_error("")
        self._update_counter(cue, text)
        self._save_timer.start()

    def _commit_text(self) -> None:
        cue = self._controller.cue(self._cue_id) if self._cue_id else None
        if cue is None or self._running:
            return
        text = self.editor.toPlainText()
        if text == cue.text:
            return
        if not self._controller.set_cue_text(cue.id, text):
            self._show_error("That text was not accepted; the cue keeps its previous value.")

    def _update_counter(self, cue, text: str | None = None) -> None:
        text = cue.text if text is None else text
        longest = max((len(line) for line in text.split("\n")), default=0)
        limit = self._controller.draft().style.max_chars if self._controller.draft() else 42
        tone = tokens.WARN if longest > limit else tokens.DIM2
        self.counter.setStyleSheet(f"color: {tone}; background: transparent;")
        self.counter.setText(f"{longest} / {limit} characters on the longest line")

    def _on_lock_toggled(self, checked: bool) -> None:
        if self._loading or not self._cue_id:
            return
        self._controller.set_cue_locked(self._cue_id, checked)
        self._sync_enabled()
        self._load_cue(force=False)

    def _on_role_changed(self, _index: int) -> None:
        if self._loading or not self._cue_id:
            return
        self._controller.set_cue_role(self._cue_id, self.role.currentData())
        self._load_cue(force=False)

    def _on_cue_style_changed(self, _index: int) -> None:
        if self._loading or not self._cue_id:
            return
        self._controller.set_cue_style(self._cue_id, self.cue_style.currentData() or "")

    def _on_effects_changed(self) -> None:
        if self._loading or not self._cue_id:
            return
        if not self._controller.set_cue_tags(self._cue_id, self.effects.text()):
            self._load_cue(force=True)

    def _on_position_spin(self) -> None:
        if self._loading or not self._cue_id:
            return
        self._controller.set_cue_pos(self._cue_id, self.pos_x.value(), self.pos_y.value())

    def _on_clear_position(self) -> None:
        if self._loading or not self._cue_id:
            return
        self._controller.clear_cue_pos(self._cue_id)
        self._load_cue(force=False)

    def _show_error(self, message: str) -> None:
        self.inline_error.setText(message)
        self.inline_error.setVisible(bool(message))

    # --- style page --------------------------------------------------------

    def _load_style(self, *, force: bool) -> None:
        draft = self._controller.draft()
        if draft is None:
            return
        names = self._controller.style_names()
        current = self.style_pick.currentData() or "Default"
        self._loading = True
        try:
            if [self.style_pick.itemData(i) for i in range(self.style_pick.count())] != names:
                self.style_pick.clear()
                for name in names:
                    self.style_pick.addItem(name, name)
                index = self.style_pick.findData(current)
                self.style_pick.setCurrentIndex(max(0, index))
            name = self.style_pick.currentData() or "Default"
            spec = self._controller.style_spec(name) or draft.style
            self.style_delete.setVisible(name not in ("Default", "Label"))
            self.style_delete.setEnabled(not self._running and name not in ("Default", "Label"))
            if force or not self.style_font.hasFocus():
                self.style_font.setText(spec.font_name)
            if force or not self.style_primary.hasFocus():
                self.style_primary.setText(spec.primary_colour)
            if force or not self.style_outline_colour.hasFocus():
                self.style_outline_colour.setText(spec.outline_colour)
            if force or not self.style_back_colour.hasFocus():
                self.style_back_colour.setText(spec.back_colour)
            for widget, value in ((self.style_size, spec.resolved_size()),
                                  (self.style_margin_v, spec.margin_v),
                                  (self.max_chars, draft.style.max_chars)):
                if widget.value() != value:
                    widget.setValue(value)
            index = self.style_alignment.findData(spec.alignment)
            if index >= 0 and index != self.style_alignment.currentIndex():
                self.style_alignment.setCurrentIndex(index)
            for widget, value in ((self.style_outline, spec.outline),
                                  (self.style_shadow, spec.shadow),
                                  (self.style_spacing, spec.spacing),
                                  (self.style_angle, spec.angle)):
                if abs(widget.value() - value) > 1e-6:
                    widget.setValue(value)
            self.style_bold.setChecked(spec.bold)
            self.style_italic.setChecked(spec.italic)
            self.style_underline.setChecked(spec.underline)
            self.style_strikeout.setChecked(spec.strikeout)
            for widget, value in ((self.style_scale_x, spec.scale_x),
                                  (self.style_scale_y, spec.scale_y),
                                  (self.style_encoding, spec.encoding)):
                if widget.value() != value:
                    widget.setValue(value)
            index = self.style_border.findData(spec.border_style)
            if index >= 0 and index != self.style_border.currentIndex():
                self.style_border.setCurrentIndex(index)
        finally:
            self._loading = False

    def _style_changes(self) -> dict:
        return {
            "font_name": self.style_font.text().strip() or "Arial",
            "font_size": self.style_size.value(),
            "primary_colour": self.style_primary.text().strip() or "&H00FFFFFF",
            "outline_colour": self.style_outline_colour.text().strip() or "&H00000000",
            "back_colour": self.style_back_colour.text().strip() or "&H00000000",
            "bold": self.style_bold.isChecked(),
            "italic": self.style_italic.isChecked(),
            "underline": self.style_underline.isChecked(),
            "strikeout": self.style_strikeout.isChecked(),
            "scale_x": self.style_scale_x.value(),
            "scale_y": self.style_scale_y.value(),
            "encoding": self.style_encoding.value(),
            "alignment": self.style_alignment.currentData() or 2,
            "margin_v": self.style_margin_v.value(),
            "outline": round(self.style_outline.value(), 2),
            "shadow": round(self.style_shadow.value(), 2),
            "border_style": self.style_border.currentData() or 1,
            "spacing": round(self.style_spacing.value(), 2),
            "angle": round(self.style_angle.value(), 2),
        }

    def _on_style_changed(self, *_args) -> None:
        if self._loading or self._controller.draft() is None:
            return
        name = self.style_pick.currentData() or "Default"
        self._controller.set_style(name, max_chars=self.max_chars.value(),
                                   **self._style_changes())

    def _on_style_picked(self, _index: int) -> None:
        if not self._loading:
            self._load_style(force=True)

    def _on_add_style(self) -> None:
        draft = self._controller.draft()
        if draft is None:
            return
        existing = set(self._controller.style_names())
        number = 1
        while f"Style {number}" in existing:
            number += 1
        name = f"Style {number}"
        base = self._controller.style_spec(self.style_pick.currentData() or "Default") or draft.style
        self._controller.set_style(name, **base.to_dict())
        QTimer.singleShot(0, lambda: self._select_style(name))

    def _on_delete_style(self) -> None:
        name = self.style_pick.currentData()
        if not name or name in ("Default", "Label"):
            return
        self._controller.remove_style(name)
        QTimer.singleShot(0, lambda: self._select_style("Default"))

    def _select_style(self, name: str) -> None:
        index = self.style_pick.findData(name)
        if index >= 0:
            self.style_pick.setCurrentIndex(index)
            self._load_style(force=True)

    # --- glossary ----------------------------------------------------------

    def _load_glossary(self) -> None:
        draft = self._controller.draft()
        terms = list(draft.glossary) if draft is not None else []
        signature = tuple((term.source, term.target, term.status) for term in terms)
        if signature == self._glossary_signature:
            return
        self._glossary_signature = signature
        self._loading = True
        try:
            self.table.setRowCount(len(terms))
            for row, term in enumerate(terms):
                source = QTableWidgetItem(term.source)
                source.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                source.setToolTip(f"seen in {term.count} cue(s)")
                target = QTableWidgetItem(term.target)
                target.setToolTip("Double-click to edit")
                status = QTableWidgetItem(STATUS_TEXT.get(term.status, term.status))
                status.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                status.setForeground(_colour(STATUS_COLOUR.get(term.status, tokens.DIM)))
                self.table.setItem(row, 0, source)
                self.table.setItem(row, 1, target)
                self.table.setItem(row, 2, status)
            self.table.resizeRowsToContents()
        finally:
            self._loading = False
        self._sync_term_buttons()

    def _selected_term(self) -> str | None:
        row = self.table.currentRow()
        item = self.table.item(row, 0) if row >= 0 else None
        return item.text() if item is not None else None

    def _on_term_edited(self, item: QTableWidgetItem) -> None:
        if self._loading or item.column() != 1:
            return
        source_item = self.table.item(item.row(), 0)
        if source_item is None:
            return
        # Defer: `set_term` emits draft_changed synchronously, and rebuilding
        # this table inside its own itemChanged handler would delete the item
        # Qt is still processing.
        source, target = source_item.text(), item.text()
        QTimer.singleShot(0, lambda: self._commit_term(source, target))

    def _commit_term(self, source: str, target: str) -> None:
        self._controller.set_term(source, target)
        self._glossary_signature = None

    def _set_selected_status(self, status: str) -> None:
        if self._running:
            return
        source = self._selected_term()
        if source:
            self._controller.set_term(source, status=status)
            self._glossary_signature = None

    def _remove_selected_term(self) -> None:
        if self._running:
            return
        source = self._selected_term()
        if source:
            self._controller.remove_term(source)
            self._glossary_signature = None
            self._load_glossary()

    def _on_add_term(self) -> None:
        if self._running:
            return
        source = self.term_source.text().strip()
        target = self.term_target.text().strip()
        if not source:
            return
        if self._controller.add_term(source, target):
            self.term_source.clear()
            self.term_target.clear()
            self._glossary_signature = None

    def _sync_term_buttons(self) -> None:
        has = self._selected_term() is not None and not self._running
        for button in (self.term_approve, self.term_lock, self.term_reject, self.term_remove):
            button.setEnabled(has)

    # --- reference ---------------------------------------------------------

    def _on_attach_novel(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _filter = QFileDialog.getOpenFileName(
            self, "Attach source novel", "", "Text files (*.txt *.md);;All files (*)")
        if path:
            if self._controller.attach_novel(path):
                self._novel_signature = None
                self._load_novel()

    def _on_consent_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._controller.set_novel_enabled(checked)
        self._novel_signature = None

    def _load_novel(self) -> None:
        draft = self._controller.draft()
        novel = draft.novel if draft is not None else None
        signature = (novel.path if novel else "", novel.enabled if novel else False,
                     novel.digest if novel else "", novel.excerpts if novel else 0)
        if signature == self._novel_signature:
            return
        self._novel_signature = signature
        self._loading = True
        try:
            if novel is None or not novel.path:
                self.novel_path.setText("No source novel attached")
                self.novel_consent.setChecked(False)
                self.novel_consent.setEnabled(False)
                return
            name = novel.path.replace("\\", "/").rsplit("/", 1)[-1]
            state = f"{novel.chars:,} characters" if novel.chars else "not read yet"
            self.novel_path.setText(f"{name}  ·  {state}")
            self.novel_path.setToolTip(novel.path)
            self.novel_consent.setEnabled(True)
            self.novel_consent.setChecked(novel.enabled)
        finally:
            self._loading = False

    def _refresh_novel(self) -> None:
        excerpts = self._controller.novel_preview(limit=4)
        if not excerpts:
            self.novel_excerpts.setPlainText(
                "No excerpts selected. Attach a novel, add a few glossary terms, and try again.")
            return
        self.novel_excerpts.setPlainText("\n\n".join(
            f"[{item['id']}] “{item['text']}”" for item in excerpts))


def _spin(low: int, high: int, value: int) -> QSpinBox:
    widget = QSpinBox()
    widget.setRange(low, high)
    widget.setValue(value)
    return widget


def _double_spin(low: float, high: float, value: float) -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setRange(low, high)
    widget.setDecimals(1)
    widget.setSingleStep(0.5)
    widget.setValue(value)
    return widget


def _wrap_row(*widgets) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(tokens.px(10))
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch(1)
    return row


def _clock(centiseconds: int) -> str:
    seconds, centis = divmod(max(0, int(centiseconds)), 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def _colour(value: str):
    from PySide6.QtGui import QColor

    return QColor(value)