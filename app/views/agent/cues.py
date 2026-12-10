"""The cue list: one painted row per subtitle event, with review flags.

A list model rather than a widget per cue: a full episode is several hundred
rows and a draft is refreshed after every batch. Each row keeps the three
things a reviewer decides on -- when, what the agent wrote, and what the OCR
actually saw -- visible at once, so a mistranslated line can be recognised
without opening the inspector.

The list is the stage's lower half, so it follows the stage's rules: the
header is the workbench's uppercase section header, the filter is the same
segmented control the queue uses, and a selected row is the same
`ROW_SELECTED` fill with an `ACC_DIM` edge as a selected queue row.
"""
from __future__ import annotations

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListView,
    QStackedLayout,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from app.theme import tokens
from app.views.agent.common import font, muted_label
from app.widgets.base import SectionHeader, SegmentedControl

CUE_ROLE = Qt.ItemDataRole.UserRole + 1
FILTER_ALL = "all"
FILTER_ISSUES = "issues"
FILTER_LABELS = "labels"
FILTER_OPEN = "open"
FILTERS = (FILTER_ALL, FILTER_ISSUES, FILTER_LABELS, FILTER_OPEN)
FLAG_TEXT = {"too_long": "too long", "placement": "placement", "missing": "missing",
             "untranslated": "untranslated", "term": "term"}
NO_CUES = "No cues yet. Generate a draft, or import an ASS to review."
NO_MATCHES = "No cue matches this filter."


def format_seconds(centiseconds: int) -> str:
    centiseconds = max(0, int(centiseconds))
    seconds, centis = divmod(centiseconds, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"
    return f"{minutes:02d}:{seconds:02d}.{centis:02d}"


def visible_cues(cues, mode: str):
    if mode == FILTER_ALL:
        return list(cues)
    if mode == FILTER_ISSUES:
        return [cue for cue in cues if cue.flags]
    if mode == FILTER_LABELS:
        return [cue for cue in cues if cue.role == "label"]
    return [cue for cue in cues if not cue.has_text()]


def filter_labels(cues) -> list[str]:
    # The counts live in the section header, where they do not make four
    # segments wide enough to raise the whole window's minimum width.
    return ["All", "Issues", "Labels", "Open"]


class CueListModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._all = []
        self._visible = []
        self._mode = FILTER_ALL

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._visible)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self._visible):
            return None
        cue = self._visible[index.row()]
        if role == CUE_ROLE:
            return cue
        if role == Qt.ItemDataRole.DisplayRole:
            return f"{format_seconds(cue.start_cs)} {cue.text or cue.source_text}"
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{cue.source_text}\n\n{cue.text}"
        return None

    def set_cues(self, cues, mode: str | None = None) -> None:
        self.beginResetModel()
        self._all = list(cues)
        if mode is not None:
            self._mode = mode
        self._visible = visible_cues(self._all, self._mode)
        self.endResetModel()

    def set_mode(self, mode: str) -> None:
        self.set_cues(self._all, mode)

    def mode(self) -> str:
        return self._mode

    def cue_at(self, row: int):
        return self._visible[row] if 0 <= row < len(self._visible) else None

    def row_of(self, cue_id: str) -> int:
        return next((row for row, cue in enumerate(self._visible) if cue.id == cue_id), -1)

    def total(self) -> int:
        return len(self._all)


class CueDelegate(QStyledItemDelegate):
    """One row: time and tags, the translated line, the OCR source line.

    The selected row uses the review queue's own selection treatment -- a
    `ROW_SELECTED` fill with an `ACC_DIM` edge -- so a `Cues` row and a queue
    row read as the same kind of object. Hover gets the fill alone: a border
    that follows the mouse would compete with the selection inside a busy
    stage.
    """

    def __init__(self, panel: "CuePanel"):
        super().__init__(panel)
        self._panel = panel
        self._time_font = font(tokens.FONT_SIZE_XS)
        self._text_font = font(tokens.FONT_SIZE_BODY)
        self._source_font = font(tokens.FONT_SIZE_XS)
        self._role_font = font(tokens.FONT_SIZE_XS, 600)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        height = (QFontMetrics(self._time_font).height() + QFontMetrics(self._text_font).height()
                  + QFontMetrics(self._source_font).height() + tokens.px(24))
        return QSize(tokens.px(260), height)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        cue = index.data(CUE_ROLE)
        if cue is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect).adjusted(tokens.px(6), tokens.px(2), -tokens.px(6), -tokens.px(2))
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            painter.setPen(QPen(QColor(tokens.ACC_DIM), 1))
            painter.setBrush(QColor(tokens.ROW_SELECTED))
            painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), tokens.RADIUS_ROW,
                                    tokens.RADIUS_ROW)
        elif hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tokens.ROW_HOVER))
            painter.drawRoundedRect(rect, tokens.RADIUS_ROW, tokens.RADIUS_ROW)
        else:
            # A hairline, inset past the card's own gutter, keeps the rows
            # legible without drawing a second selection edge.
            painter.setPen(QPen(QColor(tokens.LINE), 1))
            painter.drawLine(QPointF(rect.left() + tokens.px(9), rect.bottom() + tokens.px(2)),
                             QPointF(rect.right() - tokens.px(9), rect.bottom() + tokens.px(2)))
        inner = rect.adjusted(tokens.px(9), tokens.px(7), -tokens.px(9), -tokens.px(6))
        time_text = f"{format_seconds(cue.start_cs)} → {format_seconds(cue.end_cs)}"
        painter.setFont(self._time_font)
        top_height = painter.fontMetrics().height()
        painter.setPen(QColor(tokens.DIM2))
        painter.drawText(QRectF(inner.left(), inner.top(), inner.width() - tokens.px(80), top_height),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), time_text)
        self._paint_tags(painter, inner, cue)
        # The translated line, or a dim "untranslated" placeholder.
        painter.setFont(self._text_font)
        text_height = painter.fontMetrics().height()
        text_rect = QRectF(inner.left(), inner.top() + top_height, inner.width(), text_height)
        shown = cue.text.replace("\n", " / ") if cue.has_text() else "— not translated —"
        painter.setPen(QColor(tokens.TXT if cue.has_text() else tokens.DIM2))
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         painter.fontMetrics().elidedText(shown, Qt.TextElideMode.ElideRight,
                                                          int(text_rect.width())))
        # The source line stays visible when the agent changed it.
        painter.setFont(self._source_font)
        source_height = painter.fontMetrics().height()
        source_rect = QRectF(inner.left(), text_rect.bottom(), inner.width(), source_height)
        painter.setPen(QColor(tokens.DIM2))
        source = cue.source_text.replace("\n", " / ")
        if source != cue.text.replace("\n", " / "):
            painter.drawText(source_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                             painter.fontMetrics().elidedText(source, Qt.TextElideMode.ElideRight,
                                                              int(source_rect.width())))
        if cue.locked:
            painter.setFont(self._role_font)
            painter.setPen(QColor(tokens.ACC))
            painter.drawText(QRectF(inner.right() - tokens.px(18), inner.top(),
                                    tokens.px(18), top_height),
                             int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), "◆")
        painter.restore()

    def _paint_tags(self, painter: QPainter, inner: QRectF, cue) -> None:
        painter.setFont(self._role_font)
        metrics = QFontMetrics(self._role_font)
        tags: list[tuple[str, str]] = []
        if cue.role == "label":
            tags.append(("label", tokens.BLUE))
        for flag in cue.flags[:2]:
            tags.append((FLAG_TEXT.get(flag, flag), tokens.WARN))
        x = inner.right() - tokens.px(22)
        for text, colour in reversed(tags):
            width = metrics.horizontalAdvance(text) + tokens.px(8)
            x -= width
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tokens.BADGE_BG))
            painter.drawRoundedRect(QRectF(x, inner.top(), width, metrics.height() + tokens.px(2)),
                                    tokens.RADIUS_XS + 1, tokens.RADIUS_XS + 1)
            painter.setPen(QColor(colour))
            painter.drawText(QRectF(x, inner.top(), width, metrics.height() + tokens.px(2)),
                             int(Qt.AlignmentFlag.AlignCenter), text)
            x -= tokens.px(4)


class CuePanel(QWidget):
    cue_selected = Signal(str)
    cue_activated = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("AgentCuePanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._model = CueListModel(self)
        self._cues = []

        header = QVBoxLayout()
        header.setContentsMargins(tokens.px(12), tokens.px(8), tokens.px(12), tokens.px(6))
        header.setSpacing(tokens.px(5))
        self.counts = muted_label("", size=tokens.FONT_SIZE_XS)
        self.title = SectionHeader("Cues", trailing=self.counts)
        header.addWidget(self.title)
        self.filter = SegmentedControl(filter_labels([]))
        self.filter.current_changed.connect(self._on_filter_changed)
        header.addWidget(self.filter)

        # Parent the list at construction. A bare QListView added to a
        # QStackedLayout that is not installed yet is shown by Qt as a
        # parentless 256x192 window -- the blank "OCR Manager" frame that
        # flashed up when the Subtitle Agent opened. `tests/ui/
        # test_stray_windows.py::test_the_agent_cue_list_has_a_parent...`
        # pins it.
        self.view = QListView(self)
        self.view.setObjectName("AgentCueList")
        self.view.setModel(self._model)
        self.view.setItemDelegate(CueDelegate(self))
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setMouseTracking(True)
        self.view.setFrameShape(QListView.Shape.NoFrame)
        self.view.selectionModel().currentChanged.connect(self._on_current_changed)
        self.view.doubleClicked.connect(self._on_double_clicked)

        self.empty = muted_label(NO_CUES, size=tokens.FONT_SIZE_SM, wrap=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stack = QStackedLayout()
        stack.setContentsMargins(tokens.px(12), 0, tokens.px(12), 0)
        stack.addWidget(self.view)
        stack.addWidget(self.empty)
        self._stack = stack

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addLayout(stack, 1)
        self._update_empty()

    def set_cues(self, cues, *, keep: str | None = None) -> None:
        self._cues = list(cues)
        self._model.set_cues(self._cues)
        self.filter.set_texts(filter_labels(self._cues))
        self.counts.setText(self._counts_text())
        self._update_empty()
        if keep:
            self.select(keep)

    def set_filter(self, mode: str) -> None:
        if mode not in FILTERS:
            return
        self.filter.set_current(FILTERS.index(mode))
        self._apply_mode(mode)

    def _on_filter_changed(self, index: int) -> None:
        self._apply_mode(FILTERS[index])

    def _apply_mode(self, mode: str) -> None:
        current = self.current_id()
        self._model.set_mode(mode)
        self.counts.setText(self._counts_text())
        self._update_empty()
        if current:
            self.select(current)

    def filter_mode(self) -> str:
        return self._model.mode()

    def current_id(self) -> str | None:
        cue = self._model.cue_at(self.view.currentIndex().row())
        return cue.id if cue is not None else None

    def select(self, cue_id: str) -> None:
        row = self._model.row_of(cue_id)
        if row < 0:
            return
        index = self._model.index(row, 0)
        self.view.setCurrentIndex(index)
        self.view.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)

    def refresh_cue(self, cue_id: str) -> None:
        self.set_cues(self._cues, keep=topmost(self.current_id(), cue_id))

    def _counts_text(self) -> str:
        issues = sum(1 for cue in self._cues if cue.flags)
        open_count = sum(1 for cue in self._cues if not cue.has_text())
        return f"{len(self._cues)} cues · {issues} flagged · {open_count} open"

    def _update_empty(self) -> None:
        empty = self._model.rowCount() == 0
        self.empty.setText(NO_MATCHES if self._cues else NO_CUES)
        self._stack.setCurrentIndex(1 if empty else 0)

    def _on_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        cue = self._model.cue_at(current.row()) if current.isValid() else None
        if cue is not None:
            self.cue_selected.emit(cue.id)

    def _on_double_clicked(self, index: QModelIndex) -> None:
        cue = self._model.cue_at(index.row())
        if cue is not None:
            self.cue_activated.emit(cue.id)


def topmost(selected: str | None, changed: str | None) -> str | None:
    return selected or changed