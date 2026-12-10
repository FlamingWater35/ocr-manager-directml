r"""The agent's preview: one player, plus a painted cue overlay and a handle.

The picture is the app's existing `VideoPlayer` -- the same GPU-decoded
pipeline, the same one seek mode, no second decoder (AGENTS.md explains why
that matters). What is new is painted *over* the picture:

- the selected cue (and any other cue on screen at the playhead) drawn at its
  ASS position and size, so a translation can be judged in place;
- a small draggable anchor for a label, which writes `\pos(x, y)` back into
  the draft.

The overlay itself is transparent to the mouse; only the handle accepts a
drag. That keeps click-to-seek on the player working everywhere except the
16-pixel anchor the user is deliberately holding.
"""
from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from app.theme import tokens
from app.views.player import VideoPlayer

COLOUR_RE = re.compile(r"&H([0-9A-Fa-f]{8})")
DEFAULT_PRIMARY = "#ffffff"
DEFAULT_OUTLINE = "#000000"
HANDLE_SIZE = 18


def ass_colour(value: str, fallback: str) -> QColor:
    """`&HAABBGGRR` (ASS, alpha inverted) to a QColor; fallback on anything else."""
    match = COLOUR_RE.fullmatch((value or "").strip())
    if match is None:
        return QColor(fallback)
    number = int(match.group(1), 16)
    red = number & 0xFF
    green = (number >> 8) & 0xFF
    blue = (number >> 16) & 0xFF
    alpha = 255 - ((number >> 24) & 0xFF)
    return QColor(red, green, blue, alpha)


class CueOverlay(QWidget):
    """Paints the cues on screen at the playhead; never takes the mouse."""

    def __init__(self, surface: QWidget):
        super().__init__(surface)
        self.setObjectName("AgentOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._cues = []
        self._play_res = (1920, 1080)
        self._style = None
        self._styles: dict = {}
        self._selected = None
        self._position = 0.0

    def set_draft(self, cues, play_res, style, styles=None) -> None:
        self._cues = list(cues)
        self._play_res = tuple(play_res)
        self._style = style
        self._styles = dict(styles or {})
        self.update()

    def set_selected(self, cue_id: str | None) -> None:
        self._selected = cue_id
        self.update()

    def set_position(self, seconds: float) -> None:
        self._position = max(0.0, float(seconds))
        self.update()

    def play_res(self) -> tuple[int, int]:
        return self._play_res

    def selected_cue(self):
        return next((cue for cue in self._cues if cue.id == self._selected), None)

    def anchor_point(self, cue) -> QPointF | None:
        """The ASS anchor in this widget's coordinates."""
        surface = self.parentWidget()
        picture = surface.picture_rect() if surface is not None else QRectF(self.rect())
        if picture.width() <= 0 or picture.height() <= 0:
            return None
        width, height = self._play_res
        style = self._spec_for(cue)
        if cue.pos is not None:
            x = picture.left() + picture.width() * cue.pos[0] / max(1, width)
            y = picture.top() + picture.height() * cue.pos[1] / max(1, height)
        else:
            margin = style.margin_v if style is not None else 30
            x = picture.center().x()
            y = picture.bottom() - picture.height() * margin / max(1, height)
        return QPointF(x, y)

    def _spec_for(self, cue):
        if cue.style and cue.style in self._styles:
            return self._styles[cue.style]
        if self._styles:
            return self._styles.get("Label" if cue.role == "label" else "Default",
                                    self._style)
        return self._style

    def visible_cues(self):
        if self._selected:
            cue = self.selected_cue()
            if cue is not None:
                active = [item for item in self._cues
                          if item.start_cs / 100.0 <= self._position <= item.end_cs / 100.0 + 0.2]
                return [cue] + [item for item in active if item.id != cue.id]
        return [cue for cue in self._cues
                if cue.start_cs / 100.0 <= self._position <= cue.end_cs / 100.0 + 0.2]

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        picture = self.parentWidget().picture_rect() if self.parentWidget() is not None else QRectF(self.rect())
        if picture.height() <= 0:
            painter.end()
            return
        for cue in self.visible_cues():
            if cue.has_text() and cue.role in ("dialogue", "label"):
                self._paint_cue(painter, cue, picture)
        painter.end()

    def _paint_cue(self, painter: QPainter, cue, picture: QRectF) -> None:
        anchor = self.anchor_point(cue)
        if anchor is None:
            return
        style = self._spec_for(cue)
        if style is None:
            return
        size = style.resolved_size() * picture.height() / max(1, self._play_res[1])
        if size < 5:
            return
        font = QFont(style.font_name)
        # Points, not pixels: a pixel-sized QFont reports pointSize() == -1 and
        # a later Qt round trip logs a warning (the theme test forbids it). The
        # 4/3 keeps the ASS pixel size on screen at the usual 96 dpi.
        font.setPointSizeF(tokens.font_pt(size * 4.0 / 3.0))
        font.setBold(_tag_switch(cue.tags, "b", style.bold))
        font.setItalic(_tag_switch(cue.tags, "i", style.italic))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        lines = [line for line in cue.text.split("\n") if line]
        line_height = metrics.height()
        block_height = line_height * len(lines)
        alignment = int(_tag_number(cue.tags, "an", style.alignment))
        if alignment not in range(1, 10):
            alignment = style.alignment
        if alignment in (7, 8, 9):
            top = anchor.y()
        elif alignment in (4, 5, 6):
            top = anchor.y() - block_height / 2
        else:
            top = anchor.y() - block_height
        primary = ass_colour(style.primary_colour, DEFAULT_PRIMARY)
        outline = ass_colour(style.outline_colour, DEFAULT_OUTLINE)
        outline_width = max(1.0, _tag_number(cue.tags, "bord", style.outline)
                            * picture.height() / max(1, self._play_res[1]))
        bounds: QRectF | None = None
        for index, line in enumerate(lines):
            baseline = top + line_height * (index + 1) - metrics.descent()
            width = metrics.horizontalAdvance(line)
            if alignment in (1, 4, 7):
                left = anchor.x()
            elif alignment in (3, 6, 9):
                left = anchor.x() - width
            else:
                left = anchor.x() - width / 2.0
            path = QPainterPath()
            path.addText(left, baseline, font, line)
            painter.setPen(QPen(outline, outline_width, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(primary)
            painter.drawPath(path)
            line_rect = QRectF(left, baseline - metrics.ascent(), width, line_height)
            bounds = line_rect if bounds is None else bounds.united(line_rect)
        if bounds is not None and cue.id == self._selected:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            pen = QPen(QColor(tokens.ACC), max(1.0, tokens.UI_SCALE))
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(bounds.adjusted(-4, -3, 4, 3), 3, 3)


def _tag_number(tags: str, name: str, fallback: float) -> float:
    match = re.search(r"\\" + re.escape(name) + r"\(?\s*(-?[0-9.]+)", tags or "")
    if match is None:
        return float(fallback)
    try:
        return float(match.group(1))
    except ValueError:
        return float(fallback)


def _tag_switch(tags: str, name: str, fallback: bool) -> bool:
    r"""`\b1`/`\b0` (and `\i1`/`\i0`) override the style in the preview."""
    match = re.search(r"\\" + re.escape(name) + r"([01])", tags or "")
    return fallback if match is None else match.group(1) == "1"


class AnchorHandle(QWidget):
    """The draggable label anchor, in PlayRes coordinates."""

    moved = Signal(int, int)

    def __init__(self, surface: QWidget, overlay: CueOverlay):
        super().__init__(surface)
        self.setObjectName("AgentAnchor")
        self.setFixedSize(tokens.px(HANDLE_SIZE), tokens.px(HANDLE_SIZE))
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setToolTip("Drag to place this cue")
        self._overlay = overlay
        self._dragging = False
        self._offset = QPointF()
        self._cue = None
        self.hide()

    def place(self, cue, visible: bool) -> None:
        self._cue = cue
        if not visible or cue is None:
            self.hide()
            return
        point = self._overlay.anchor_point(cue)
        if point is None:
            self.hide()
            return
        self.move(int(point.x() - self.width() / 2), int(point.y() - self.height() / 2))
        self.show()
        self.raise_()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        centre = QPointF(self.width() / 2, self.height() / 2)
        painter.setPen(QPen(QColor(0, 0, 0, 170), 2))
        painter.setBrush(QColor(tokens.ACC))
        painter.drawEllipse(centre, self.width() / 2 - 2, self.height() / 2 - 2)
        painter.setPen(QPen(QColor(tokens.PRIMARY_TEXT), max(1, tokens.px(1))))
        painter.drawLine(QPointF(centre.x() - 4, centre.y()), QPointF(centre.x() + 4, centre.y()))
        painter.drawLine(QPointF(centre.x(), centre.y() - 4), QPointF(centre.x(), centre.y() + 4))
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._cue is None:
            return
        self._dragging = True
        self._offset = event.position() - QPointF(self.width() / 2, self.height() / 2)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self._dragging or self._cue is None:
            return
        surface = self.parentWidget()
        centre = surface.mapFromGlobal(event.globalPosition().toPoint())
        picture = surface.picture_rect()
        width, height = self._overlay.play_res()
        if picture.width() <= 0 or picture.height() <= 0:
            return
        x = (centre.x() - picture.left()) / picture.width() * width
        y = (centre.y() - picture.top()) / picture.height() * height
        x = max(0, min(width, int(round(x))))
        y = max(0, min(height, int(round(y))))
        self.moved.emit(x, y)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False
        event.accept()


class AgentPreview(QWidget):
    position_edited = Signal(str, int, int)

    def __init__(self, parent: QWidget | None = None, *, animated: bool = True):
        super().__init__(parent)
        self.setObjectName("AgentPreview")
        self.player = VideoPlayer(self, animated=animated)
        self.overlay = CueOverlay(self.player.surface)
        self.handle = AnchorHandle(self.player.surface, self.overlay)
        self.overlay.setGeometry(self.player.surface.rect())
        self.player.surface.installEventFilter(self)
        self.player.position_changed.connect(self.overlay.set_position)
        self.handle.moved.connect(self._on_handle_moved)
        self._selected = None
        self._cues = []
        self._editable = False
        self._path = ""

        from PySide6.QtWidgets import QVBoxLayout

        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.player)

    # --- binding -----------------------------------------------------------

    def set_source(self, path: str) -> None:
        if path == self._path:
            return
        self._path = path or ""
        self.player.set_source(self._path or None)

    def set_draft(self, cues, play_res, style, styles=None, *, editable: bool = True) -> None:
        self._cues = list(cues)
        self.overlay.set_draft(self._cues, play_res, style, styles)
        self._editable = editable
        self.set_selected(self._selected)

    def set_selected(self, cue_id: str | None, *, seek: bool = False) -> None:
        self._selected = cue_id
        self.overlay.set_selected(cue_id)
        cue = next((item for item in self._cues if item.id == cue_id), None)
        self.handle.place(cue, bool(self._editable and cue is not None))
        if cue is not None:
            self.overlay.set_position(cue.start_cs / 100.0)
            if seek:
                self.player.pause()
                self.player.seek(cue.start_cs / 100.0)

    def selected_id(self) -> str | None:
        return self._selected

    def set_active(self, active: bool) -> None:
        if not active:
            self.player.pause()
        if active:
            self.player.surface.setFocus(Qt.FocusReason.OtherFocusReason)

    def seek(self, seconds: float) -> None:
        self.player.seek(seconds)

    def shutdown(self) -> None:
        self.player.pause()

    # --- events ------------------------------------------------------------

    def eventFilter(self, watched, event) -> bool:
        if watched is self.player.surface and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.overlay.setGeometry(self.player.surface.rect())
            cue = next((item for item in self._cues if item.id == self._selected), None)
            self.handle.place(cue, bool(self._editable and cue is not None and cue.role == "label"))
        return super().eventFilter(watched, event)

    def _on_handle_moved(self, x: int, y: int) -> None:
        if self._selected:
            self.position_edited.emit(self._selected, int(x), int(y))