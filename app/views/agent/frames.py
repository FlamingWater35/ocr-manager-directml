"""A small filmstrip under the agent's player: five frames around the playhead.

The player itself is the only decoder, but a still is the only way to see what
a cue is covering without scrubbing frame by frame. The strip asks the
controller's frame cache for five times, paints a pending tile until the
decoder answers, and seeks when a tile is clicked.

Frames are cached by `ProjectController`, so moving around one cue costs one
decode per new time, not one per repaint. The strip never starts its own
decoder or subprocess.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app.imaging import bgr_to_qimage
from app.theme import tokens
from app.views.agent.common import muted_label

OFFSETS = (-1.5, -0.75, 0.0, 0.75, 1.5)
TILE_WIDTH = 82
TILE_HEIGHT = 46


class FrameTile(QWidget):
    clicked = Signal(float)

    def __init__(self, seconds: float = 0.0, parent: QWidget | None = None):
        super().__init__(parent)
        self._seconds = seconds
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Seek to this frame")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.px(2))
        self.image = QLabel()
        self.image.setObjectName("AgentFrame")
        self.image.setFixedSize(tokens.px(TILE_WIDTH), tokens.px(TILE_HEIGHT))
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setText("…")
        self.caption = muted_label("", size=tokens.FONT_SIZE_XS)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.image)
        layout.addWidget(self.caption)
        self.set_seconds(seconds)

    def seconds(self) -> float:
        return self._seconds

    def set_seconds(self, seconds: float) -> None:
        self._seconds = max(0.0, float(seconds))
        tenths = int(round(self._seconds * 10))
        minutes, rest = divmod(tenths, 600)
        whole, tenth = divmod(rest, 10)
        self.caption.setText(f"{minutes}:{whole:02d}.{tenth}")

    def set_image(self, image: QImage | None) -> None:
        if image is None or image.isNull():
            self.image.setPixmap(QPixmap())
            self.image.setText("…")
            return
        self.image.setText("")
        self.image.setPixmap(QPixmap.fromImage(image).scaled(
            self.image.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._seconds)
            event.accept()
            return
        super().mousePressEvent(event)


class FrameStrip(QWidget):
    """Five stills around one time; clicking a still seeks there."""

    seek_requested = Signal(float)

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("AgentFrameStrip")
        self._controller = controller
        self._times: tuple[float, ...] = ()
        self._bound_name = ""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(tokens.px(12), 0, tokens.px(12), tokens.px(4))
        layout.setSpacing(tokens.px(4))
        self.tiles: list[FrameTile] = []
        for _ in OFFSETS:
            tile = FrameTile()
            tile.clicked.connect(self.seek_requested)
            layout.addWidget(tile)
            self.tiles.append(tile)
        layout.addStretch(1)
        controller.frame_ready.connect(self._on_frame_ready)

    def refresh(self, seconds: float) -> None:
        duration = self._controller.duration()
        name = self._controller.name() or ""
        if duration <= 0:
            self.clear()
            return
        base = max(0.0, min(float(seconds), duration))
        times = tuple(round(max(0.0, min(duration, base + offset)), 2) for offset in OFFSETS)
        if times == self._times and name == self._bound_name:
            return
        self._times = times
        self._bound_name = name
        for tile, time in zip(self.tiles, times):
            tile.set_seconds(time)
            image = self._controller.frame(time)
            tile.set_image(bgr_to_qimage(image) if image is not None else None)
        missing = [time for time, tile in zip(times, self.tiles)
                   if tile.image.pixmap().isNull() and not self._controller.frame_unavailable(time)]
        if missing:
            self._controller.request_frames(list(missing))

    def clear(self) -> None:
        self._times = ()
        self._bound_name = ""
        for tile in self.tiles:
            tile.set_image(None)

    def _on_frame_ready(self, name: str, time: float) -> None:
        if name != (self._controller.name() or ""):
            return
        for tile, tile_time in zip(self.tiles, self._times):
            if abs(tile_time - float(time)) < 0.005:
                image = self._controller.frame(tile_time)
                tile.set_image(bgr_to_qimage(image) if image is not None else None)