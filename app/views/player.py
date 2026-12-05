"""The built-in video player: watch the source, jump to a frame, check a line.

Why Qt Multimedia, and what the numbers were
    `QMediaPlayer` hands decoding to the platform's media backend, which on
    Windows is the FFmpeg backend running D3D11VA -- so the GPU's video engine
    decodes, not a core of the CPU. Measured on this machine with the 4K
    reference clip: 3% of one core while playing, 26-31 frames a second
    delivered, against 210 fps of *raw* decode for a hand-rolled ffmpeg pipe
    that then has to convert and paint every frame in Python. That difference
    is the whole reason: a run already saturates the GPU through DirectML, so
    playback must not also take a core away from it.

    The alternative -- piping `ffmpeg -f rawvideo` and painting it -- was
    measured too and is viable (223 fps at 1080p, 7.4x real time), but it
    spends a whole core converting 6.2 MB frames and gives nothing back that
    `QMediaPlayer` does not already do better. It stays the *fallback* for the
    exact-frame path only (see below).

Two seek modes, because they answer different questions
    A normal seek is `QMediaPlayer.setPosition`: measured at 5-6 ms, and it
    lands on the exact frame for 4 of 5 sampled times with the fifth two
    frames out (67 ms). That is right for scrubbing and for "show me around
    here".

    A precise seek is for when the exact frame matters -- the frame beside
    OCR text that was read from that frame. `setPosition` cannot promise
    that, so precise mode asks the app's own PTS-exact decoder
    (`videocr.ffmpeg_capture`, through `ProjectController`) for the frame and
    paints it instead. It costs 0.27-1.3 s, which is why it is a mode the
    user turns on rather than the default, and why it is a *signal*: the
    player never decodes, so it never blocks the GUI thread. The screen that
    owns the controller fetches the frame and calls `show_still()`.

Why the player paints its own frames, and with what
    `QVideoWidget` renders into a native window handle, which no `QPainter`
    overlay can draw on top of -- and the review screen wants the crop box
    drawn over the moving picture, because "is the box on the subtitle" is
    the question this whole screen exists to answer. So frames arrive through
    a `QVideoSink` and are painted here, which leaves the painter free for the
    box, the grid and the labels.

    The frame is drawn with `QVideoFrame.paint()`, not `toImage()` +
    `drawImage`. Measured on the 1080p reference clip at 30 fps over 6 s of
    playback, parent-process CPU: sink delivery alone 2.1 % of one core,
    `toImage()` + `drawImage` 20.6 %, `QVideoFrame.paint()` 9.4 %. The
    conversion `toImage()` performs is an NV12 -> RGB32 blit of an 8.3 MB
    image per frame; `paint()` hands the frame to the renderer, which can do
    it on the GPU. A raw `ffmpeg -f rawvideo` pipe was measured too, for
    comparison: 11.7 % of a core and it could not hold 30 fps (21.2 fps
    delivered), because a 1280x720 bgr24 frame is 2.8 MB of pipe traffic.
    So `paint()` is both the cheapest route and the one that keeps up.

What this widget must never do
    Import `core` or `videocr` (the views may not), decode a frame itself, or
    raise when Qt Multimedia is missing. `available()` reports the backend and
    every command becomes a no-op without it, so a bundle built without the
    multimedia DLLs shows "no player" instead of failing to start.
"""
from __future__ import annotations

import logging
import os

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from app.state_text import format_duration
from app.theme import tokens
from app.views.loading import Spinner, paint_spinner
from app.widgets.base import Button, ElidedLabel

logger = logging.getLogger(__name__)

# The stage behind the picture: the same near-black the episode screens use
# (`app/views/episode/slideshow.py`'s STAGE_BG), so the Video tab and the
# Working screen read as the same surface.
STAGE_BG = "#07090c"

# --- copy -------------------------------------------------------------------

PLAY_TEXT = "▶"
PAUSE_TEXT = "⏸"
PLAY_TOOLTIP = "Play (Space)"
PAUSE_TOOLTIP = "Pause (Space)"
STEP_BACK_TEXT = "◀"
STEP_FORWARD_TEXT = "▶"
STEP_BACK_TOOLTIP = "Previous frame (←, with the picture focused)"
STEP_FORWARD_TOOLTIP = "Next frame (→)"
RATE_TOOLTIP = "Playback speed — slow it down to read a fast line"
# The toggle's label is one word either way, and the state is carried by the
# button's own look (checked = accent fill) plus the tooltip. "Exact frame:
# off" measured 206 px on its own, a fifth of the stage head's whole budget.
PRECISE_LABEL = "Exact frame"
PRECISE_TOOLTIP = (
    "Exact frame decodes the frame through the same decoder the OCR uses, so the "
    "picture matches the text exactly. It takes about a second instead of a few "
    "milliseconds.")
PRECISE_ON_TOOLTIP = (
    "Exact frame is on: a seek decodes the frame the OCR would see, which takes "
    "about a second. Click to go back to the fast seek.")
RATE_LABEL = "{rate}x"
NO_BACKEND_TEXT = "No video player on this machine"
NO_SOURCE_TEXT = "Open an episode to watch it here"
LOADING_TEXT = "Loading video…"
FAILED_TEXT = "This video could not be played"
SEEK_HINT = "{where}"
# The readout under the bar, only while a precise seek is being served.
PRECISE_WAITING_TEXT = "Decoding the exact frame…"

# --- transport geometry (mockup px, scaled at every use) ---------------------

BAR_HEIGHT = 46
TRACK_HEIGHT = 4
KNOB_RADIUS = 6
TRANSPORT_GAP = 10
TRANSPORT_PAD_X = 10
TRANSPORT_PAD_Y = 4
# The transport is one unbreakable row and the stage head must fit it beside
# the tab buttons in 730 px of shell at UI_SCALE 1.25. Measured, the buttons
# alone wanted 8 x 80 = 634 px before any of this. So the two things a user
# never needs at full width give theirs up: the frame-step buttons collapse to
# a fixed icon width, the clock elides (its full text is in the tooltip and
# the scrub bar shows the position), and the rate button fits "1.0x".
STEP_BUTTON_WIDTH = 34
# The clock's ceiling, not its width: the layout gives it its text's own width
# when there is room (measured 143 px for "0:42 / 2:48" at the body size) and
# elides into this when there is not. A *floor* was tried first and is wrong in
# the other direction -- 96 px made every readout elide to "0:42 …", which a
# screenshot caught.
CLOCK_MAX_WIDTH = 200
RATE_BUTTON_WIDTH = 52

# --- timing (milliseconds: never scaled) ------------------------------------

# The player's own clock, for the transport's time readout. 100 ms is what
# makes the seconds digit change when it changes rather than up to a second
# late, without repainting the whole bar per frame.
CLOCK_MS = 100
# How long a seek may take to deliver a frame before the surface gives up
# waiting and keeps the previous picture. Measured at 5-6 ms for a warm seek;
# a cold 4K seek has to open a decoder and can take a second.
SEEK_FRAME_TIMEOUT_MS = 4000
# A precise seek is served by the app's decoder, which is a separate job; this
# is how long its spinner turns before the surface says nothing is coming.
PRECISE_TIMEOUT_MS = 20000

RATES = (0.25, 0.5, 1.0, 1.5, 2.0)
DEFAULT_RATE_INDEX = 2
# Only used when the file's own rate was never probed: 25 fps is the common
# case for the sources this app is pointed at. A hardcoded 1/30 steps a 25 fps
# clip by 1.2 frames a press, which lands between frames and makes "next frame"
# a lie -- so the real rate is always preferred (see VideoTab.frame_seconds).
FALLBACK_FRAME_SECONDS = 0.04


def frame_seconds_for(fps: float | None) -> float:
    """One frame at `fps`, or the 25 fps fallback when the rate is unknown."""
    try:
        rate = float(fps or 0.0)
    except (TypeError, ValueError):
        return FALLBACK_FRAME_SECONDS
    return 1.0 / rate if rate > 0 else FALLBACK_FRAME_SECONDS


class VideoLink(QObject):
    """The one wire between the picture tabs and the player.

    A review screen shows a still per detector probe and a video of the same
    file; clicking a still has to move the video to that moment, or the two
    surfaces describe different times and the screen argues with itself.

    It is a separate object rather than a method on one tab calling another
    because the tabs do not know about each other -- `Stage` mounts them from a
    list and never lets one reach into another. The factory
    (`app.views.tabs.evidence_tabs`) builds one link and hands it to every tab
    that can produce a time and every tab that can consume one.
    """

    seek_requested = Signal(float)          # seconds into the file

    def request(self, seconds: float) -> None:
        """Ask the player to show `seconds`; the tabs call this, never the player."""
        self.seek_requested.emit(max(0.0, float(seconds)))


def clock_text(position_s: float, duration_s: float) -> str:
    """The transport's readout: "1:23 / 5:47"."""
    return f"{format_duration(position_s)} / {format_duration(duration_s)}"


def seek_readout(target_s: float, landed_s: float | None, *, exact: bool) -> str:
    """What the readout says about a seek that was just asked for.

    An exact seek can name the time plainly, because it is the frame that was
    asked for. A normal one can be a frame or two out, and hiding that would
    make the two modes look the same -- so when the landed time is known and
    differs, the difference is shown. That difference is the reason the
    precise mode exists.
    """
    if landed_s is None or exact:
        return format_duration(target_s)
    delta = float(landed_s) - float(target_s)
    if abs(delta) < 1e-3:
        return format_duration(target_s)
    return f"{format_duration(target_s)}  ({delta:+.2f} s)"


# --------------------------------------------------------------------------
# The picture
# --------------------------------------------------------------------------

class VideoSurface(QWidget):
    """The picture: the player's frames, or a still the app decoded itself.

    The crop box is drawn over whichever of the two is showing, in the
    coordinates the rest of the app uses (native video pixels), because the
    question the review screen asks is "is this box on the subtitle" and a
    still does not answer it for the rest of the clip.

    `set_still` takes over from the player's frames so a precise seek can show
    the exact frame; `set_still(None)` hands the surface back.

    The player's frames are kept as a `QVideoFrame` and painted with
    `paint()`, never converted here (see the module docstring for the 20.6 %
    vs 9.4 % measurement). A still is already a `QImage` -- it came from the
    app's own decoder -- so it takes the `drawImage` path.
    """

    clicked = Signal(float)                 # fraction 0..1 across the picture
    stepped = Signal(int)                   # -1 / +1 frames, from the arrow keys

    def __init__(self, parent: QWidget | None = None, *, animated: bool = True):
        super().__init__(parent)
        self.setObjectName("VideoSurface")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(tokens.px(240), tokens.px(135))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._video_frame = None            # a QVideoFrame, painted unconverted
        self._still: QImage | None = None
        self._placeholder = ""
        self._waiting = False
        self._box: tuple[int, int, int, int] | None = None
        self._video_size: tuple[int, int] = (0, 0)
        self._spinner = Spinner(self, animated=animated)
        self._spinner.changed.connect(self.update)
        self._options = None

    # --- reading (tests, and the tab that owns it) --------------------------

    def has_frame(self) -> bool:
        return self._video_frame is not None

    def has_still(self) -> bool:
        return self._still is not None

    def has_picture(self) -> bool:
        return self._still is not None or self._video_frame is not None

    def picture_size(self) -> tuple[int, int]:
        """The picture's own size in pixels (the video's, for a still)."""
        if self._still is not None:
            return self._still.width(), self._still.height()
        frame = self._video_frame
        if frame is None:
            return 0, 0
        return frame.width(), frame.height()

    def placeholder(self) -> str:
        return self._placeholder

    def waiting(self) -> bool:
        return self._waiting

    def box(self) -> tuple[int, int, int, int] | None:
        return self._box

    def video_size(self) -> tuple[int, int]:
        return self._video_size

    def picture_rect(self) -> QRectF:
        """Where the picture is drawn: fitted, centred, never cropped.

        Letterboxed on purpose -- the burned-in subtitle sits at the bottom
        edge of the frame, and a centre-crop would cut it off.
        """
        area = QRectF(self.rect())
        width, height = self.picture_size()
        if width <= 0 or height <= 0:
            return area
        scale = min(area.width() / width, area.height() / height)
        drawn_width, drawn_height = width * scale, height * scale
        return QRectF(area.left() + (area.width() - drawn_width) / 2,
                      area.top() + (area.height() - drawn_height) / 2,
                      drawn_width, drawn_height)

    def box_rect(self) -> QRectF | None:
        """The crop box, mapped from native video pixels onto the picture."""
        if self._box is None:
            return None
        video_width, video_height = self._video_size
        if video_width <= 0 or video_height <= 0:
            return None
        picture = self.picture_rect()
        x, y, width, height = self._box
        return QRectF(picture.left() + picture.width() * x / video_width,
                      picture.top() + picture.height() * y / video_height,
                      picture.width() * width / video_width,
                      picture.height() * height / video_height)

    # --- writing ------------------------------------------------------------

    def set_placeholder(self, text: str) -> None:
        text = str(text or "")
        if text == self._placeholder:
            return
        self._placeholder = text
        self.update()

    def set_waiting(self, waiting: bool) -> None:
        """A spinner while a frame that is genuinely coming is on its way.

        Never set for a frame that cannot arrive: a turning arc over a decode
        that failed is a lie about it (the same rule the loading indicators
        follow -- see app/views/loading.py).
        """
        waiting = bool(waiting)
        if waiting == self._waiting:
            return
        self._waiting = waiting
        self._spinner.set_running(waiting and not self.has_picture())
        self.update()

    def set_frame(self, frame) -> None:
        """A frame from the player's own sink (a QVideoFrame, or None)."""
        valid = frame is not None and frame.isValid()
        self._video_frame = frame if valid else None
        if self._still is None:
            self._sync_spinner()
        self.update()

    def set_still(self, image: QImage | None) -> None:
        """A frame the app decoded (precise seek); None returns to the player."""
        self._still = None if image is None or image.isNull() else image
        self._sync_spinner()
        self.update()

    def _sync_spinner(self) -> None:
        self._spinner.set_running(self._waiting and not self.has_picture())

    def set_box(self, box, video_size) -> None:
        """The crop box in native video pixels, and the video's own size."""
        box = None if box is None else tuple(int(value) for value in box)
        size = tuple(int(value) for value in (video_size or (0, 0)))
        if (box, size) != (self._box, self._video_size):
            self._box, self._video_size = box, size
            self.update()

    # --- events -------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            picture = self.picture_rect()
            if picture.width() > 0:
                fraction = (event.position().x() - picture.left()) / picture.width()
                self.clicked.emit(max(0.0, min(1.0, fraction)))
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        """Left/Right step one frame -- the arrow keys are how a reviewer
        creeps up on the frame a line was read from."""
        if event.key() == Qt.Key.Key_Left:
            self.stepped.emit(-1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.stepped.emit(1)
            event.accept()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(STAGE_BG))
        picture = self.picture_rect()
        if self._still is not None:
            painter.drawImage(picture, self._still)
        elif self._video_frame is not None:
            # paint(), not toImage()+drawImage: 9.4 % of one core against
            # 20.6 % at 1080p30 (module docstring).
            self._video_frame.paint(painter, picture, self._paint_options())
        else:
            painter.setPen(QColor(tokens.DIM2))
            font = painter.font()
            font.setPointSizeF(tokens.font_pt(tokens.FONT_SIZE_SM))
            painter.setFont(font)
            if self._placeholder:
                painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter), self._placeholder)
            if self._waiting:
                paint_spinner(painter, QPointF(self.rect().center()),
                              tokens.px(11), self._spinner.phase())
        self._paint_box(painter)
        self._paint_focus_ring(painter, picture)
        painter.end()

    def _paint_options(self):
        """`QVideoFrame.paint`'s third argument, built once.

        It is a per-call struct in Qt, so rebuilding it per frame would be a
        small allocation on the hot path; the aspect mode is fixed anyway
        because `picture_rect()` has already fitted the target.
        """
        if self._options is None:
            try:
                from PySide6.QtMultimedia import QVideoFrame

                options = QVideoFrame.PaintOptions()
                options.aspectRatioMode = Qt.AspectRatioMode.IgnoreAspectRatio
                self._options = options
            except Exception:                   # noqa: BLE001 - no backend
                self._options = False
        return self._options or None

    def _paint_box(self, painter: QPainter) -> None:
        rect = self.box_rect()
        if rect is None:
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(tokens.ACC), 1.5 * tokens.UI_SCALE))
        painter.drawRoundedRect(rect, tokens.RADIUS_XS, tokens.RADIUS_XS)
        # A dark outline under the amber one, so the box stays readable over a
        # bright frame -- the same reason the app's glyphs carry an outline.
        painter.setPen(QPen(QColor(0, 0, 0, 140), 1.0))
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), tokens.RADIUS_XS, tokens.RADIUS_XS)

    def _paint_focus_ring(self, painter: QPainter, picture: QRectF) -> None:
        if not self.hasFocus():
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(tokens.ACC), 1.5 * tokens.UI_SCALE))
        inset = 0.75 * tokens.UI_SCALE
        painter.drawRoundedRect(picture.adjusted(inset, inset, -inset, -inset),
                                tokens.RADIUS_BTN, tokens.RADIUS_BTN)


class SeekTrack(QWidget):
    """The scrub bar: a rail, the played part, a knob.

    Painted rather than a `QSlider` so it matches the app's own rails
    (`ProgressBar`, the HUD's track) instead of inheriting a platform style.
    """

    seek_requested = Signal(float)          # fraction 0..1

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("SeekTrack")
        self.setFixedHeight(tokens.px(TRACK_HEIGHT + KNOB_RADIUS * 4))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fraction = 0.0
        self._hover = False
        self._dragging = False

    def fraction(self) -> float:
        return self._fraction

    def set_fraction(self, fraction: float) -> None:
        fraction = max(0.0, min(1.0, float(fraction)))
        if abs(fraction - self._fraction) < 1e-6:
            return
        self._fraction = fraction
        self.update()

    def rail(self) -> QRectF:
        pad = tokens.px(KNOB_RADIUS + 2)
        height = tokens.px(TRACK_HEIGHT)
        return QRectF(pad, self.height() / 2 - height / 2,
                      max(1.0, self.width() - pad * 2), height)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rail = self.rail()
        radius = rail.height() / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(tokens.LINE2))
        painter.drawRoundedRect(rail, radius, radius)
        filled = QRectF(rail.left(), rail.top(), rail.width() * self._fraction, rail.height())
        painter.setBrush(QColor(tokens.ACC))
        painter.drawRoundedRect(filled, radius, radius)
        knob = QPointF(rail.left() + rail.width() * self._fraction, rail.center().y())
        size = tokens.px(KNOB_RADIUS) if (self._hover or self._dragging) else tokens.px(KNOB_RADIUS - 1)
        painter.setBrush(QColor(tokens.ACC))
        painter.drawEllipse(knob, size, size)
        painter.end()

    def _emit(self, x: float) -> None:
        rail = self.rail()
        fraction = 0.0 if rail.width() <= 0 else (x - rail.left()) / rail.width()
        self.seek_requested.emit(max(0.0, min(1.0, fraction)))

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._emit(event.position().x())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._emit(event.position().x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self._emit(event.position().x())
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class Transport(QWidget):
    """Play/pause, the scrub bar, the clock, the rate and the exact-frame toggle."""

    play_clicked = Signal()
    seek_requested = Signal(float)
    rate_clicked = Signal()
    precise_toggled = Signal()
    step_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Transport")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(tokens.px(BAR_HEIGHT))

        self.play_button = Button(PLAY_TEXT, "ghost", small=True)
        self.play_button.setToolTip(PLAY_TOOLTIP)
        self.play_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.play_button.clicked.connect(self.play_clicked)
        self.back_button = Button(STEP_BACK_TEXT, "ghost", small=True)
        self.back_button.setToolTip(STEP_BACK_TOOLTIP)
        self.back_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.back_button.setFixedWidth(tokens.px(STEP_BUTTON_WIDTH))
        self.back_button.clicked.connect(lambda _checked=False: self.step_requested.emit(-1))
        self.forward_button = Button(STEP_FORWARD_TEXT, "ghost", small=True)
        self.forward_button.setToolTip(STEP_FORWARD_TOOLTIP)
        self.forward_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.forward_button.setFixedWidth(tokens.px(STEP_BUTTON_WIDTH))
        self.forward_button.clicked.connect(lambda _checked=False: self.step_requested.emit(1))

        self.track = SeekTrack()
        self.track.seek_requested.connect(self.seek_requested)
        self.clock = ElidedLabel(clock_text(0.0, 0.0), tip_when_elided=True)
        self.clock.setObjectName("TransportClock")
        # `ElidedLabel` is Ignored horizontally, which is right for a file name
        # in a rail and wrong here: the layout then gave the clock 0 px and the
        # stretch-1 track took everything, so the readout vanished (a
        # screenshot caught it). Preferred gives it its text's own width, and
        # the ceiling keeps a very long time from crowding the bar.
        self.clock.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.clock.setMaximumWidth(tokens.px(CLOCK_MAX_WIDTH))
        self.clock.setMinimumWidth(0)
        self.readout = ElidedLabel("", tip_when_elided=False)
        self.readout.setObjectName("TransportReadout")

        self.rate_button = Button(RATE_LABEL.format(rate=1.0), "ghost", small=True)
        self.rate_button.setToolTip(RATE_TOOLTIP)
        self.rate_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.rate_button.setFixedWidth(tokens.px(RATE_BUTTON_WIDTH))
        self.rate_button.clicked.connect(self.rate_clicked)
        self.precise_button = Button(PRECISE_LABEL, "ghost", small=True)
        self.precise_button.setToolTip(PRECISE_TOOLTIP)
        self.precise_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.precise_button.setCheckable(True)
        self.precise_button.clicked.connect(self.precise_toggled)
        # A checkable button in the app's own style: the "on" look is the
        # accent fill the primary variant uses, so the toggle reads as state
        # rather than as another action.
        self.precise_button.setMinimumWidth(0)
        self.precise_button.setSizePolicy(QSizePolicy.Policy.Preferred,
                                          QSizePolicy.Policy.Fixed)

        row = QHBoxLayout(self)
        row.setContentsMargins(tokens.px(TRANSPORT_PAD_X), tokens.px(TRANSPORT_PAD_Y),
                               tokens.px(TRANSPORT_PAD_X), tokens.px(TRANSPORT_PAD_Y))
        row.setSpacing(tokens.px(TRANSPORT_GAP))
        row.addWidget(self.play_button)
        row.addWidget(self.back_button)
        row.addWidget(self.forward_button)
        # The readout sits left of the track, not right: it appears only while
        # a precise seek is being served, and on the right it would push the
        # clock around every time it appeared or cleared.
        row.addWidget(self.readout)
        row.addWidget(self.track, 1)
        row.addWidget(self.clock)
        row.addWidget(self.rate_button)
        row.addWidget(self.precise_button)

    def set_playing(self, playing: bool) -> None:
        self.play_button.setText(PAUSE_TEXT if playing else PLAY_TEXT)
        self.play_button.setToolTip(PAUSE_TOOLTIP if playing else PLAY_TOOLTIP)

    def set_times(self, position_s: float, duration_s: float) -> None:
        self.clock.set_full_text(clock_text(position_s, duration_s))
        fraction = 0.0 if duration_s <= 0 else position_s / duration_s
        self.track.set_fraction(fraction)

    def set_rate(self, rate: float) -> None:
        self.rate_button.setText(RATE_LABEL.format(rate=rate))

    def set_precise(self, on: bool) -> None:
        self.precise_button.setChecked(bool(on))
        # The label does not change: the button's accent fill is the state, and
        # swapping "on"/"off" in the text made the bar jump width every click.
        self.precise_button.setToolTip(PRECISE_ON_TOOLTIP if on else PRECISE_TOOLTIP)
        self.precise_button.setProperty("on", bool(on))
        self.precise_button.set_variant("default" if on else "ghost")

    def set_readout(self, text: str) -> None:
        if self.readout.full_text() != text:
            self.readout.set_full_text(text)


# --------------------------------------------------------------------------
# The player
# --------------------------------------------------------------------------

class VideoPlayer(QWidget):
    """A picture surface and a transport bar over a `QMediaPlayer`.

    `set_source(path)` points it at a file. `play`, `pause`, `toggle`, `seek`,
    `step_frames` and `cycle_rate` are the commands the screens use.

    A precise seek is a *request*, not an action: the player emits
    `precise_requested(seconds)` and whoever owns the decoder answers with
    `show_still(image)`. That is what keeps a 0.27-1.3 s decode off the GUI
    thread, and it is the only reason this widget can stay a pure view.
    """

    position_changed = Signal(float)        # seconds
    state_changed = Signal(bool)            # playing
    precise_changed = Signal(bool)
    precise_requested = Signal(float)       # seconds; answer with show_still()
    seeked = Signal(float, bool)            # seconds, exact
    failed = Signal(str)                    # a human-readable reason

    def __init__(self, parent: QWidget | None = None, *, animated: bool = True):
        super().__init__(parent)
        self.setObjectName("VideoPlayer")
        self._duration = 0.0
        self._position = 0.0
        self._rate_index = DEFAULT_RATE_INDEX
        self._precise = False
        self._source: str | None = None
        self._frame_seconds = FALLBACK_FRAME_SECONDS
        self._error = ""
        self._player = None
        self._sink = None
        self._audio = None
        self._seek_poll = QTimer(self)
        self._seek_poll.setInterval(CLOCK_MS)
        self._seek_poll.timeout.connect(self._check_seek_timeout)
        self._seek_started = 0
        self._awaiting_frame = False
        self._precise_poll = QTimer(self)
        self._precise_poll.setSingleShot(True)
        self._precise_poll.setInterval(PRECISE_TIMEOUT_MS)
        self._precise_poll.timeout.connect(self._precise_timed_out)
        self._animated = animated
        self._build()

    # --- construction -------------------------------------------------------

    def _build(self) -> None:
        self.surface = VideoSurface(animated=self._animated)
        self.transport = Transport()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.surface, 1)
        column.addWidget(self.transport)

        self.transport.play_clicked.connect(self.toggle)
        self.transport.seek_requested.connect(self._on_scrub)
        self.transport.rate_clicked.connect(self.cycle_rate)
        self.transport.precise_toggled.connect(self._on_precise_toggled)
        self.transport.step_requested.connect(self.step_frames)
        self.surface.clicked.connect(self._on_surface_clicked)
        self.surface.stepped.connect(self.step_frames)

        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
        except Exception as exc:                      # noqa: BLE001 - an optional backend
            self._error = f"Qt Multimedia is not available ({exc})"
            logger.info("video player disabled: %s", self._error)
            self.surface.set_placeholder(NO_BACKEND_TEXT)
            self.transport.setEnabled(False)
            return

        self._player = QMediaPlayer(self)
        self._audio = QAudioOutput(self)
        self._audio.setVolume(0.8)
        self._player.setAudioOutput(self._audio)
        self._sink = QVideoSink(self)
        self._player.setVideoSink(self._sink)
        self._sink.videoFrameChanged.connect(self._on_frame)
        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)
        self._player.playbackStateChanged.connect(self._on_state)
        self._player.errorOccurred.connect(self._on_error)
        self.surface.set_placeholder(NO_SOURCE_TEXT)

    # --- reading (tests and the owning tab) ---------------------------------

    def available(self) -> bool:
        return self._player is not None

    def error(self) -> str:
        return self._error

    def source(self) -> str | None:
        return self._source

    def duration(self) -> float:
        return self._duration

    def position(self) -> float:
        return self._position

    def playing(self) -> bool:
        return self._player is not None and \
            self._player.playbackState() == self._player.PlaybackState.PlayingState

    def rate(self) -> float:
        return RATES[self._rate_index]

    def precise(self) -> bool:
        return self._precise

    def frame_seconds(self) -> float:
        return self._frame_seconds

    # --- commands -----------------------------------------------------------

    def set_source(self, path: str | None) -> None:
        """Point the player at a file, or at nothing (None / "")."""
        path = str(path) if path else None
        if path is not None and not os.path.isfile(path):
            logger.info("video player: %s is not a file; clearing", path)
            path = None
        if path == self._source:
            return
        self._source = path
        self._stop_waiting()
        self.surface.set_still(None)
        self.surface.set_frame(None)
        self.surface.set_waiting(False)
        self._duration = self._position = 0.0
        self.transport.set_times(0.0, 0.0)
        self.transport.set_readout("")
        if self._player is None:
            return
        if path is None:
            self._player.setSource(QUrl())
            self.surface.set_placeholder(NO_SOURCE_TEXT)
            return
        self.surface.set_placeholder(LOADING_TEXT)
        self._player.setSource(QUrl.fromLocalFile(path))
        self._player.setPlaybackRate(self.rate())

    def set_frame_seconds(self, seconds: float) -> None:
        self._frame_seconds = max(1e-3, float(seconds or FALLBACK_FRAME_SECONDS))

    def play(self) -> None:
        if self._player is None or self._source is None:
            return
        self.surface.set_still(None)             # the player owns the surface again
        self._player.play()

    def pause(self) -> None:
        if self._player is None:
            return
        self._player.pause()

    def toggle(self) -> None:
        if self.playing():
            self.pause()
        else:
            self.play()

    def seek(self, seconds: float, *, precise: bool | None = None) -> None:
        """Jump to `seconds`.

        A normal seek uses the player's own seek and can be a frame or two out.
        `precise=True` (or the toggle being on) asks the owning screen for the
        exact frame instead -- slower, and the only mode that can be trusted
        beside OCR text. Either way the request is a signal or a `setPosition`:
        nothing here decodes, so nothing here blocks the GUI thread.
        """
        if self._player is None or self._source is None:
            return
        seconds = max(0.0, float(seconds))
        if self._duration > 0:
            seconds = min(seconds, self._duration)
        exact = self._precise if precise is None else bool(precise)
        self._position = seconds
        self.transport.set_times(seconds, self._duration)
        self.transport.set_readout(seek_readout(seconds, None, exact=exact))
        self.position_changed.emit(seconds)
        if exact:
            self._awaiting_frame = False
            self._seek_poll.stop()
            self.surface.set_waiting(True)
            self.transport.set_readout(PRECISE_WAITING_TEXT)
            self._precise_poll.start()
            self.precise_requested.emit(seconds)
            return
        self._precise_poll.stop()
        self._player.setPosition(int(round(seconds * 1000)))
        # Keep the last picture until the new one lands rather than blanking
        # the surface for a frame; the spinner says one is on its way.
        self._awaiting_frame = True
        self.surface.set_waiting(True)
        self._seek_started = 0
        self._seek_poll.start()
        self.seeked.emit(seconds, False)

    def step_frames(self, frames: int) -> None:
        """Step whole frames from the current position, exactly.

        One frame is the file's own rate (`set_frame_seconds`), because a
        fixed 1/30 would step a 25 fps clip by 1.2 frames and land between
        them -- which would make "the next frame" a lie.
        """
        if self._source is None:
            return
        self.seek(self._position + self._frame_seconds * int(frames), precise=True)

    def cycle_rate(self) -> None:
        """Step through RATES, wrapping. Slow rates are the read-closely mode."""
        self._rate_index = (self._rate_index + 1) % len(RATES)
        rate = self.rate()
        if self._player is not None:
            self._player.setPlaybackRate(rate)
        self.transport.set_rate(rate)

    def set_rate(self, rate: float) -> None:
        """Pick the entry of RATES nearest `rate` (so a saved rate round-trips)."""
        self._rate_index = min(range(len(RATES)), key=lambda index: abs(RATES[index] - float(rate)))
        if self._player is not None:
            self._player.setPlaybackRate(self.rate())
        self.transport.set_rate(self.rate())

    def set_precise(self, on: bool) -> None:
        on = bool(on)
        if on == self._precise:
            return
        self._precise = on
        self.transport.set_precise(on)
        self.precise_changed.emit(on)

    def show_still(self, image: QImage | None) -> None:
        """Answer a `precise_requested` with the exact frame, or None for
        "there is no such frame" (an unreadable time, a decoder failure)."""
        self._precise_poll.stop()
        self.surface.set_still(image)
        self.surface.set_waiting(False)
        if image is not None:
            self.transport.set_readout(seek_readout(self._position, self._position, exact=True))
            self.seeked.emit(self._position, True)
        else:
            self.transport.set_readout("")

    # --- internals ----------------------------------------------------------

    def _on_precise_toggled(self) -> None:
        self.set_precise(not self._precise)

    def _on_scrub(self, fraction: float) -> None:
        if self._duration <= 0:
            return
        self.seek(fraction * self._duration)

    def _on_surface_clicked(self, fraction: float) -> None:
        if self._duration <= 0:
            return
        self.seek(fraction * self._duration)

    def _on_frame(self, frame) -> None:
        """A frame from the sink: hand it over as it is.

        No `toImage()` here. The surface paints the `QVideoFrame` itself, which
        is 9.4 % of a core against 20.6 % for converting every frame to a
        `QImage` first (measured at 1080p30; see the module docstring).
        """
        if frame is None or not frame.isValid():
            return
        self._stop_waiting()
        self.surface.set_frame(frame)

    def _stop_waiting(self) -> None:
        self._awaiting_frame = False
        self._seek_poll.stop()
        self.surface.set_waiting(False)

    def _check_seek_timeout(self) -> None:
        """Give up waiting for a seek's frame instead of polling for ever."""
        if not self._awaiting_frame:
            self._seek_poll.stop()
            return
        self._seek_started += self._seek_poll.interval()
        if self._seek_started >= SEEK_FRAME_TIMEOUT_MS:
            logger.debug("a seek to %.3f s produced no frame in %d ms",
                         self._position, SEEK_FRAME_TIMEOUT_MS)
            self._stop_waiting()

    def _precise_timed_out(self) -> None:
        logger.debug("a precise seek to %.3f s was never answered", self._position)
        self.surface.set_waiting(False)
        self.transport.set_readout("")

    def _on_position(self, milliseconds: int) -> None:
        self._position = max(0.0, milliseconds / 1000.0)
        self.transport.set_times(self._position, self._duration)
        self.position_changed.emit(self._position)

    def _on_duration(self, milliseconds: int) -> None:
        self._duration = max(0.0, milliseconds / 1000.0)
        self.transport.set_times(self._position, self._duration)
        if self._duration > 0 and not self.surface.has_frame() and not self.surface.has_still():
            self.surface.set_placeholder("")

    def _on_state(self, state) -> None:
        playing = self._player is not None and state == self._player.PlaybackState.PlayingState
        self.transport.set_playing(playing)
        self.state_changed.emit(playing)

    def _on_error(self, error, message: str) -> None:
        self._error = str(message or error)
        logger.warning("video player error: %s", self._error)
        self.surface.set_waiting(False)
        self.surface.set_placeholder(f"{FAILED_TEXT} ({self._error})")
        self.failed.emit(self._error)
