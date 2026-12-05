"""The Video tab: the built-in player as a stage tab, for reviewing before a run.

Why a tab rather than a corner of the Crop view
    The review screen's three tabs answer three questions about the same file:
    where the subtitle is (Crop), how bright it is (Brightness) and when it is
    on screen (Time ranges). All three are judged by looking at the picture,
    and a still cannot answer the ones that depend on motion -- a box that
    looks right on one frame can sit over a different line two seconds later,
    and a brightness threshold that reads well on a still can strobe across a
    fade. So the player is a fourth tab with the whole stage, not a widget
    squeezed beside the canvas: at 1440 px the canvas already has the width
    the frame needs, and half of it would show the subtitle too small to judge.

Why the picture seeks the player, and not the other way round
    The stills stay the authority on *what the detector probed* -- their times
    are the ones `core.detect.crop.grab_frames` re-fetches, and the crop box
    drawn on them is the box the evidence was measured on. The player is the
    authority on *what is happening between them*. So a click on a still asks
    the player to go there (`VideoLink.seek_requested`), and the player's
    position never moves a still: dragging the scrub bar is watching, not
    choosing a sample.

The exact-frame mode
    A normal `setPosition` seek lands within a frame or two, which is fine for
    watching and not fine for checking whether a recognised line's frame is
    the frame the text came from. That is what "Exact frame" is for: it asks
    the app's own PTS-exact decoder (`ProjectController.request_frames` with
    `exact=True`) for the frame and paints it instead. It costs 0.27-1.3 s, so
    it is a mode, off by default, and the surface keeps the last picture while
    it runs rather than going blank.

What this tab must not do
    Import `core` or `videocr`, decode anything itself, or hold the controller
    past its own lifetime. The frame it asks for comes back through the
    controller's own `frame_ready` signal, so a seek whose file changed under
    it simply finds nothing and shows nothing.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from app.imaging import bgr_to_qimage
from app.theme import tokens
from app.views.player import (
    PRECISE_TOOLTIP,
    VideoLink,
    VideoPlayer,
    frame_seconds_for,
)
from app.widgets.base import ElidedLabel

logger = logging.getLogger(__name__)

PAGE_MARGIN = tokens.px(12)
NOTHING_TO_PLAY = "This file is not there any more"
NO_BACKEND_NOTE = ("The video player is not available in this build, so the frame "
                   "showcase and the timeline are the way to review this file.")
PLACEHOLDER = "Nothing to play"


class VideoTab:
    """`StageTab` for "Video": the player, fed by the same controller as the stills."""

    title = "Video"

    def __init__(self, controller, link: VideoLink | None = None):
        self._controller = controller
        self._link = link if link is not None else VideoLink()
        self._file: str | None = None
        self._wanted: float | None = None       # a precise seek's time, until its frame lands
        self._page = QWidget()
        self._page.setObjectName("VideoPage")
        self._page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        column = QVBoxLayout(self._page)
        column.setContentsMargins(PAGE_MARGIN, PAGE_MARGIN, PAGE_MARGIN, PAGE_MARGIN)
        column.setSpacing(tokens.px(8))

        self.player = VideoPlayer()
        self.player.precise_requested.connect(self._on_precise_requested)
        self.player.seeked.connect(self._on_seeked)
        column.addWidget(self.player, 1)

        self.note = ElidedLabel("", tip_when_elided=False)
        self.note.setObjectName("Note")
        self.note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        column.addWidget(self.note)

        self._link.seek_requested.connect(self._on_linked_seek)
        controller.frame_ready.connect(self._on_frame_ready)
        self._show_note("")

    # --- StageTab -----------------------------------------------------------

    def page(self) -> QWidget:
        return self._page

    def inspector_panel(self) -> QWidget:
        # The player is self-explanatory and the inspector already carries the
        # file's detected values; a panel here would only repeat them.
        return self._panel()

    def _panel(self) -> QWidget:
        panel = getattr(self, "_inspector", None)
        if panel is None:
            from app.views.inspector_sections import Section, note_label

            panel = Section()
            panel.setObjectName("VideoInspector")
            hint = note_label(PRECISE_TOOLTIP)
            hint.setObjectName("Note")
            panel.body.addWidget(hint)
            panel.body.addStretch(1)
            self._inspector = panel
        return panel

    def toolbar(self) -> QWidget | None:
        return None

    def set_file(self, name: str | None) -> None:
        if name == self._file:
            return
        self._file = name
        self._wanted = None
        self.player.set_source(self._video_path(name))
        self.player.set_frame_seconds(frame_seconds_for(self._fps(name)))
        self._show_note("" if self.player.available() else NO_BACKEND_NOTE)

    def refresh(self) -> None:
        """The model changed: keep the picture, follow the file's own size.

        The box is not drawn here on purpose -- the Video tab shows the frame
        as it is, and the Crop tab is where a box is placed and judged. Two
        places drawing the same box would be two things to keep in step.
        """
        entry = self._entry()
        if entry is None:
            return
        self.player.surface.set_box(None, (entry.media.width, entry.media.height))

    def set_active(self, active: bool) -> None:
        """Pause when the user leaves the tab: a video playing behind another
        tab is a sound and a GPU decoder the user did not ask for."""
        if not active:
            self.player.pause()

    # --- the link -----------------------------------------------------------

    def _on_linked_seek(self, seconds: float) -> None:
        """A still was clicked: show that moment, exactly.

        Exact, because the still the user clicked IS the frame at that time
        (the detector probed it), so the video must agree with it -- a
        normal seek could show a frame a couple out and the two surfaces
        would then disagree about the same moment.
        """
        if self._file is None:
            return
        self.player.seek(seconds, precise=True)

    def _on_seeked(self, seconds: float, exact: bool) -> None:
        self._show_note("")

    # --- precise seeks ------------------------------------------------------

    def _on_precise_requested(self, seconds: float) -> None:
        """Fetch the exact frame through the controller; do not decode here.

        The request is asynchronous by design (a 1080p seek plus decode is
        ~0.17 s and must not block the GUI thread), so the answer arrives
        through `frame_ready` and `_on_frame_ready` paints it.
        """
        name = self._file
        if name is None:
            self.player.show_still(None)
            return
        frame = self._controller.frame(name, seconds, exact=True)
        if frame is not None:
            self.player.show_still(bgr_to_qimage(frame))
            return
        if self._controller.frame_unavailable(name, seconds):
            # Never coming: say nothing rather than spin over it.
            self.player.show_still(None)
            return
        self._wanted = seconds
        self._controller.request_frames(name, [seconds], exact=True)

    def _on_frame_ready(self, name: str, time_value: float) -> None:
        wanted = self._wanted
        if wanted is None or name != self._file or abs(time_value - wanted) > 1e-3:
            return
        frame = self._controller.frame(name, wanted, exact=True)
        if frame is None:
            return
        self._wanted = None
        self.player.show_still(bgr_to_qimage(frame))

    # --- reading (tests) ----------------------------------------------------

    def current_file(self) -> str | None:
        return self._file

    def pending_still(self) -> float | None:
        return self._wanted

    def note_text(self) -> str:
        return self.note.full_text()

    # --- helpers ------------------------------------------------------------

    def _entry(self):
        name = self._file
        if name is None or self._controller.project is None:
            return None
        try:
            return self._controller.entry(name)
        except KeyError:
            return None

    def _video_path(self, name: str | None) -> str | None:
        """The file to open, resolved by the controller (the layout owns the rule)."""
        if name is None:
            return None
        resolve = getattr(self._controller, "video_path", None)
        path = resolve(name) if resolve is not None else ""
        return path or None

    def _fps(self, name: str | None) -> float | None:
        if name is None:
            return None
        entry = self._entry()
        try:
            return float(entry.media.fps or 0.0) if entry is not None else None
        except (AttributeError, TypeError, ValueError):
            return None

    def _show_note(self, text: str) -> None:
        self.note.set_full_text(text)
        self.note.setVisible(bool(text))
