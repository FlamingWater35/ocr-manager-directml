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

What this tab must not do
    Import `core` or `videocr`, decode anything itself, or hold the controller
    past its own lifetime. `set_source` primes the player, so a seek paints
    before anyone presses play (see `VideoPlayer._prime`).
"""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from app.theme import tokens
from app.views.player import VideoLink, VideoPlayer, frame_seconds_for
from app.widgets.base import ElidedLabel

logger = logging.getLogger(__name__)

PAGE_MARGIN = tokens.px(12)
NO_BACKEND_NOTE = ("The video player is not available in this build, so the frame "
                   "showcase and the timeline are the way to review this file.")


class VideoTab:
    """`StageTab` for "Video": the player, fed by the same controller as the stills."""

    title = "Video"

    def __init__(self, controller, link: VideoLink | None = None):
        self._controller = controller
        self._link = link if link is not None else VideoLink()
        self._file: str | None = None
        self._page = QWidget()
        self._page.setObjectName("VideoPage")
        self._page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        column = QVBoxLayout(self._page)
        column.setContentsMargins(PAGE_MARGIN, PAGE_MARGIN, PAGE_MARGIN, PAGE_MARGIN)
        column.setSpacing(tokens.px(8))

        self.player = VideoPlayer()
        column.addWidget(self.player, 1)

        self.note = ElidedLabel("", tip_when_elided=False)
        self.note.setObjectName("Note")
        self.note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        column.addWidget(self.note)

        self._link.seek_requested.connect(self._on_linked_seek)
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
            hint = note_label(
                "Click a sample in Crop or Brightness to jump here. "
                "The arrow keys step one frame at a time.")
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
        """A still was clicked: show that moment.

        The still's time is a real frame of the file (the detector probed it),
        and `setPosition` is frame-exact, so this lands on the frame the user
        clicked. The player primes itself on open, so this paints even before
        the first play.
        """
        if self._file is None:
            return
        self.player.seek(seconds)

    # --- reading (tests) ----------------------------------------------------

    def current_file(self) -> str | None:
        return self._file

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
