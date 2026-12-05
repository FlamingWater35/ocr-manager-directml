"""The Video tab, and the wire that makes a clicked still move the player.

What is pinned, and why
    * A click on a still in Crop or Brightness asks the player for THAT
      still's time, exactly -- the still is a frame the detector probed, so the
      video must show the same frame or the two surfaces disagree about the
      same moment.
    * The tab asks the controller for an exact frame and never decodes one
      itself: `request_frames(..., exact=True)` and `frame(..., exact=True)`
      are the only calls, and a frame that can never arrive is not spun over.
    * Leaving the tab pauses the player. A video playing behind another tab is
      sound and a GPU decoder nobody asked for.
    * The tab never imports `core` (the views rule).

`StubController` records the calls rather than decoding anything, so these
tests need no media and no GPU.
"""
from __future__ import annotations

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from app.views import video_view as video_view_module
from app.views.player import VideoLink
from app.views.video_view import VideoTab


def settle() -> None:
    QApplication.processEvents()


def frame_array(width: int = 64, height: int = 36):
    import numpy as np

    return np.zeros((height, width, 3), dtype=np.uint8)


class StubController(QObject):
    """The three signals and the four calls the Video tab is allowed to make."""

    frame_ready = Signal(str, float)
    files_changed = Signal()
    project_opened = Signal(str)
    project_closed = Signal()
    file_changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.project = None
        self.requests: list[tuple[str, tuple[float, ...], bool]] = []
        self.frames: dict[tuple[str, float], object] = {}
        self.unavailable: set[tuple[str, float]] = set()
        self.paths: dict[str, str] = {}
        self.entries: dict[str, object] = {}

    def request_frames(self, name, times, exact=False):
        self.requests.append((name, tuple(float(t) for t in times), bool(exact)))

    def frame(self, name, time, exact=False):
        return self.frames.get((name, round(float(time), 3)))

    def frame_unavailable(self, name, time):
        return (name, round(float(time), 3)) in self.unavailable

    def frame_pending(self, name, time, exact=False):
        return True

    def video_path(self, name):
        return self.paths.get(name, "")

    def entry(self, name):
        return self.entries[name]

    def names(self):
        return list(self.entries)


class FakeMedia:
    def __init__(self, width=1920, height=1080, fps=30.0):
        self.width = width
        self.height = height
        self.fps = fps


class FakeEntry:
    def __init__(self, width=1920, height=1080, fps=30.0):
        self.media = FakeMedia(width, height, fps)


@pytest.fixture
def controller(qapp):
    made = StubController()
    made.entries["ep01.mkv"] = FakeEntry()
    made.paths["ep01.mkv"] = ""            # not a real file: the player stays empty
    yield made
    made.deleteLater()


@pytest.fixture
def link(qapp):
    return VideoLink()


@pytest.fixture
def tab(qapp, controller, link):
    made = VideoTab(controller, link=link)
    made.page().show()
    settle()
    yield made
    made.page().close()
    made.page().deleteLater()
    settle()


# --------------------------------------------------------------------------
# The link
# --------------------------------------------------------------------------

def test_a_clicked_still_seeks_the_player_to_that_stills_own_time(tab, controller, link):
    tab.set_file("ep01.mkv")
    # The player refuses a seek with no source (there is no video to move to),
    # so give it one: the file itself is never opened by this test.
    tab.player._source = "ep01.mkv"
    tab.player._duration = 600.0
    link.request(123.5)
    settle()
    # Exact: the still IS the frame at that time, so the video must show it.
    assert controller.requests == [("ep01.mkv", (123.5,), True)]


def test_a_link_click_before_a_file_is_chosen_does_nothing(controller, link, qapp):
    made = VideoTab(controller, link=link)
    try:
        link.request(50.0)
        settle()
        assert controller.requests == []
    finally:
        made.page().deleteLater()


def test_the_player_follows_the_tab_that_was_clicked(tab, controller, link):
    tab.set_file("ep01.mkv")
    tab.player._source = "ep01.mkv"
    tab.player._duration = 600.0
    link.request(60.0)
    settle()
    assert controller.requests[-1][0] == "ep01.mkv"


# --------------------------------------------------------------------------
# The exact frame
# --------------------------------------------------------------------------

def test_an_already_cached_frame_is_shown_without_asking_again(tab, controller):
    tab.set_file("ep01.mkv")
    controller.frames[("ep01.mkv", 60.0)] = frame_array()
    tab._on_precise_requested(60.0)
    settle()
    assert controller.requests == []
    assert tab.player.surface.has_still()


def test_a_frame_that_can_never_arrive_is_not_spun_over(tab, controller):
    """`frame_unavailable` means the decode failed: an arc over it would claim
    a frame is coming that is not."""
    tab.set_file("ep01.mkv")
    controller.unavailable.add(("ep01.mkv", 60.0))
    tab._on_precise_requested(60.0)
    settle()
    assert controller.requests == []
    assert not tab.player.surface.waiting()


def test_a_frame_on_its_way_is_requested_exactly_once_and_painted_on_arrival(tab, controller):
    tab.set_file("ep01.mkv")
    tab._on_precise_requested(60.0)
    settle()
    assert controller.requests == [("ep01.mkv", (60.0,), True)]
    assert tab.pending_still() == pytest.approx(60.0)
    controller.frames[("ep01.mkv", 60.0)] = frame_array()
    controller.frame_ready.emit("ep01.mkv", 60.0)
    settle()
    assert tab.player.surface.has_still()
    assert tab.pending_still() is None


def test_another_files_frame_does_not_satisfy_a_pending_seek(tab, controller):
    tab.set_file("ep01.mkv")
    tab._on_precise_requested(60.0)
    settle()
    controller.frames[("ep02.mkv", 60.0)] = frame_array()
    controller.frame_ready.emit("ep02.mkv", 60.0)
    settle()
    assert not tab.player.surface.has_still()
    assert tab.pending_still() == pytest.approx(60.0)


def test_a_frame_at_the_wrong_time_does_not_satisfy_a_pending_seek(tab, controller):
    tab.set_file("ep01.mkv")
    tab._on_precise_requested(60.0)
    settle()
    controller.frames[("ep01.mkv", 61.0)] = frame_array()
    controller.frame_ready.emit("ep01.mkv", 61.0)
    settle()
    assert not tab.player.surface.has_still()
    assert tab.pending_still() == pytest.approx(60.0)


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------

def test_leaving_the_tab_pauses_the_player(tab):
    calls: list[str] = []
    tab.player.pause = lambda: calls.append("pause")
    tab.set_active(False)
    assert calls == ["pause"]


def test_entering_the_tab_does_not_start_playback(tab):
    """Arriving at the tab is not a request to play: the user may be looking
    for one line and does not want the audio to start."""
    calls: list[str] = []
    tab.player.play = lambda: calls.append("play")
    tab.set_active(True)
    assert calls == []


def test_choosing_a_file_resets_a_pending_seek(tab, controller):
    tab.set_file("ep01.mkv")
    tab._on_precise_requested(60.0)
    settle()
    tab.set_file("ep02.mkv")
    assert tab.pending_still() is None


def test_the_tab_names_the_file_it_is_showing(tab):
    tab.set_file("ep01.mkv")
    assert tab.current_file() == "ep01.mkv"
    tab.set_file(None)
    assert tab.current_file() is None


def test_the_tab_offers_no_toolbar(tab):
    """Its controls are on the player itself; a second row in the stage head
    would be a width the head cannot spare (see the stage's own width test)."""
    assert tab.toolbar() is None


def test_the_tab_imports_no_core_module():
    """The views rule (`test_views_import_no_core_modules`): the decoder is
    reached through the controller, never imported here."""
    import ast
    import pathlib

    source = pathlib.Path(video_view_module.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert not any(name == "core" or name.startswith("core.") for name in names), names
        assert not any(name == "videocr" or name.startswith("videocr.") for name in names), names
