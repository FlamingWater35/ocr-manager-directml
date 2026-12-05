"""The Video tab, and the wire that makes a clicked still move the player.

What is pinned, and why
    * A click on a still in Crop or Brightness asks the player to go to THAT
      still's time, exactly -- the still is a frame the detector probed, so the
      video must show the same frame or the two surfaces disagree about the
      same moment.
    * The tab decodes nothing itself: it moves the player's position and lets
      `QMediaPlayer` do the seeking. There is no second decoder here and no
      second seek mode.
    * Leaving the tab pauses the player. A video playing behind another tab is
      sound and a GPU decoder nobody asked for.
    * The tab never imports `core` (the views rule).

`StubController` records what the tab asks for rather than decoding anything,
so these tests need no media and no GPU.
"""
from __future__ import annotations

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from app.views import video_view as video_view_module
from app.views.player import VideoLink
from app.views.video_view import VideoTab


def settle() -> None:
    QApplication.processEvents()


class StubController(QObject):
    """The signals and the calls the Video tab is allowed to make."""

    frame_ready = Signal(str, float)
    files_changed = Signal()
    project_opened = Signal(str)
    project_closed = Signal()
    file_changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.project = None
        self.requests: list[tuple[str, tuple[float, ...], bool]] = []
        self.paths: dict[str, str] = {}
        self.entries: dict[str, object] = {}

    def request_frames(self, name, times, exact=False):
        self.requests.append((name, tuple(float(t) for t in times), bool(exact)))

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
    made.entries["ep02.mkv"] = FakeEntry()
    made.paths["ep01.mkv"] = ""            # not a real file: the player stays empty
    made.paths["ep02.mkv"] = ""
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


def with_a_source(tab, name: str = "ep01.mkv", duration: float = 600.0) -> VideoTab:
    """A tab pointing at a file, with the player believing it has one.

    The file is never opened (`video_path` is empty), so no decoder starts;
    `_source` and `_duration` are what `seek()` guards on.
    """
    tab.set_file(name)
    tab.player._source = name
    tab.player._duration = duration
    return tab


# --------------------------------------------------------------------------
# The link
# --------------------------------------------------------------------------

def test_a_clicked_still_moves_the_player_to_that_stills_own_time(tab):
    with_a_source(tab)
    seeks: list[float] = []
    tab.player.seeked.connect(seeks.append)
    tab._link.request(123.5)
    settle()
    # Exact: the still IS the frame at that time, so the video must show it.
    assert seeks == [pytest.approx(123.5)]
    assert tab.player.position() == pytest.approx(123.5)


def test_a_link_click_before_a_file_is_chosen_does_nothing(controller, link, qapp):
    made = VideoTab(controller, link=link)
    try:
        seeks: list[float] = []
        made.player.seeked.connect(seeks.append)
        link.request(50.0)
        settle()
        assert seeks == []
    finally:
        made.page().deleteLater()


def test_the_tab_seeks_the_player_and_never_asks_the_controller_to_decode(tab, controller):
    """One seek mode, and it is the player's own. A `request_frames` here would
    be a second decoder path for the same click."""
    with_a_source(tab)
    tab._link.request(60.0)
    settle()
    assert controller.requests == []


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


def test_choosing_another_file_points_the_player_at_it(tab, controller):
    with_a_source(tab, "ep01.mkv")
    controller.paths["ep02.mkv"] = ""
    tab.set_file("ep02.mkv")
    assert tab.current_file() == "ep02.mkv"
    assert tab.player.source() is None, "an empty path must leave the player empty"


def test_the_tab_names_the_file_it_is_showing(tab):
    tab.set_file("ep01.mkv")
    assert tab.current_file() == "ep01.mkv"
    tab.set_file(None)
    assert tab.current_file() is None


def test_the_tab_offers_no_toolbar(tab):
    """Its controls are on the player itself; a second row in the stage head
    would be a width the head cannot spare (see the stage's own width test)."""
    assert tab.toolbar() is None


def test_the_tab_carries_no_exact_frame_controls(tab):
    """The second seek mode is gone: no toggle on the player, no request hook
    on the tab."""
    assert not hasattr(tab.player.transport, "precise_button")
    assert not hasattr(tab, "_on_precise_requested")
    assert not hasattr(tab, "pending_still")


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
