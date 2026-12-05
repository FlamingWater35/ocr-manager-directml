"""A click on a still moves the player to that still's frame.

The review screen shows three kinds of still -- the Crop canvas and its
filmstrip, the Brightness gallery's zoom tiles, the Time ranges timeline's
ticks -- and the same file is open in the Video tab. Clicking a still has to
move the video to the moment the still was taken from, or the two surfaces
describe different times and the screen argues with itself.

What is pinned, and why each detail matters
    * The time asked for is the SAMPLE's own time, not the clicked pixel's.
      The detector probed frames at particular times and those are the only
      frames that exist in the cache; a click lands between two of them, so
      mapping the click would ask for a frame nobody has.
    * Every path that changes the shown sample moves the player: a thumbnail
      click, the ◀ / ▶ buttons, a row in the inspector, the compact timeline.
      One of them going through a different path is how a review screen ends
      up showing two different moments.
    * The Brightness tab moves it to the highlighted tile's time, and the tile
      it rings is the one nearest the click.

`StubController` stands in for the real one so no frame is ever decoded.
"""
from __future__ import annotations

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from app.views.player import VideoLink


def settle() -> None:
    QApplication.processEvents()


class StubController(QObject):
    """Just enough of `ProjectController` for the two tabs to be built."""

    frame_ready = Signal(str, float)
    files_changed = Signal()
    project_opened = Signal(str)
    project_closed = Signal()
    file_changed = Signal(str)
    folder_changed = Signal()
    strips_ready = Signal(str)
    activity_changed = Signal()

    def __init__(self):
        super().__init__()
        self.project = None
        self.requests: list[tuple[str, tuple[float, ...], bool]] = []
        self.frames: dict[tuple[str, float], object] = {}
        self.entries: dict[str, object] = {}

    def request_frames(self, name, times, exact=False):
        self.requests.append((name, tuple(float(t) for t in times), bool(exact)))

    def request_strips(self, *args, **kwargs):
        pass

    def request_thumbnails(self, *args, **kwargs):
        pass

    def request_warm(self, *args, **kwargs):
        pass

    def frame(self, name, time, exact=False):
        return None

    def frame_unavailable(self, name, time):
        return False

    def frame_pending(self, name, time, exact=False):
        return True

    def strip(self, name, time):
        return None

    def strip_unavailable(self, name, time):
        return False

    def entry(self, name):
        return self.entries[name]

    def names(self):
        return list(self.entries)

    def update_file(self, *args, **kwargs):
        pass

    def shuffle_lines(self, *args, **kwargs):
        pass

    def set_line_marks(self, *args, **kwargs):
        pass


class FakeCrop:
    def __init__(self):
        self.x, self.y, self.width, self.height = 288, 952, 1344, 125


class FakeMedia:
    def __init__(self):
        self.width, self.height, self.fps, self.duration = 1920, 1080, 30.0, 1418.0


class FakeEvidence(dict):
    pass


class FakeEntry:
    def __init__(self):
        self.name = "ep01.mkv"
        self.crop = FakeCrop()
        self.media = FakeMedia()
        self.evidence = FakeEvidence()
        self.lines = ()
        self.time_ranges = None


@pytest.fixture
def controller(qapp):
    made = StubController()
    made.entries["ep01.mkv"] = FakeEntry()
    yield made
    made.deleteLater()


@pytest.fixture
def link(qapp):
    return VideoLink()


# --------------------------------------------------------------------------
# Crop: every path that changes the shown sample
# --------------------------------------------------------------------------

@pytest.fixture
def crop_tab(qapp, controller, link):
    from app.views.crop_view import CropTab

    made = CropTab(controller, link=link)
    made.page().show()
    settle()
    yield made
    made.page().close()
    made.page().deleteLater()
    settle()


def _sample(time: float):
    """One `CropSampleView`, the type the tab actually holds."""
    from app.views.crop_view import CropSampleView

    return CropSampleView(time=float(time), boxes=((288, 952, 1344, 125),), kept=True, lines=1)


def _give_samples(tab, times):
    tab._samples = [_sample(t) for t in times]
    tab._selected = 0


def test_selecting_a_sample_asks_the_player_for_that_samples_time(crop_tab, controller, link):
    _give_samples(crop_tab, [60.0, 120.0, 180.0])
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    crop_tab.select(1)
    assert seen == [pytest.approx(120.0)]


def test_stepping_the_filmstrip_moves_the_player_too(crop_tab, link):
    _give_samples(crop_tab, [60.0, 120.0, 180.0])
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    crop_tab.step(1)
    crop_tab.step(1)
    crop_tab.step(-1)
    assert seen == [pytest.approx(120.0), pytest.approx(180.0), pytest.approx(120.0)]


def test_the_compact_timeline_asks_for_the_nearest_sample_not_the_clicked_time(crop_tab, link):
    """A click lands between two probed frames; the sample is what the canvas
    is about to show, so that is the moment the video must agree with."""
    _give_samples(crop_tab, [60.0, 120.0, 180.0])
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    crop_tab.select_nearest(118.0)
    assert seen == [pytest.approx(120.0)]
    assert crop_tab._selected == 1


def test_the_first_sample_is_shown_on_arrival_and_moves_the_player(crop_tab, controller, link):
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    _give_samples(crop_tab, [42.0, 90.0])
    crop_tab.select(0)
    assert seen == [pytest.approx(42.0)]


def test_no_samples_means_nothing_to_seek(crop_tab, link):
    crop_tab._samples = []
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    crop_tab.select(0)
    crop_tab.step(1)
    crop_tab.select_nearest(100.0)
    assert seen == []


def test_a_tab_built_without_a_link_still_works(qapp, controller):
    """The link is optional so a tab can be built alone (tests do, and so does
    a future single-tab screen); it must not be a requirement."""
    from app.views.crop_view import CropTab

    made = CropTab(controller)
    made.page().show()
    try:
        settle()
        _give_samples(made, [60.0, 120.0])
        made.select(1)                       # no link: no error, nothing to move
        assert made._selected == 1
    finally:
        made.page().close()
        made.page().deleteLater()
        settle()


# --------------------------------------------------------------------------
# Brightness: the highlighted tile
# --------------------------------------------------------------------------

@pytest.fixture
def brightness_tab(qapp, controller, link):
    from app.views.brightness_view import BrightnessTab

    made = BrightnessTab(controller, link=link)
    made.page().show()
    settle()
    yield made
    made.page().close()
    made.page().deleteLater()
    settle()


def _give_tiles(tab, times):
    """The tab's own tile type: a `GalleryTile` spec in a `ZoomTile`."""
    from app.views.brightness_view import LINE_KIND, GalleryTile, ZoomTile

    tab._tiles = [ZoomTile(GalleryTile(kinds=(LINE_KIND,), time=float(t))) for t in times]
    tab._highlighted = None


def test_highlighting_a_tile_moves_the_player_to_that_tiles_time(brightness_tab, link):
    _give_tiles(brightness_tab, [60.0, 120.0, 180.0])
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    brightness_tab.highlight_nearest(118.0)
    assert seen == [pytest.approx(120.0)]
    assert brightness_tab.highlighted_tile().time == pytest.approx(120.0)


def test_highlighting_with_no_tiles_moves_nothing(brightness_tab, link):
    brightness_tab._tiles = []
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    brightness_tab.highlight_nearest(100.0)
    assert seen == []


def test_the_brightness_tab_rings_exactly_one_tile(brightness_tab, link):
    _give_tiles(brightness_tab, [60.0, 120.0, 180.0])
    brightness_tab.highlight_nearest(61.0)
    ringed = [tile for tile in brightness_tab._tiles if tile.is_highlighted()]
    assert len(ringed) == 1
    assert ringed[0].time == pytest.approx(60.0)
