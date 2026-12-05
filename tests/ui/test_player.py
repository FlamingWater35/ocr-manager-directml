"""The built-in video player: the picture, the transport, the seek.

What is pinned, and why
    * The frame rate used for frame stepping is the FILE's, not a fixed 1/30.
      Measured: a 25 fps clip stepped by 1/30 moves 1.2 frames a press, which
      lands between frames and makes "the next frame" a lie. A test asserts the
      step is exactly 1/fps for a given fps.
    * There is one seek mode. `setPosition` measured frame-exact against
      ffprobe at 10 of 10 sampled times, so a second "precise" mode only added
      a second of latency; the readout names the target and nothing else.
    * Opening a file primes the pipeline: playback starts and pauses on the
      first frame. Measured, a `setPosition` on a `StoppedState` player
      delivers NO frame while the clock still moves -- the "seeking is broken
      until Play is pressed" report. After priming, seeks to 30 s and 75.5 s
      each delivered exactly one frame.
    * The crop box is mapped from native video pixels onto the fitted picture.
      A box drawn in the wrong space would sit beside the subtitle it is
      supposed to be checking.
    * `VideoLink` is the only wire between a still and the player.

No real media here: every test drives the widget directly, and the ones that
need a `QMediaPlayer` skip when Qt Multimedia has no backend.
"""
from __future__ import annotations

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage

from app.views import player as player_module
from app.views.player import (
    FALLBACK_FRAME_SECONDS,
    PLAY_TEXT,
    RATES,
    STEP_BACK_TEXT,
    STEP_FORWARD_TEXT,
    SeekTrack,
    Transport,
    VideoLink,
    VideoPlayer,
    VideoSurface,
    clock_text,
    frame_seconds_for,
    seek_readout,
)


def settle() -> None:
    from PySide6.QtWidgets import QApplication

    QApplication.processEvents()


def picture(width: int = 640, height: int = 360, colour: int = 0xFF203040) -> QImage:
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(colour)
    return image


def surface_with(size: tuple[int, int], widget: tuple[int, int]) -> VideoSurface:
    """A surface holding `size`-pixel frames, laid out at `widget` pixels."""
    surface = VideoSurface(animated=False)
    surface.resize(*widget)
    surface.set_frame(_FakeFrame(*size))
    settle()
    return surface


class _FakeFrame:
    """The two calls the surface makes on a frame, without a media backend.

    `has_frame()` only asks whether it is not None, `picture_size()` asks for
    width and height, and `paintEvent` calls `paint()`. Standing in for a
    `QVideoFrame` here keeps the geometry tests runnable on a machine with no
    multimedia DLLs at all.
    """

    def __init__(self, width: int, height: int):
        self._width = width
        self._height = height

    def isValid(self) -> bool:
        return True

    def width(self) -> int:
        return self._width

    def height(self) -> int:
        return self._height

    def paint(self, *_args) -> None:
        return None


# --------------------------------------------------------------------------
# The arithmetic
# --------------------------------------------------------------------------

def test_frame_seconds_is_one_over_the_files_own_rate():
    assert frame_seconds_for(25) == pytest.approx(0.04)
    assert frame_seconds_for(30) == pytest.approx(1 / 30)
    assert frame_seconds_for(23.976) == pytest.approx(1 / 23.976)


def test_an_unknown_rate_falls_back_to_25_fps():
    """The common case for the sources this app is pointed at, and the reason
    the fallback is 0.04 and not 1/30: a 25 fps clip stepped by 1/30 moves 1.2
    frames, which is not a frame at all."""
    assert frame_seconds_for(None) == FALLBACK_FRAME_SECONDS
    assert frame_seconds_for(0) == FALLBACK_FRAME_SECONDS
    assert frame_seconds_for(-5) == FALLBACK_FRAME_SECONDS
    assert frame_seconds_for("nonsense") == FALLBACK_FRAME_SECONDS
    assert FALLBACK_FRAME_SECONDS == pytest.approx(0.04)


def test_the_clock_reads_like_a_player():
    assert clock_text(0.0, 0.0) == "0:00 / 0:00"
    assert clock_text(83.4, 347.0) == "1:23 / 5:47"
    assert clock_text(3661.0, 3661.0) == "1:01:01 / 1:01:01"


def test_a_seek_readout_names_the_time_it_asked_for():
    """One mode, so one form: the target. A landed delta is only shown when a
    caller actually knows one, which `seek()` never does."""
    assert seek_readout(10.0) == "0:10"
    assert seek_readout(10.0, None) == "0:10"
    assert seek_readout(10.0, 10.0) == "0:10"
    assert seek_readout(10.0, 10.5) == "0:10  (+0.50 s)"
    assert seek_readout(10.0, 9.6) == "0:10  (-0.40 s)"


# --------------------------------------------------------------------------
# The surface
# --------------------------------------------------------------------------

def test_the_picture_is_fitted_and_never_cropped(qapp):
    """Letterboxed: the burned-in subtitle sits at the bottom edge, and a
    centre-crop would cut it off."""
    surface = surface_with((640, 360), (800, 800))
    rect = surface.picture_rect()
    assert rect.width() == pytest.approx(800)
    assert rect.height() == pytest.approx(450)
    assert rect.top() == pytest.approx(175)         # centred vertically
    surface.deleteLater()


def test_a_tall_picture_is_pillarboxed(qapp):
    surface = surface_with((200, 400), (400, 400))
    rect = surface.picture_rect()
    assert rect.height() == pytest.approx(400)
    assert rect.width() == pytest.approx(200)
    assert rect.left() == pytest.approx(100)
    surface.deleteLater()


def test_the_crop_box_is_mapped_from_video_pixels_onto_the_picture(qapp):
    surface = surface_with((1920, 1080), (800, 450))
    surface.set_box((288, 952, 1344, 125), (1920, 1080))
    settle()
    rect = surface.box_rect()
    picture_rect = surface.picture_rect()
    assert rect is not None
    # 288/1920 = 0.15 across, 952/1080 = 0.881 down.
    assert rect.left() == pytest.approx(picture_rect.left() + 0.15 * picture_rect.width())
    assert rect.top() == pytest.approx(picture_rect.top() + (952 / 1080) * picture_rect.height())
    assert rect.width() == pytest.approx(0.7 * picture_rect.width())
    surface.deleteLater()


def test_a_box_without_a_video_size_is_not_drawn(qapp):
    """Mapping needs both spaces; without the video's own size the box would
    be drawn in the wrong place, which is worse than not drawn."""
    surface = VideoSurface(animated=False)
    surface.resize(800, 450)
    surface.set_box((288, 952, 1344, 125), (0, 0))
    settle()
    assert surface.box_rect() is None
    surface.deleteLater()


def test_a_frame_replaces_the_previous_one(qapp):
    """The defect this guards: while a decoded still could take over the
    surface, later seeks painted underneath it and the picture froze."""
    surface = VideoSurface(animated=False)
    assert not surface.has_frame()
    surface.set_frame(_FakeFrame(640, 360))
    assert surface.has_frame()
    surface.set_frame(_FakeFrame(1920, 1080))
    assert surface.picture_size() == (1920, 1080)
    surface.set_frame(None)
    assert not surface.has_frame()
    surface.deleteLater()


def test_the_spinner_turns_only_while_a_frame_is_genuinely_coming(qapp):
    surface = VideoSurface(animated=False)
    surface.set_waiting(True)
    assert surface.waiting()
    surface.set_waiting(False)
    assert not surface.waiting()
    surface.deleteLater()


def test_a_click_asks_for_a_fraction_of_the_picture_not_the_widget(qapp):
    """The picture is letterboxed, so a click in the black bar must not map to
    the start of the clip."""
    surface = surface_with((640, 360), (800, 800))    # 800x450, top at 175
    fractions: list[float] = []
    surface.clicked.connect(fractions.append)
    rect = surface.picture_rect()
    event_point = QPointF(rect.left() + rect.width() * 0.5, rect.center().y())
    from PySide6.QtGui import QMouseEvent

    event = QMouseEvent(QMouseEvent.Type.MouseButtonPress, event_point,
                        surface.mapToGlobal(event_point.toPoint()),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)
    surface.mousePressEvent(event)
    assert fractions == [pytest.approx(0.5)]
    surface.deleteLater()


def test_the_arrow_keys_step_one_frame(qapp):
    surface = VideoSurface(animated=False)
    steps: list[int] = []
    surface.stepped.connect(steps.append)
    from PySide6.QtGui import QKeyEvent

    for key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Right):
        surface.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))
    assert steps == [-1, 1, 1]
    surface.deleteLater()


# --------------------------------------------------------------------------
# The transport
# --------------------------------------------------------------------------

def test_the_scrub_bar_reports_a_fraction_of_its_rail(qapp):
    track = SeekTrack()
    track.resize(400, track.height())
    settle()
    fractions: list[float] = []
    track.seek_requested.connect(fractions.append)
    rail = track.rail()
    from PySide6.QtGui import QMouseEvent

    point = QPointF(rail.left() + rail.width() * 0.25, rail.center().y())
    event = QMouseEvent(QMouseEvent.Type.MouseButtonPress, point,
                        track.mapToGlobal(point.toPoint()),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)
    track.mousePressEvent(event)
    assert fractions == [pytest.approx(0.25)]
    track.deleteLater()


def test_the_transport_shows_the_time_and_the_rate(qapp):
    transport = Transport()
    transport.set_times(83.4, 347.0)
    transport.set_rate(0.5)
    transport.set_playing(True)
    settle()
    assert transport.clock.full_text() == "1:23 / 5:47"
    assert transport.rate_button.text() == "0.5x"
    assert transport.track.fraction() == pytest.approx(83.4 / 347.0)
    transport.deleteLater()


def test_the_play_and_step_buttons_are_different_shapes(qapp):
    """They were both U+25B6 for a while: two identical triangles side by side,
    one starting playback and one stepping 33 ms. The step glyphs are the
    bar-style media ones (U+23F4/U+23F5), which read as "step"."""
    transport = Transport()
    assert transport.play_button.text() == PLAY_TEXT
    assert transport.back_button.text() == STEP_BACK_TEXT
    assert transport.forward_button.text() == STEP_FORWARD_TEXT
    assert len({PLAY_TEXT, STEP_BACK_TEXT, STEP_FORWARD_TEXT}) == 3, (
        f"two buttons share a glyph: {PLAY_TEXT!r} {STEP_BACK_TEXT!r} {STEP_FORWARD_TEXT!r}")
    assert transport.play_button.toolTip() != transport.forward_button.toolTip()
    transport.deleteLater()


def test_pausing_changes_the_play_button_into_a_pause_button(qapp):
    transport = Transport()
    transport.set_playing(True)
    assert transport.play_button.text() == player_module.PAUSE_TEXT
    transport.set_playing(False)
    assert transport.play_button.text() == PLAY_TEXT
    transport.deleteLater()


def test_the_transport_has_no_seek_mode_toggle(qapp):
    """There is one seek mode; a second toggle would be a switch with nothing
    on the other side of it."""
    transport = Transport()
    assert not hasattr(transport, "precise_button")
    assert not hasattr(transport, "set_precise")
    transport.deleteLater()


def test_the_transport_never_asks_for_more_width_than_the_stage_has(qapp):
    """The head must fit the tab buttons beside this bar in 730 px at
    UI_SCALE 1.25 (tests/ui/test_ranges_view.py pins the whole stage; this
    pins the bar's own share)."""
    from app.theme import tokens

    transport = Transport()
    settle()
    room = 1440 - tokens.RAIL_WIDTH - tokens.INSPECTOR_WIDTH
    assert transport.minimumSizeHint().width() <= room
    transport.deleteLater()


# --------------------------------------------------------------------------
# The player
# --------------------------------------------------------------------------

def test_the_player_reports_a_missing_backend_instead_of_raising(qapp, monkeypatch):
    """A bundle built without the multimedia DLLs must still start."""
    monkeypatch.setattr(player_module, "VideoPlayer", player_module.VideoPlayer)
    player = VideoPlayer(animated=False)
    if not player.available():
        assert player.error()
        assert player.surface.placeholder() == player_module.NO_BACKEND_TEXT
        assert not player.transport.isEnabled()
    player.deleteLater()


def test_a_seek_moves_the_position_and_asks_the_player_to_jump(qapp):
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"                  # enough for seek()'s guard
    player._duration = 100.0
    seeks: list[float] = []
    player.seeked.connect(seeks.append)
    player.seek(12.5)
    assert seeks == [pytest.approx(12.5)]
    assert player.position() == pytest.approx(12.5)
    assert player.surface.waiting(), "a seek must show that a frame is coming"
    player.deleteLater()


def test_a_seek_is_clamped_to_the_file(qapp):
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._duration = 100.0
    player.seek(500.0)
    assert player.position() == pytest.approx(100.0)
    player.seek(-5.0)
    assert player.position() == pytest.approx(0.0)
    player.deleteLater()


def test_the_first_frame_of_a_new_source_pauses_playback(qapp):
    """Priming: the source is started to decode one frame, and paused on it.

    A `setPosition` on a `StoppedState` player delivers no frame at all while
    the clock still moves, so without this a seek before the first play looks
    like a frozen picture.
    """
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._priming = True
    player._wants_play = False
    player._on_frame(_FakeFrame(640, 360))
    assert not player._priming
    assert player.primed()
    assert player._player.playbackState() != player._player.PlaybackState.PlayingState
    player.deleteLater()


def test_a_play_pressed_while_priming_is_not_undone(qapp):
    """An impatient click must win: the pause at the end of priming is for the
    poster frame, not a veto on playback."""
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._priming = True
    player._wants_play = True
    player._on_frame(_FakeFrame(640, 360))
    assert not player._priming
    assert player._wants_play
    player.deleteLater()


def test_frame_stepping_uses_the_files_rate(qapp):
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._duration = 100.0
    player.set_frame_seconds(frame_seconds_for(25))
    seeks: list[float] = []
    player.seeked.connect(seeks.append)
    player._position = 10.0
    player.step_frames(1)
    player.step_frames(-3)
    # 1/25 = 0.04 exactly, and each step starts from where the last one left
    # the position: 10.0 -> 10.04 -> 9.92. A 1/30 step would have given
    # 10.0333 then 9.9333, which is not a frame boundary of a 25 fps clip.
    assert seeks == [pytest.approx(10.04), pytest.approx(9.92)]
    player.deleteLater()


def test_the_rate_cycles_through_the_documented_speeds(qapp):
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    seen = [player.rate()]
    for _ in range(len(RATES)):
        player.cycle_rate()
        seen.append(player.rate())
    assert seen[0] == 1.0
    assert seen[-1] == 1.0                       # wrapped
    assert set(seen) == set(RATES)
    player.set_rate(0.25)
    assert player.rate() == 0.25
    player.deleteLater()


def test_setting_a_source_that_is_not_a_file_clears_it(qapp):
    player = VideoPlayer(animated=False)
    player.set_source("this/does/not/exist.mkv")
    assert player.source() is None
    player.deleteLater()


def test_a_new_source_drops_the_previous_frame(qapp):
    """A frame belongs to the file it was decoded from; pointing the player at
    another file must not leave the old picture on the surface."""
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player.surface.set_frame(_FakeFrame(640, 360))
    player._source = "previous.mkv"
    player.set_source("another.mkv")
    assert not player.surface.has_frame()
    player.deleteLater()


# --------------------------------------------------------------------------
# The link
# --------------------------------------------------------------------------

def test_the_link_carries_a_time_and_clamps_it(qapp):
    link = VideoLink()
    seen: list[float] = []
    link.seek_requested.connect(seen.append)
    link.request(12.5)
    link.request(-3.0)
    assert seen == [pytest.approx(12.5), pytest.approx(0.0)]
