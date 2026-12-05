"""The built-in video player: the picture, the transport, the two seek modes.

What is pinned, and why
    * The frame rate used for frame stepping is the FILE's, not a fixed 1/30.
      Measured: a 25 fps clip stepped by 1/30 moves 1.2 frames a press, which
      lands between frames and makes "the next frame" a lie. A test asserts the
      step is exactly 1/fps for a given fps.
    * A normal seek can land a frame or two out and the readout says so; an
      exact seek names the time plainly. That difference is the whole reason
      the exact mode exists, so it is asserted on the string.
    * A precise seek is a REQUEST: the player emits `precise_requested` and
      never decodes, so `show_still(None)` (no such frame) must clear the
      spinner rather than leave it turning.
    * The crop box is mapped from native video pixels onto the fitted picture.
      A box drawn in the wrong space would sit beside the subtitle it is
      supposed to be checking.
    * `VideoLink` is the only wire between a still and the player.

No real media here: every test drives the widget directly, and the one that
needs a `QMediaPlayer` skips when Qt Multimedia has no backend.
"""
from __future__ import annotations

import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage

from app.views import player as player_module
from app.views.player import (
    FALLBACK_FRAME_SECONDS,
    RATES,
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


def test_an_exact_seek_names_the_time_plainly():
    assert seek_readout(10.0, None, exact=True) == "0:10"
    assert seek_readout(10.0, 10.0, exact=True) == "0:10"


def test_an_inexact_seek_shows_how_far_off_it_landed():
    """The readout is the only place the two modes differ visibly; hiding the
    difference would make a frame or two of drift invisible."""
    assert seek_readout(10.0, 10.0, exact=False) == "0:10"
    assert seek_readout(10.0, 10.5, exact=False) == "0:10  (+0.50 s)"
    assert seek_readout(10.0, 9.6, exact=False) == "0:10  (-0.40 s)"


def test_a_seek_whose_landing_is_unknown_does_not_invent_a_delta():
    assert seek_readout(10.0, None, exact=False) == "0:10"


# --------------------------------------------------------------------------
# The surface
# --------------------------------------------------------------------------

def test_the_picture_is_fitted_and_never_cropped(qapp):
    """Letterboxed: the burned-in subtitle sits at the bottom edge, and a
    centre-crop would cut it off."""
    surface = VideoSurface(animated=False)
    surface.resize(800, 800)
    surface.set_still(picture(640, 360))
    settle()
    rect = surface.picture_rect()
    assert rect.width() == pytest.approx(800)
    assert rect.height() == pytest.approx(450)
    assert rect.top() == pytest.approx(175)         # centred vertically
    surface.deleteLater()


def test_a_tall_picture_is_pillarboxed(qapp):
    surface = VideoSurface(animated=False)
    surface.resize(400, 400)
    surface.set_still(picture(200, 400))
    settle()
    rect = surface.picture_rect()
    assert rect.height() == pytest.approx(400)
    assert rect.width() == pytest.approx(200)
    assert rect.left() == pytest.approx(100)
    surface.deleteLater()


def test_the_crop_box_is_mapped_from_video_pixels_onto_the_picture(qapp):
    surface = VideoSurface(animated=False)
    surface.resize(800, 450)
    surface.set_still(picture(1920, 1080))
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


def test_a_still_takes_over_from_the_players_frames(qapp):
    surface = VideoSurface(animated=False)
    surface.set_still(picture())
    assert surface.has_still()
    surface.set_still(None)
    assert not surface.has_still()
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
    surface = VideoSurface(animated=False)
    surface.resize(800, 800)
    surface.set_still(picture(640, 360))            # 800x450, top at 175
    settle()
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


def test_the_precise_button_keeps_one_label_and_shows_state_in_its_look(qapp):
    """A label that swaps "on"/"off" made the bar jump width on every click
    (measured: 206 px for "Exact frame: off"), so the state is the button's
    own fill and its tooltip instead."""
    transport = Transport()
    transport.set_precise(True)
    settle()
    on_text = transport.precise_button.text()
    on_tooltip = transport.precise_button.toolTip()
    transport.set_precise(False)
    settle()
    assert transport.precise_button.text() == on_text
    assert transport.precise_button.toolTip() != on_tooltip
    assert transport.precise_button.isChecked() is False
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


def test_a_precise_seek_is_a_request_and_never_a_decode(qapp):
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player.set_source(None)
    requested: list[float] = []
    player.precise_requested.connect(requested.append)
    player._source = "pretend.mkv"                  # enough for seek()'s guard
    player._duration = 100.0
    player.seek(12.5, precise=True)
    assert requested == [pytest.approx(12.5)]
    assert player.surface.waiting()
    player.deleteLater()


def test_an_answered_precise_seek_shows_the_frame_and_stops_the_spinner(qapp):
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._duration = 100.0
    player.seek(12.5, precise=True)
    player.show_still(picture())
    assert player.surface.has_still()
    assert not player.surface.waiting()
    player.deleteLater()


def test_an_unanswered_precise_seek_clears_the_spinner_rather_than_spinning_forever(qapp):
    """`show_still(None)` means "there is no such frame"; the arc must stop."""
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._duration = 100.0
    player.seek(12.5, precise=True)
    player.show_still(None)
    assert not player.surface.waiting()
    player.deleteLater()


def test_frame_stepping_uses_the_files_rate_and_the_exact_path(qapp):
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._duration = 100.0
    player.set_frame_seconds(frame_seconds_for(25))
    seeks: list[float] = []
    player.precise_requested.connect(seeks.append)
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


def test_a_new_source_drops_the_previous_still(qapp):
    """A still belongs to the frame it was decoded from; pointing the player
    at another file must not leave the old picture on the surface."""
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player.surface.set_still(picture())
    player._source = "previous.mkv"
    player.set_source("another.mkv")
    assert not player.surface.has_still()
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


def test_a_precise_timeout_stops_the_spinner(qapp):
    """A precise seek nobody answers (the file changed under it) must not leave
    the surface turning for ever."""
    player = VideoPlayer(animated=False)
    if not player.available():
        pytest.skip("no Qt Multimedia backend")
    player._source = "pretend.mkv"
    player._duration = 100.0
    player.seek(12.5, precise=True)
    assert player.surface.waiting()
    player._precise_timed_out()
    assert not player.surface.waiting()
    player.deleteLater()
