"""The episode view's screens (app/views/episode/), offscreen, over a stub
controller.

The stub is a QObject carrying the controller's real signals and the
methods the episode views call -- the existing ones with ProjectController's
signatures, and the new episode ones from the plan's controller contract,
which the real controller does not have yet. Nothing decodes: a "frame" is
a small numpy array the test delivers with `deliver_frame`, emitting
`frame_ready` exactly as the controller does. Clocks are fake; animations
are off (`animated=False`), so every assertion is about what is shown, not
when."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.episode_feed import Line, LineFeed, format_ts
from app.run_snapshot import CANCELLED, DONE, FAILED, QUEUED, RUNNING, RunFileRow, RunSnapshot
from app.theme import tokens
from app.views.episode import DoneView, PrepareView, ScriptPanel, WorkingView
from app.views.episode import prepare as prepare_module
from app.views.episode.done import (OUTCOME_DONE, OUTCOME_FAILED, OUTCOME_STOPPED, STOPPED_MARK,
                                    STOPPED_MARK_COLOUR)
from app.views.episode.prepare import (
    ACTIVE,
    CONFIRMING_LABEL,
    HEADLINE_FLAGGED,
    HEADLINE_READY,
    HEADLINE_WORKING,
    MISSING,
    MODE_FLAGGED,
    MODE_READY,
    MODE_WORKING,
    WAITING,
)
from app.views.episode.prepare import (
    DONE as CHECK_DONE,
)
from app.views.episode.slideshow import pushed_rect
from app.views.episode.working import (
    STATUS_DIALOGUE,
    STATUS_LABELS,
    STATUS_STARTING,
    TITLE_DIALOGUE,
    TITLE_LABELS,
)
from core.detect import crop as crop_detect
from core.detect.brightness import FLAG_NARROW_PLATEAU
from core.project import (
    Brightness,
    Crop,
    FileEntry,
    FolderSettings,
    Media,
    ReviewState,
    Source,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "EP06.mkv"
VIDEO_DIR = "/videos/anime/S2"


def settle() -> None:
    QApplication.processEvents()


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _key(name: str, time_value: float) -> tuple:
    return name, round(float(time_value), 3)


class StubController(QObject):
    """ProjectController's signals and the calls the episode views make."""

    project_opened = Signal(str)
    project_closed = Signal()
    files_changed = Signal()
    file_changed = Signal(str)
    folder_changed = Signal()
    activity_changed = Signal()
    frame_ready = Signal(str, float)
    run_changed = Signal()
    run_subtitle = Signal(str, float, float, str)

    def __init__(self, entry: FileEntry, folder: FolderSettings | None = None):
        super().__init__()
        self.project = SimpleNamespace(path=VIDEO_DIR, folder=folder or FolderSettings(), files={entry.name: entry})
        self.pending: dict[str, set[str]] = {}
        self.running: dict[str, set[str]] = {}
        self.startable: list[str] = []
        self.frames: dict[tuple, np.ndarray] = {}
        self.unavailable: set[tuple] = set()      # times the decoder could not read
        self.inflight: set[tuple] = set()         # times a fetch is under way for
        self.requests: list[tuple[str, list[float]]] = []
        self.snapshot: RunSnapshot | None = None
        self.subtitles: list[tuple[float, float, str]] = []
        self.done: set[str] = set()
        self.seed: str | None = None
        self.confirming: set[str] = set()
        self.estimate: float | None = None
        self.kept = 1200.0
        self.speed: float | None = None
        self.output: list[tuple[float, float, str]] = []

    # existing controller API
    def entry(self, name: str) -> FileEntry:
        return self.project.files[name]

    def pending_detectors(self) -> dict[str, set[str]]:
        return {name: set(kinds) for name, kinds in self.pending.items()}

    def running_detectors(self, name: str) -> set[str]:
        return set(self.running.get(name, set()))

    def startable_files(self, *, include_done: bool = False) -> list[str]:
        return list(self.startable)

    def request_frames(self, name: str, times: list[float], exact: bool = False) -> None:
        self.requests.append((name, list(times)))

    def frame(self, name: str, time: float, exact: bool = False):
        return self.frames.get(_key(name, time))

    def frame_unavailable(self, name: str, time: float) -> bool:
        return _key(name, time) in self.unavailable

    def frame_pending(self, name: str, time: float, exact: bool = False) -> bool:
        return _key(name, time) in self.inflight

    def run_snapshot(self) -> RunSnapshot | None:
        return self.snapshot

    def run_subtitles(self, name: str) -> list[tuple[float, float, str]]:
        return list(self.subtitles)

    def is_done(self, name: str) -> bool:
        return name in self.done

    # the plan's new episode API
    def episode_name(self) -> str | None:
        return NAME

    def episode_seed_source(self) -> str | None:
        return self.seed

    def brightness_confirm_expected(self, name: str) -> bool:
        return name in self.confirming

    def episode_estimate_seconds(self) -> float | None:
        return self.estimate

    def episode_kept_duration(self, name: str) -> float:
        return self.kept

    def episode_speed_hint(self) -> float | None:
        return self.speed

    def output_path(self, name: str) -> str:
        return f"{VIDEO_DIR}/{self.output_label(name)}"

    def output_label(self, name: str) -> str:
        return f"zh/{Path(name).stem}.zh.ass"

    def output_lines(self, name: str) -> list[tuple[float, float, str]]:
        return list(self.output)

    # test helpers
    def deliver_frame(self, name: str, time_value: float) -> None:
        self.frames[_key(name, time_value)] = np.full((72, 128, 3), 40, dtype=np.uint8)
        self.frame_ready.emit(name, time_value)

    def requested_times(self) -> list[float]:
        return [t for _name, times in self.requests for t in times]


def pending_entry() -> FileEntry:
    return FileEntry(NAME, media=Media(1920, 1080, 1420.0, 23.976), review=ReviewState.PENDING)


def ready_entry(review=ReviewState.PROPOSED) -> FileEntry:
    return FileEntry(NAME, media=Media(1920, 1080, 1420.0, 23.976), review=review,
                     crop=Crop(288, 900, 1344, 120, Source.DETECTED), brightness=Brightness(210, Source.DETECTED),
                     sample_time=578.0, evidence={"audio": {"speech": [[1.0, 2.0]]}})


def flagged_entry() -> FileEntry:
    entry = ready_entry(ReviewState.FLAGGED)
    entry.flags["crop"] = crop_detect.FLAG_LOW_AGREEMENT
    return entry


def run_snapshot(state=RUNNING, progress=0.0, phase="Extracting dialogue", *, lines=0, finished=False,
                 error="", started_at=0.0, finished_at=None) -> RunSnapshot:
    row = RunFileRow(NAME, state=state, phase=phase, progress=progress, lines=lines, error=error,
                     started_at=started_at, finished_at=finished_at)
    return RunSnapshot(files=(row,), started_at=started_at, parallel=1, finished=finished,
                       finished_at=finished_at if finished else None)


def batch(count: int, first: float = 100.0) -> list[tuple[float, float, str]]:
    return [(first + 3.0 * i, first + 3.0 * i + 2.0, f"第{i}句") for i in range(count)]


# --------------------------------------------------------------------------
# The import boundary
# --------------------------------------------------------------------------

def test_episode_views_import_no_core_modules():
    offenders = []
    for path in sorted((REPO_ROOT / "app" / "views" / "episode").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            offenders += [f"{path.name}: {m}" for m in modules if m.split(".")[0] in ("core", "videocr")]
    assert offenders == []


# --------------------------------------------------------------------------
# PrepareView
# --------------------------------------------------------------------------

def test_prepare_ticks_the_checklist_from_the_entry_and_pending_detectors(qapp):
    controller = StubController(pending_entry())
    controller.pending[NAME] = {"audio_profile", "crop", "brightness"}
    controller.running[NAME] = {"audio_profile"}
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.mode() == MODE_WORKING
    assert view.headline.text() == HEADLINE_WORKING
    assert [state for _label, state in view.checklist()] == [CHECK_DONE, ACTIVE, WAITING, WAITING]
    assert [label for label, _state in view.checklist()] == [
        "Read the video", "Listened for speech", "Finding the subtitle area", "Measuring subtitle brightness"]
    assert not view.start_button.isEnabled()
    assert view.preview.isHidden()
    assert view.progress.fraction() == pytest.approx(0.25)


def test_prepare_all_green(qapp):
    controller = StubController(ready_entry())
    controller.startable = [NAME]
    controller.estimate = 360.0
    controller.seed = "EP05.mkv"
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.mode() == MODE_READY
    assert view.headline.text() == HEADLINE_READY
    assert view.subline.text() == "Found the subtitles and tuned the brightness | About 6 min on this computer"
    assert view.seed_note.text() == "Starting from EP05's settings"
    assert view.start_button.isEnabled()
    assert view.primary_button() is view.start_button
    assert view.start_button.property("variant") == "primary"
    assert view.review_button.property("variant") == "default"
    assert view.reason.isHidden()
    assert view.preview.box() == (288, 900, 1344, 120) and view.preview.tone() == "ok"
    assert controller.requested_times() == [578.0]            # the crop's first hit
    controller.deliver_frame(NAME, 578.0)
    assert view.preview.has_image()


def test_prepare_leaves_out_the_estimate_without_a_remembered_speed(qapp):
    controller = StubController(ready_entry(ReviewState.REVIEWED))
    controller.startable = [NAME]
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.subline.text() == "Found the subtitles and tuned the brightness"
    assert view.seed_note.isHidden()


def test_prepare_enter_starts_when_all_green(qapp):
    controller = StubController(ready_entry())
    controller.startable = [NAME]
    view = PrepareView(controller)
    view.set_file(NAME)
    started = []
    view.start_requested.connect(lambda: started.append(True))
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert started == [True]


def test_prepare_needs_a_look(qapp):
    controller = StubController(flagged_entry())
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.mode() == MODE_FLAGGED
    assert view.headline.text() == HEADLINE_FLAGGED
    assert view.reason.text() == "⚠ Subtitle area: few frames agreed"
    assert not view.start_button.isEnabled()
    assert view.primary_button() is view.review_button
    assert view.review_button.property("variant") == "primary"
    assert view.start_button.property("variant") == "default"
    assert view.preview.tone() == "warn"
    assert view.flagged_field() == "crop"
    reviews = []
    view.review_requested.connect(lambda: reviews.append(True))
    QTest.keyClick(view, Qt.Key.Key_Return)                  # Enter presses the primary button: Review
    view.review_button.click()
    assert reviews == [True, True]


def doubted_brightness_entry() -> FileEntry:
    entry = ready_entry(ReviewState.FLAGGED)
    entry.flags["brightness"] = FLAG_NARROW_PLATEAU
    return entry


def test_prepare_waits_for_a_confirm_that_may_retire_the_doubt(qapp):
    """A doubted brightness is FLAGGED the moment it is measured, but the
    confirm stage still has the OCR engine read a strip at it and usually
    clears the doubt: saying "take a quick look" before that answer is in
    tells the user detection failed when it had not finished."""
    controller = StubController(doubted_brightness_entry())
    controller.confirming = {NAME}
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.mode() == MODE_WORKING
    assert view.headline.text() == HEADLINE_WORKING
    assert view.checklist()[-1] == (CONFIRMING_LABEL, ACTIVE)
    assert not view.reason.isVisible()

    controller.entry(NAME).review = ReviewState.PROPOSED        # the confirm read the strip
    controller.entry(NAME).flags["brightness"] = ""
    controller.confirming = set()
    controller.file_changed.emit(NAME)
    settle()
    assert view.mode() == MODE_READY


def test_prepare_says_take_a_look_once_the_confirm_could_not_help(qapp):
    controller = StubController(doubted_brightness_entry())
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.mode() == MODE_FLAGGED
    assert view.checklist()[-1] == ("Measuring subtitle brightness", CHECK_DONE)


def test_prepare_start_follows_startable_whatever_the_screen_says(qapp):
    controller = StubController(ready_entry())
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.mode() == MODE_READY and not view.start_button.isEnabled()
    controller.startable = [NAME]
    controller.run_changed.emit()
    settle()
    assert view.start_button.isEnabled()


def test_prepare_moves_to_all_green_when_detection_finishes(qapp):
    entry = pending_entry()
    controller = StubController(entry)
    controller.pending[NAME] = {"crop", "brightness"}
    controller.running[NAME] = {"crop"}
    view = PrepareView(controller)
    view.set_file(NAME)
    assert view.mode() == MODE_WORKING
    ready = ready_entry()
    controller.project.files[NAME] = ready
    controller.pending.clear()
    controller.running.clear()
    controller.startable = [NAME]
    controller.file_changed.emit(NAME)
    settle()
    assert view.mode() == MODE_READY and view.start_button.isEnabled()


def test_prepare_a_job_that_left_no_value_does_not_hang_the_checklist(qapp):
    entry = ready_entry()
    entry.evidence.clear()                                   # the audio profile found no audio
    controller = StubController(entry)
    view = PrepareView(controller)
    view.set_file(NAME)
    assert dict(view.checklist())["Listened for speech"] == MISSING
    assert view.mode() == MODE_READY


def test_prepare_labels_only_needs_no_crop_or_brightness(qapp):
    entry = FileEntry(NAME, media=Media(1920, 1080, 1420.0, 23.976), review=ReviewState.PROPOSED,
                      evidence={"audio": {}} )
    entry.evidence["audio"] = {"speech": []}
    controller = StubController(entry, FolderSettings(dialogue_enabled=False, labels_enabled=True))
    view = PrepareView(controller)
    view.set_file(NAME)
    assert [state for _label, state in view.checklist()] == [CHECK_DONE] * 4
    assert view.subline.text() == prepare_module.READY_LABELS


# --------------------------------------------------------------------------
# ScriptPanel
# --------------------------------------------------------------------------

def test_script_rows_follow_and_click(qapp):
    panel = ScriptPanel(animated=False)
    panel.resize(300, 200)
    panel.show()
    for line in batch(40):
        panel.append(line)
    settle()
    assert panel.count() == 40 and panel.count_text() == "40 lines"
    assert panel.row_texts()[0] == f"{format_ts(100.0)} → {format_ts(102.0)}  第0句"
    bar = panel.list_view.verticalScrollBar()
    assert panel.is_following() and bar.value() == bar.maximum()
    bar.setValue(0)                                          # the user scrolls up
    assert not panel.is_following()
    panel.append((500.0, 501.0, "late"))
    assert bar.value() == 0                                  # held still while reading
    clicked = []
    panel.line_clicked.connect(lambda s, e, t: clicked.append((s, e, t)))
    panel.click_row(2)
    assert clicked == [(106.0, 108.0, "第2句")]
    panel.follow_button.click()
    settle()
    assert panel.is_following() and bar.value() == bar.maximum()
    panel.set_total(60)
    assert panel.count_text() == "60 lines"
    panel.close()


def test_the_follow_button_never_becomes_a_window_of_its_own(qapp):
    """A widget added to a layout that is not in a widget yet has no parent,
    so showing it then paints a stray frame on the desktop. That is what made
    the small window flash up on every launch: `ScriptPanel.__init__` showed
    `follow_button` while its `QHBoxLayout` was still free, which cost a
    656x519 native window for ~15 ms before the real one appeared. The layout
    is installed first now, and this pins it -- an unparented child here is
    the whole defect, so `isWindow()` is the assertion, not the size."""
    panel = ScriptPanel(animated=False)
    assert panel.follow_button.parent() is panel
    assert not panel.follow_button.isWindow()
    assert panel.follow_button.isVisibleTo(panel)
    panel.close()


# --------------------------------------------------------------------------
# WorkingView
# --------------------------------------------------------------------------

def working(controller: StubController, clock: FakeClock) -> WorkingView:
    view = WorkingView(controller, clock=clock, animated=False)
    view.set_file(NAME)
    return view


def test_a_batch_drips_each_line_only_after_its_frame(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    lines = batch(32)
    for line in lines:
        controller.run_subtitle.emit(NAME, *line)
    settle()                                                 # one event-loop turn: one batch
    assert len(controller.requests) == 1
    assert controller.requests[0][1] == [Line(*line).mid for line in lines]
    assert view.script.count() == 0 and view.script.count_text() == "32 lines"   # counts are the real state
    view.tick()
    assert view.script.count() == 0                          # no frame yet
    for index, line in enumerate(lines):
        clock.advance(view.feed.interval)
        view.tick()
        assert view.script.count() == index                  # line `index` still waits for its frame
        controller.deliver_frame(NAME, Line(*line).mid)
        view.tick()
        assert view.script.count() == index + 1
        assert view.shown_line() == Line(*line)
        assert view.slideshow.caption() == line[2] and view.slideshow.has_picture()
    assert view.script.lines() == [Line(*line) for line in lines]


def test_frames_already_held_count_as_ready(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    line = batch(1)[0]
    controller.frames[_key(NAME, Line(*line).mid)] = np.zeros((72, 128, 3), dtype=np.uint8)
    controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()
    assert view.script.lines() == [Line(*line)]


def test_a_frame_that_never_comes_releases_the_line_after_the_timeout(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    line = batch(1)[0]
    controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()
    assert view.script.count() == 0
    clock.advance(LineFeed.FRAME_TIMEOUT)
    view.tick()
    assert view.script.lines() == [Line(*line)]
    assert view.slideshow.caption() == line[2] and not view.slideshow.has_picture()


def test_the_working_screen_spins_while_a_released_line_waits_for_its_frame(qapp):
    """A line released without its frame keeps its words and says a picture is
    coming. Before this, the stage showed the previous line's picture (or an
    empty gradient) with nothing to say a frame was on its way."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    line = batch(1)[0]
    controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()
    clock.advance(LineFeed.FRAME_TIMEOUT)
    view.tick()

    assert view.script.lines() == [Line(*line)]
    assert not view.slideshow.has_picture()
    assert view.slideshow.waiting(), "the frame is still on its way, so the stage must spin"


def test_a_frame_the_decoder_could_not_read_stops_the_spinner(qapp):
    """The one case a spinner would lie about: the frame is never coming, so
    the stage must stop turning and stay quiet instead."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    line = batch(1)[0]
    controller.unavailable.add(_key(NAME, Line(*line).mid))
    controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()
    clock.advance(LineFeed.FRAME_TIMEOUT)
    view.tick()

    assert view.script.lines() == [Line(*line)]
    assert not view.slideshow.waiting(), "an unreadable frame is not one still coming"


# --------------------------------------------------------------------------
# The empty stage before the first line
# --------------------------------------------------------------------------

def test_the_empty_stage_names_the_work_it_is_waiting_on(qapp):
    """A run reads frames for tens of seconds before its first line exists --
    measured on the 4K reference clip, 22.97 s -- and an empty gradient for
    that long reads as a hang. The stage says what it is doing instead."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.08, phase="Extracting dialogue")
    view = working(controller, FakeClock())
    view._refresh_hud()
    assert not view.slideshow.has_picture()
    assert view.slideshow.status() == STATUS_DIALOGUE


def test_the_empty_stage_follows_the_phase_it_is_in(qapp):
    """The words change with the phase, so a run that moves on from dialogue to
    labels does not keep claiming to look for dialogue."""
    controller = StubController(ready_entry())
    clock = FakeClock()
    view = working(controller, clock)
    controller.snapshot = run_snapshot(progress=0.1, phase="Extracting dialogue")
    view._refresh_hud()
    assert view.slideshow.status() == STATUS_DIALOGUE

    controller.snapshot = run_snapshot(progress=0.55, phase="Extracting labels")
    view._refresh_hud()
    assert view.slideshow.status() == STATUS_LABELS


def test_a_queued_file_says_the_run_is_starting(qapp):
    controller = StubController(ready_entry())
    view = working(controller, FakeClock())
    controller.snapshot = run_snapshot(state=QUEUED)
    view._refresh_hud()
    assert view.slideshow.status() == STATUS_STARTING


def test_the_empty_stage_falls_silent_once_there_is_a_line(qapp):
    """Two voices for one wait would be one too many: once a line is on screen
    the stage either shows its frame or says "Loading frame…", and the phase
    line must get out of the way."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1, phase="Extracting dialogue")
    clock = FakeClock()
    view = working(controller, clock)
    view._refresh_hud()
    assert view.slideshow.status() == STATUS_DIALOGUE

    line = batch(1)[0]
    controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()
    controller.deliver_frame(NAME, Line(*line).mid)
    view.tick()
    assert view.shown_line() == Line(*line)
    assert view.slideshow.status() == "", "a line on screen answers the question itself"


def test_a_paused_run_does_not_claim_to_be_looking(qapp):
    """Paused and stopping are states the HUD names; a second voice on the
    picture saying the run is looking for dialogue would contradict it."""
    controller = StubController(ready_entry())
    view = working(controller, FakeClock())
    row = RunFileRow(NAME, state=RUNNING, phase="Extracting dialogue", progress=0.1, started_at=0.0)
    for snapshot in (RunSnapshot(files=(row,), started_at=0.0, parallel=1, paused=True),
                     RunSnapshot(files=(row,), started_at=0.0, parallel=1, stopping=True),
                     RunSnapshot(files=(row,), started_at=0.0, parallel=1, finished=True)):
        controller.snapshot = snapshot
        view._refresh_hud()
        assert view.slideshow.status() == "", "the HUD already says what this state is"


def test_the_status_line_keeps_the_arc_turning(qapp):
    """A still arc is indistinguishable from a stopped one, so the status state
    must run the spinner even though no frame was asked for yet."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1, phase="Extracting dialogue")
    view = working(controller, FakeClock())
    view.show()
    view._refresh_hud()
    assert view.slideshow.status()
    assert view.slideshow._spinner.running(), "the wait has to look alive"
    view.close()


def test_the_status_line_is_painted_on_the_empty_stage(qapp):
    """Painted, not just stored: the message has to reach the pixels, or the
    user still sees an empty gradient."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1, phase="Extracting dialogue")
    view = working(controller, FakeClock())
    view.resize(900, 520)
    view._refresh_hud()
    silent = view.slideshow.grab().toImage()

    controller.snapshot = run_snapshot(progress=0.55, phase="Extracting labels")
    view._refresh_hud()
    speaking = view.slideshow.grab().toImage()
    assert speaking != silent, "the status line drew nothing"


def test_a_late_frame_replaces_the_spinner_under_the_same_words(qapp):
    """The feed gives up waiting after FRAME_TIMEOUT, so the line is on screen
    with a spinner; when the frame finally lands it must be shown under the
    words already there, not left turning for ever."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    line = batch(1)[0]
    controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()
    clock.advance(LineFeed.FRAME_TIMEOUT)
    view.tick()
    assert view.slideshow.waiting() and not view.slideshow.has_picture()

    controller.deliver_frame(NAME, Line(*line).mid)
    settle()

    assert view.slideshow.has_picture(), "the frame arrived and must be shown"
    assert not view.slideshow.waiting()
    assert view.slideshow.caption() == line[2], "the words do not change under it"


def test_a_line_with_its_frame_never_shows_a_spinner(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    line = batch(1)[0]
    controller.deliver_frame(NAME, Line(*line).mid)
    controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()

    assert view.slideshow.has_picture()
    assert not view.slideshow.waiting()


def test_other_files_lines_are_ignored(qapp):
    controller = StubController(ready_entry())
    view = working(controller, FakeClock())
    controller.run_subtitle.emit("other.mkv", 1.0, 2.0, "x")
    settle()
    assert view.received() == [] and controller.requests == []


def test_the_run_ending_flushes_the_queue(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.5)
    view = working(controller, FakeClock())
    lines = batch(10)
    for line in lines:
        controller.run_subtitle.emit(NAME, *line)
    settle()
    assert view.script.count() == 0
    controller.snapshot = run_snapshot(DONE, 1.0, lines=10, finished=True, finished_at=100.0)
    controller.run_changed.emit()
    settle()
    assert view.script.lines() == [Line(*line) for line in lines]
    assert view.feed.pending == 0


def test_hud_shows_phase_position_eta_and_speed(qapp):
    controller = StubController(ready_entry())
    controller.kept = 1200.0
    controller.speed = 4.0                                   # remembered: 4x, so 300 s for the file
    clock = FakeClock(0.0)
    controller.snapshot = run_snapshot(progress=0.0)
    view = working(controller, clock)
    controller.run_changed.emit()
    settle()
    texts = view.hud_texts()
    assert texts["title"] == TITLE_DIALOGUE
    assert texts["position"] == "0:00 of 20:00"
    assert texts["eta"] == "≈ 5 min"
    assert texts["speed"] == "4.0× real time"
    clock.advance(30.0)
    controller.snapshot = run_snapshot(progress=0.5)
    controller.run_changed.emit()
    settle()
    texts = view.hud_texts()
    assert texts["position"] == "10:00 of 20:00"
    assert texts["eta"] == "≈ 30 s"                          # 50 % in 30 s: measured only past 5 %
    assert texts["speed"] == "20.0× real time"
    controller.snapshot = run_snapshot(progress=0.1, phase="Extracting labels")
    controller.run_changed.emit()
    settle()
    assert view.hud_texts()["title"] == TITLE_LABELS


@pytest.mark.parametrize("dialogue, labels, phase, title, step", [
    (True, True, "Extracting dialogue", "Dialogue", "Step 1 of 2"),
    (True, True, "Extracting labels", "Labels", "Step 2 of 2"),
    (True, False, "Extracting dialogue", "Dialogue", ""),
    (False, True, "Extracting labels", "Labels", ""),
])
def test_hud_names_the_phase_so_a_restarting_bar_reads_as_the_next_step(qapp, dialogue, labels, phase, title,
                                                                       step):
    """videocr counts each phase from 0 to 100 %: the bar going back to
    zero must say it is the labels now, not that the dialogue was lost."""
    controller = StubController(ready_entry(), FolderSettings(dialogue_enabled=dialogue, labels_enabled=labels))
    controller.snapshot = run_snapshot(progress=0.3, phase=phase)
    view = working(controller, FakeClock())
    controller.run_changed.emit()
    settle()
    assert (view.hud_texts()["title"], view.hud_texts()["step"]) == (title, step)


def test_the_hud_sits_under_the_picture_never_over_it(qapp):
    """The burned-in line is what the user watches being read: the HUD and
    the recognised caption are laid out under the frame, not painted on it."""
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.3)
    view = working(controller, FakeClock())
    view.resize(1400, 800)
    view.show()
    settle()
    slideshow, hud = view.slideshow, view.hud
    assert hud.geometry().top() >= slideshow.geometry().bottom()
    picture, band = slideshow.picture_rect(), slideshow.caption_rect()
    assert band.top() >= picture.bottom() and band.height() > 0
    view.hide()


def test_the_push_in_grows_from_the_frames_bottom_edge(qapp):
    """Zooming in from the bottom keeps the burned-in subtitles where they
    are; only the top and the sides drift out of view."""
    from PySide6.QtCore import QRectF, QSize
    target = QRectF(0, 0, 1600, 900)
    still, pushed = pushed_rect(QSize(1920, 1080), target, 1.0), pushed_rect(QSize(1920, 1080), target, 1.06)
    assert pushed.bottom() == pytest.approx(still.bottom()) == pytest.approx(target.bottom())
    assert pushed.center().x() == pytest.approx(still.center().x())
    assert pushed.height() == pytest.approx(still.height() * 1.06)
    tall = QRectF(0, 0, 1600, 1200)                      # letterboxed: the whole frame is shown, never cropped
    assert pushed_rect(QSize(1920, 1080), tall, 1.0).width() == pytest.approx(1600)


def test_hud_ticks_every_reported_line_at_once(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.2)
    view = working(controller, FakeClock())
    controller.run_subtitle.emit(NAME, 710.0, 712.0, "a")
    settle()
    assert view.hud.ticks == [pytest.approx(710.0 / 1420.0)]


def test_clicking_a_line_holds_its_frame_until_following_resumes(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(progress=0.1)
    clock = FakeClock()
    view = working(controller, clock)
    lines = batch(3)
    for line in lines:
        controller.frames[_key(NAME, Line(*line).mid)] = np.zeros((72, 128, 3), dtype=np.uint8)
        controller.run_subtitle.emit(NAME, *line)
    settle()
    view.tick()
    assert view.shown_line() == Line(*lines[0])
    view.script.click_row(0)
    clock.advance(view.feed.interval)
    view.tick()
    assert view.script.count() == 2
    assert view.shown_line() == Line(*lines[0])              # held
    view.script.follow_button.click()
    clock.advance(view.feed.interval)
    view.tick()
    assert view.shown_line() == Line(*lines[2])


def test_reset_takes_lines_the_run_reported_before_the_view_came_up(qapp):
    controller = StubController(ready_entry())
    controller.subtitles = batch(3)
    view = working(controller, FakeClock())
    assert view.script.count() == 3
    controller.subtitles = []
    view.reset()
    assert view.script.count() == 0 and view.received() == []


# --------------------------------------------------------------------------
# DoneView
# --------------------------------------------------------------------------

def done_view(controller: StubController, opened: list) -> DoneView:
    """A DoneView whose "open in folder" records the path it was asked to
    open. `QUrl.toLocalFile()` spells a Windows path with forward slashes,
    which is Qt's spelling of the same path, not the app's; normpath puts it
    back in the form the assertions compare against."""
    view = DoneView(controller, open_url=lambda url: opened.append(os.path.normpath(url.toLocalFile())),
                    animated=False)
    view.set_file(NAME)
    return view


def test_done_loads_the_written_output(qapp):
    controller = StubController(ready_entry())
    controller.output = batch(3)
    controller.done = {NAME}
    controller.snapshot = run_snapshot(DONE, 1.0, lines=3, finished=True, started_at=10.0, finished_at=382.0)
    opened = []
    view = done_view(controller, opened)
    assert view.outcome() == OUTCOME_DONE
    assert view.title.text() == "Subtitles unburned"
    assert "3 lines in 6 min 12 s | saved as" in view.summary.text()
    assert "zh/EP06.zh.ass" in view.summary.text()
    assert view.script.lines() == [Line(*line) for line in batch(3)]
    assert view.retry_button.isHidden()


def test_done_show_in_folder_opens_the_outputs_folder_or_the_videos_until_it_exists(qapp, tmp_path):
    controller = StubController(ready_entry())
    controller.done = {NAME}
    controller.snapshot = run_snapshot(DONE, 1.0, lines=3, finished=True, started_at=10.0, finished_at=382.0)
    controller.output_path = lambda name: str(tmp_path / "zh" / f"{Path(name).stem}.zh.ass")
    opened = []
    view = done_view(controller, opened)
    view.folder_button.click()                                    # no run made zh/ yet
    (tmp_path / "zh").mkdir()
    view.folder_button.click()
    assert opened == [str(tmp_path), str(tmp_path / "zh")]


def test_done_clicking_a_line_shows_its_frame(qapp):
    controller = StubController(ready_entry())
    controller.output = batch(3)
    controller.done = {NAME}
    view = done_view(controller, [])
    view.script.click_row(1)
    mid = Line(*batch(3)[1]).mid
    assert controller.requested_times() == [mid]
    assert view.preview_line() == Line(*batch(3)[1]) and not view.preview.has_image()
    controller.deliver_frame(NAME, mid)
    assert view.preview.has_image()


def test_done_without_a_run_this_session_counts_the_file(qapp):
    controller = StubController(ready_entry())
    controller.output = batch(5)
    controller.done = {NAME}
    view = done_view(controller, [])
    assert view.summary.text().startswith("5 lines | saved as")


def test_done_signals(qapp):
    controller = StubController(ready_entry())
    view = done_view(controller, [])
    seen = []
    view.open_another_requested.connect(lambda: seen.append("another"))
    view.review_requested.connect(lambda: seen.append("review"))
    view.another_button.click()
    view.review_link.click()
    assert seen == ["another", "review"]


@pytest.mark.parametrize("state, outcome, title", [
    (FAILED, OUTCOME_FAILED, "OCR failed"),
    (CANCELLED, OUTCOME_STOPPED, "OCR stopped"),
])
def test_a_failed_or_stopped_run_offers_try_again(qapp, state, outcome, title):
    controller = StubController(ready_entry())
    controller.done = {NAME}                                 # an earlier output is still there
    controller.snapshot = run_snapshot(state, 0.4, finished=True, error="boom" if state == FAILED else "",
                                       finished_at=50.0)
    view = done_view(controller, [])
    assert view.outcome() == outcome and view.title.text() == title
    assert view.summary.text() == ("boom" if state == FAILED else "The run was stopped before it finished.")
    assert view.detail.text() == "The earlier zh/EP06.zh.ass is unchanged."
    assert not view.retry_button.isHidden()
    retries = []
    view.retry_requested.connect(lambda: retries.append(True))
    view.retry_button.click()
    assert retries == [True]


# --------------------------------------------------------------------------
# The outcome mark above the headline
# --------------------------------------------------------------------------
# The three outcomes draw their mark in the same slot, so the marks have to
# read as one family. The stopped one did not: it was a SOLID "■" in DIM,
# which at 34 px is a filled grey block -- it read as a missing-image
# placeholder rather than as "stopped". These tests pin the properties that
# made the difference rather than the literal glyph, so a different hollow
# mark would pass and a filled one would not.

def _mark_ink(view) -> tuple[int, int, int]:
    """(ink pixels, bounding width, bounding height) of the drawn mark.

    Drawn in white on black: only the SHAPE is being measured, and the colour
    is a separate assertion. The pen is set here rather than read off the
    label because `refresh()` writes the colour straight into a stylesheet,
    so the `tone_color` property still holds the value the label was built
    with -- reading it would silently measure the wrong colour.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QImage, QPainter
    cell = QImage(120, 120, QImage.Format.Format_RGB32)
    cell.fill(QColor("#000000"))
    painter = QPainter(cell)
    painter.setFont(view.icon.font())
    painter.setPen(QColor("#ffffff"))
    painter.drawText(cell.rect(), int(Qt.AlignmentFlag.AlignCenter), view.icon.text())
    painter.end()
    ink, xs, ys = 0, [], []
    for y in range(cell.height()):
        for x in range(cell.width()):
            pixel = cell.pixelColor(x, y)
            if pixel.red() + pixel.green() + pixel.blue() == 0:
                continue
            ink += 1
            xs.append(x)
            ys.append(y)
    if not xs:
        return 0, 0, 0
    return ink, max(xs) - min(xs) + 1, max(ys) - min(ys) + 1


def _stopped_view(qapp):
    controller = StubController(ready_entry())
    controller.snapshot = run_snapshot(CANCELLED, 0.4, finished=True, finished_at=50.0)
    return done_view(controller, [])


def test_a_stopped_run_draws_a_hollow_mark_not_a_filled_block(qapp):
    """A solid block is what read as a broken image; the mark is an outline."""
    view = _stopped_view(qapp)
    assert view.icon.text() == STOPPED_MARK
    ink, width, height = _mark_ink(view)
    assert ink > 0 and width > 0 and height > 0
    assert ink / (width * height) < 0.6, (
        f"the stopped mark fills {100 * ink / (width * height):.0f}% of its box, so it reads as "
        "a solid block rather than as an outline like the check and the bang")


def test_the_three_outcome_marks_carry_similar_visual_weight(qapp):
    """Same slot, same size: no one mark may shout louder than the others."""
    weights = {}
    for state, label in ((None, "done"), (FAILED, "failed"), (CANCELLED, "stopped")):
        controller = StubController(ready_entry())
        controller.done = {NAME}
        controller.snapshot = run_snapshot(state, 0.4, finished=True,
                                           error="boom" if state == FAILED else "",
                                           finished_at=50.0) if state else None
        view = done_view(controller, [])
        if state is None:
            view._outcome = OUTCOME_DONE
            view.refresh()
        ink, width, height = _mark_ink(view)
        weights[label] = ink / max(1, width * height)
    assert max(weights.values()) - min(weights.values()) < 0.45, (
        f"one mark is much heavier than the others: {weights}")


def test_a_stopped_run_does_not_borrow_the_error_colour(qapp):
    """Stopped is not failed: it must not wear the red the failure does."""
    failed = StubController(ready_entry())
    failed.done = {NAME}
    failed.snapshot = run_snapshot(FAILED, 0.4, finished=True, error="boom", finished_at=50.0)
    failed_view = done_view(failed, [])
    stopped_view = _stopped_view(qapp)
    assert STOPPED_MARK_COLOUR != tokens.BAD
    assert STOPPED_MARK_COLOUR == tokens.WARN
    assert failed_view.icon.text() == "!"
    assert stopped_view.icon.text() == STOPPED_MARK
