"""The update check: one redirect, one comparison, one offer in Settings.

Three things are pinned here, in the order they happen:

- The comparison. `version_key` / `is_newer` decide whether a tag is a later
  release than `app.version.__version__`, and the cases that used to be the
  bug in hand-rolled version comparisons are named one per test: `3.0.2-rc1`
  is older than `3.0.2`, `3.1` and `3.1.0` are the same release, and a tag
  nobody can parse is not evidence of anything.
- The request. GitHub answers `releases/latest` with a 302 whose `Location`
  is either `.../releases/tag/vX.Y.Z` (there is a release) or `.../releases`
  (there is none). Both answers are tested against recorded `Location`
  strings, plus the failures that must stay silent: a timeout, a 403, a
  portal that answers 200 with no redirect.
- The offer. `UpdateChecker` reports on a daemon thread and `MainWindow`
  marks the settings button and fills the OCR Manager row in Settings.  A
  self-updatable bundle offers the in-app download; other builds offer the
  release page.  The start screen carries no update button.
  The window is driven with an injected checker, so no test here touches the
  network -- `tests/ui/conftest.py` turns the real one off for the whole
  suite through `$OCR_MANAGER_UPDATE_CHECK=0`, and one test below asserts
  that switch is honoured, because a suite that silently started making
  requests would still be green.

`QApplication.processEvents()`, not `QTest.qWait`: a raising slot must go
through the window's excepthook (see app/__main__.py's docstring), and a
background thread's signal is delivered by the event loop, not by a wait.
"""
from __future__ import annotations

import os
import threading
import time
import urllib.error
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtWidgets import QApplication

from app import updates
from app.main_window import UPDATE_DELAY_MS, MainWindow
from app.updates import (
    SelfUpdateTask,
    Update,
    UpdateChecker,
    check_for_update,
    is_newer,
    release_from_location,
    version_key,
)
from app.version import __version__
from app.views import app_update_row as row_module
from app.views.app_update_row import (
    AVAILABLE_TEXT,
    BUTTON_RELEASE,
    BUTTON_RESTART,
    BUTTON_RETRY,
    BUTTON_UPDATE,
    FAILED_TEXT,
    PREPARING_TEXT,
    READY_TEXT,
    RELEASE_ONLY_TEXT,
    AppUpdateRow,
)

RELEASE = "https://github.com/FlamingWater35/ocr-manager-directml/releases/tag/v99.0.0"


# --------------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("3.0.2", ((3, 0, 2), 1)),
    ("v3.0.2", ((3, 0, 2), 1)),
    ("V3.0.2", ((3, 0, 2), 1)),
    (" 3.0.2 ", ((3, 0, 2), 1)),
    ("3.0.2-rc1", ((3, 0, 2), 0)),
    ("3.0.2-beta.2", ((3, 0, 2), 0)),
    ("3.0.2+build7", ((3, 0, 2), 1)),        # build metadata does not lower the rank
    ("3.1", ((3, 1), 1)),
    ("nightly", None),
    ("", None),
    (None, None),
])
def test_version_key_reads_a_tag(text, expected):
    assert version_key(text) == expected


@pytest.mark.parametrize("candidate, current, newer", [
    ("v3.0.2", "3.0.1", True),
    ("3.0.2", "3.0.1", True),
    ("v3.1.0", "3.0.9", True),
    ("v4.0.0", "3.99.99", True),
    ("v3.0.1", "3.0.1", False),
    ("v3.0.0", "3.0.1", False),
    ("v2.9.9", "3.0.1", False),
    ("3.1", "3.1.0", False),                 # the same release, written shorter
    ("3.1.0", "3.1", False),
    ("v3.0.2-rc1", "3.0.1", True),           # a pre-release of a later version is still later
    ("v3.0.2-rc1", "3.0.2", False),          # ... but not later than the final release it precedes
    ("v3.0.2", "3.0.2-rc1", True),
    ("nightly", "3.0.1", False),             # unparsable: not evidence of an update
    ("v3.0.2", "nightly", False),
])
def test_is_newer(candidate, current, newer):
    assert is_newer(candidate, current) is newer


def test_the_comparison_never_nags_about_the_running_build():
    """The one case that would be visible to every user of a current build."""
    assert is_newer(f"v{__version__}", __version__) is False


# --------------------------------------------------------------------------
# The request
# --------------------------------------------------------------------------

@pytest.mark.parametrize("location, expected", [
    (f"https://github.com/x/y/releases/tag/v3.0.2", ("v3.0.2", "https://github.com/x/y/releases/tag/v3.0.2")),
    (f"https://github.com/x/y/releases/tag/3.0.2?expanded=true",
     ("3.0.2", "https://github.com/x/y/releases/tag/3.0.2")),
    ("https://github.com/x/y/releases", None),           # no release at all: nothing to compare
    ("https://github.com/x/y/releases/latest", None),
    ("https://example.test/releases/tag/v3.0.2", None),  # not a GitHub URL: not our answer
    ("https://github.com/x/y/releases/tag/", None),
    ("https://github.com/x/y/releases/tag/v3/extra", None),
    ("", None),
    (None, None),
])
def test_release_from_location(location, expected):
    assert release_from_location(location) == expected


def test_check_for_update_reports_a_newer_release_and_its_page():
    seen = []

    def fetch(timeout):
        seen.append(timeout)
        return "https://github.com/x/y/releases/tag/v99.0.0"

    update = check_for_update("3.0.1", timeout=1.5, fetch=fetch)
    assert update == Update(version="99.0.0", tag="v99.0.0",
                            url="https://github.com/x/y/releases/tag/v99.0.0")
    assert seen == [1.5]


@pytest.mark.parametrize("location", [
    None,                                                # offline / timeout
    "https://github.com/x/y/releases",                    # no release yet
    "https://github.com/x/y/releases/tag/v3.0.1",          # this very build
    "https://github.com/x/y/releases/tag/v3.0.0",          # older
    "https://github.com/x/y/releases/tag/nightly",         # unparsable
])
def test_check_for_update_is_silent_when_there_is_nothing_to_offer(location):
    assert check_for_update("3.0.1", fetch=lambda timeout: location) is None


def test_latest_location_reads_the_redirect_without_following_it(monkeypatch):
    """A 302 is the answer, not a step: following it would download the
    release page. `_NoRedirect` turns it into an HTTPError, which is what
    this test asserts the code reads the Location from."""
    class Response:
        status = 200
        headers: dict = {}

        def close(self):
            pass

    class Opener:
        def __init__(self, result):
            self.result = result
            self.request = None

        def open(self, request, timeout=None):
            self.request = request
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    captured = {}

    def install(result):
        opener = Opener(result)
        captured["opener"] = opener
        monkeypatch.setattr(updates.urllib.request, "build_opener", lambda *handlers: opener)
        return opener

    redirect = urllib.error.HTTPError(updates.RELEASES_LATEST, 302, "Found",
                                      {"Location": RELEASE}, None)
    opener = install(redirect)
    assert updates.latest_location(timeout=2.0) == RELEASE
    assert opener.request.full_url == updates.RELEASES_LATEST
    assert opener.request.get_header("User-agent") == updates.USER_AGENT

    # A 200 with no redirect (a proxy or a portal): no answer, not an error.
    install(Response())
    assert updates.latest_location() is None

    # 403 from a rate limiter, and an offline socket: both are "no answer".
    for failure in (urllib.error.HTTPError(updates.RELEASES_LATEST, 403, "Forbidden", {}, None),
                    urllib.error.URLError("no route to host"),
                    TimeoutError("timed out")):
        install(failure)
        assert updates.latest_location() is None


def test_the_check_is_on_unless_the_switch_turns_it_off():
    assert updates.update_check_enabled({}) is True
    assert updates.update_check_enabled({"OCR_MANAGER_UPDATE_CHECK": ""}) is True
    assert updates.update_check_enabled({"OCR_MANAGER_UPDATE_CHECK": "1"}) is True
    for off in ("0", "false", "no", "off", " FALSE "):
        assert updates.update_check_enabled({"OCR_MANAGER_UPDATE_CHECK": off}) is False


# --------------------------------------------------------------------------
# The checker (thread -> signal)
# --------------------------------------------------------------------------

def _pump_until(predicate, timeout_ms=5000):
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    QApplication.processEvents()
    return predicate()


def test_the_checker_reports_off_the_gui_thread_and_finishes_once(qapp):
    threads, available, finished = [], [], []
    started = threading.Event()

    def check():
        started.set()
        threads.append(threading.current_thread().name)
        return Update(version="99.0.0", tag="v99.0.0", url=RELEASE)

    checker = UpdateChecker(check=check, enabled=True)
    checker.available.connect(lambda version, url: available.append((version, url)))
    checker.finished.connect(lambda: finished.append(threading.current_thread().name))
    checker.start()
    assert checker.started()
    assert _pump_until(lambda: finished)
    assert started.is_set()
    assert threads == ["update-check"]                    # the request ran off the GUI thread
    assert available == [("99.0.0", RELEASE)]
    assert finished == [threading.current_thread().name]  # ... and the answer arrives on it
    assert checker.wait(1.0)


def test_the_checker_asks_once_and_says_nothing_when_up_to_date(qapp):
    calls, available, finished = [], [], []

    def check():
        calls.append(1)
        return None

    checker = UpdateChecker(check=check, enabled=True)
    checker.available.connect(lambda *args: available.append(args))
    checker.finished.connect(lambda: finished.append(1))
    checker.start()
    checker.start()                                       # one launch, one request
    assert _pump_until(lambda: finished)
    assert calls == [1] and available == [] and len(finished) == 1


def test_a_raising_check_is_logged_not_raised(qapp, caplog):
    finished = []

    def check():
        raise RuntimeError("the network stack exploded")

    checker = UpdateChecker(check=check, enabled=True)
    checker.finished.connect(lambda: finished.append(1))
    with caplog.at_level("DEBUG", logger="app.updates"):
        checker.start()
        assert _pump_until(lambda: finished)
    assert "update check failed" in caplog.text


def test_a_disabled_checker_never_starts_a_thread():
    checker = UpdateChecker(enabled=False)
    checker.start()
    assert not checker.started()
    assert checker.wait(0.1)                              # nothing to join


def test_self_update_task_stages_off_the_gui_thread_and_reports_progress(qapp):
    worker_threads, events, finished = [], [], []
    package = SimpleNamespace(version="99.0.0", stage_dir="staged")

    def fake_stage(target, version, tag, repository, *, progress=None, phase=None):
        worker_threads.append(threading.current_thread().name)
        assert (target, version, tag) == ("bundle", "99.0.0", "v99.0.0")
        progress(25, 100)
        phase("extracting")
        return package

    task = SelfUpdateTask("99.0.0", "v99.0.0", "bundle", stage=fake_stage)
    task.progress.connect(lambda done, total: events.append(("progress", done, total, threading.current_thread().name)))
    task.phase.connect(lambda phase: events.append(("phase", phase, threading.current_thread().name)))
    task.ready.connect(lambda got: events.append(("ready", got, threading.current_thread().name)))
    task.finished.connect(lambda: finished.append(threading.current_thread().name))
    task.start()
    assert _pump_until(lambda: finished)
    assert worker_threads == ["update-download"]
    assert events[0][0:3] == ("progress", 25, 100)
    assert events[1] == ("phase", "extracting", threading.current_thread().name)
    assert events[2][0] == "ready" and events[2][1] is package
    assert all(event[-1] == threading.current_thread().name for event in events)
    assert finished == [threading.current_thread().name]
    assert task.wait(1.0)


def test_the_suite_turns_the_real_check_off(qapp, monkeypatch):
    """conftest.py's `_no_update_requests` fixture, verified rather than
    trusted: a window built by a test must not schedule a request."""
    window = MainWindow()
    try:
        assert window.update_checker.enabled() is False
        assert window._update_timer is None
        assert not window.topbar.update_indicator_visible()
        assert window.folder_settings.app_update_row.state() == "idle"
    finally:
        window._closing = True
        window.close()


# --------------------------------------------------------------------------
# The offer in Settings (and only an indicator in the top bar)
# --------------------------------------------------------------------------

@pytest.fixture
def controller(qapp, fake_runner):
    """A real controller over the fake runner, as in test_main_window.py."""
    from app.controller import ProjectController

    made = ProjectController(fake_runner, save_debounce_ms=10)
    yield made
    made.shutdown(timeout=0.5)


@pytest.fixture
def make_window(controller):
    """`MainWindow(controller)`, at the size the app opens at."""
    windows = []

    def make(**kwargs) -> MainWindow:
        window = MainWindow(controller, **kwargs)
        window.resize(1440, 900)
        windows.append(window)
        return window

    yield make
    for window in windows:
        window._closing = True
        window.close()
        window.deleteLater()


@pytest.fixture
def opening():
    """The URLs a window opened, instead of a browser."""
    opened = []

    def open_url(url: QUrl):
        opened.append(url.toString())
        return True

    return opened, open_url


class _FakeTask(QObject):
    progress = Signal(int, int)
    phase = Signal(str)
    ready = Signal(object)
    failed = Signal(str)

    made = []

    def __init__(self, version, tag, target):
        super().__init__()
        self.version, self.tag, self.target = version, tag, target
        self.started = False
        _FakeTask.made.append(self)

    def start(self):
        self.started = True

    def wait(self, timeout=None):
        return False


@pytest.fixture
def update_row(qapp):
    row = AppUpdateRow()
    yield row
    row.deleteLater()


def test_the_row_offers_update_for_a_bundle_and_release_page_otherwise(update_row, tmp_path):
    target = tmp_path / "bundle"
    target.mkdir()
    update_row.offer("99.0.0", RELEASE, str(target))
    assert update_row.state() == "available"
    assert update_row.note_text() == AVAILABLE_TEXT.format(version=__version__, new="99.0.0")
    assert update_row.button_visible()
    assert update_row.button_text() == BUTTON_UPDATE.format(new="99.0.0")
    assert not update_row.progress_visible()

    opened = []
    update_row.release_requested.connect(opened.append)
    update_row.offer("99.0.0", RELEASE, None)
    assert update_row.state() == "unsupported"
    assert update_row.note_text() == RELEASE_ONLY_TEXT.format(new="99.0.0")
    assert update_row.button_text() == BUTTON_RELEASE
    update_row.button.click()
    assert opened == [RELEASE]


def test_update_button_shows_a_real_progress_bar_and_then_asks_to_restart(
        update_row, monkeypatch, tmp_path):
    _FakeTask.made = []
    monkeypatch.setattr(row_module, "SelfUpdateTask", _FakeTask)
    target = tmp_path / "bundle"
    target.mkdir()
    update_row.offer("99.0.0", RELEASE, str(target))
    update_row.button.click()
    assert len(_FakeTask.made) == 1
    task = _FakeTask.made[0]
    assert task.started and (task.version, task.tag, task.target) == ("99.0.0", "v99.0.0", str(target))
    assert update_row.state() == "downloading"
    assert update_row.progress_visible() and update_row.progress_value() == 0.0
    assert "Downloading OCR Manager 99.0.0" in update_row.note_text()
    assert not update_row.button_visible()

    update_row._on_progress(50, 200)
    assert update_row.progress_value() == pytest.approx(0.25)
    assert update_row.note_text().endswith("25%")
    update_row._on_phase("extracting")
    assert update_row.state() == "extracting"
    assert update_row.progress_value() == 1.0
    assert update_row.note_text() == PREPARING_TEXT.format(new="99.0.0")

    ready, restarts = [], []
    update_row.ready.connect(ready.append)
    update_row.restart_requested.connect(restarts.append)
    package = SimpleNamespace(version="99.0.0")
    update_row._on_ready(package)
    assert update_row.state() == "ready" and update_row.package() is package
    assert update_row.note_text() == READY_TEXT.format(new="99.0.0")
    assert update_row.button_text() == BUTTON_RESTART and update_row.button_visible()
    assert not update_row.progress_visible()
    assert ready == [package]
    update_row.button.click()
    assert restarts == [package]


def test_a_failed_download_offers_a_retry_with_the_reason(update_row, monkeypatch, tmp_path):
    _FakeTask.made = []
    monkeypatch.setattr(row_module, "SelfUpdateTask", _FakeTask)
    target = tmp_path / "bundle"
    target.mkdir()
    update_row.offer("99.0.0", RELEASE, str(target))
    update_row.button.click()
    update_row._on_failed("could not download the update")
    assert update_row.state() == "failed"
    assert update_row.note_text() == FAILED_TEXT.format(reason="could not download the update")
    assert update_row.button_text() == BUTTON_RETRY
    assert update_row.button_visible() and not update_row.progress_visible()
    update_row.button.click()
    assert len(_FakeTask.made) == 2


def test_an_available_update_marks_settings_and_not_the_start_view(
        make_window, tmp_project, monkeypatch, tmp_path, opening):
    opened, open_url = opening
    target = tmp_path / "bundle"
    target.mkdir()
    monkeypatch.setattr(updates, "self_update_target", lambda env=None: (str(target), ""))
    checker = UpdateChecker(check=lambda: Update("99.0.0", "v99.0.0", RELEASE), enabled=True)
    window = make_window(update_checker=checker, open_url=open_url)
    window.show()
    QApplication.processEvents()
    assert window.topbar.settings_button.isHidden()
    assert not window.topbar.settings_button.isVisible()
    assert not window.topbar.settings_indicator.isVisible()

    checker.start()
    row = window.folder_settings.app_update_row
    assert _pump_until(lambda: row.state() == "available")
    assert window.topbar.update_indicator_visible()
    assert not window.topbar.settings_indicator.isVisible()       # its parent settings button is hidden
    assert not window.topbar.settings_button.isVisible()          # the start view shows no offer
    assert "99.0.0" in window.topbar.settings_button.toolTip()
    assert row.button_text() == BUTTON_UPDATE.format(new="99.0.0")

    window.open_folder(str(tmp_project(fixture="slay")))
    QApplication.processEvents()
    assert not window.topbar.settings_button.isHidden()
    window.topbar.settings_button.click()
    QApplication.processEvents()
    assert window.folder_settings.isVisible()
    assert window.topbar.settings_indicator.isVisible()
    assert row.button_visible()


def test_a_build_without_self_update_opens_the_release_page_from_settings(
        make_window, monkeypatch, opening):
    opened, open_url = opening
    monkeypatch.setattr(updates, "self_update_target", lambda env=None: (None, "source build"))
    checker = UpdateChecker(check=lambda: Update("99.0.0", "v99.0.0", RELEASE), enabled=True)
    window = make_window(update_checker=checker, open_url=open_url)
    window.show()
    checker.start()
    row = window.folder_settings.app_update_row
    assert _pump_until(lambda: row.state() == "unsupported")
    assert row.button_text() == BUTTON_RELEASE
    assert window.topbar.update_indicator_visible()
    row.button.click()
    assert opened == [RELEASE]


def test_restart_confirmation_launches_the_helper_only_after_yes(
        make_window, monkeypatch, tmp_path, opening):
    opened, open_url = opening
    launches = []

    def fake_launch(package, pid):
        launches.append((package, pid))
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(updates, "launch_update_helper", fake_launch)
    window = make_window(open_url=open_url)
    window.show()
    QApplication.processEvents()
    asked = []
    window._confirm_update_restart = lambda version: asked.append(version) or False
    row = window.folder_settings.app_update_row
    target = tmp_path / "bundle"
    target.mkdir()
    row.offer("99.0.0", RELEASE, str(target))
    package = SimpleNamespace(version="99.0.0")
    row._on_ready(package)
    assert asked == ["99.0.0"]
    assert launches == []
    assert not window._closing and window.isVisible()
    assert row.state() == "ready" and row.button_text() == BUTTON_RESTART

    window._confirm_update_restart = lambda version: asked.append(version) or True
    row.button.click()
    assert asked == ["99.0.0", "99.0.0"]
    assert launches == [(package, os.getpid())]
    assert window._closing
    assert not window.isVisible()


def test_helper_launch_failure_keeps_the_window_open_and_reports_it(
        make_window, monkeypatch, tmp_path, opening):
    opened, open_url = opening

    def fail_launch(package, pid):
        raise OSError("access denied")

    monkeypatch.setattr(updates, "launch_update_helper", fail_launch)
    window = make_window(open_url=open_url)
    window.show()
    QApplication.processEvents()
    window._confirm_update_restart = lambda version: True
    row = window.folder_settings.app_update_row
    target = tmp_path / "bundle"
    target.mkdir()
    row.offer("99.0.0", RELEASE, str(target))
    row._on_ready(SimpleNamespace(version="99.0.0"))
    assert window.isVisible() and not window._closing
    assert window._pending_update is None
    assert window.error_banner.title() == "Could not start the update"
    assert "access denied" in window.error_banner.text()
    assert row.state() == "ready"                         # retry after the banner is dismissed


def test_the_window_checks_for_updates_after_its_delay(make_window, opening):
    """The schedule, end to end: the timer is armed for UPDATE_DELAY_MS and
    firing it runs the checker. Injected checker and an explicit delay, so
    the assertion does not depend on a wall clock."""
    opened, open_url = opening
    checker = UpdateChecker(check=lambda: Update("99.0.0", "v99.0.0", RELEASE), enabled=True)
    window = make_window(update_checker=checker, open_url=open_url)
    window._check_for_updates(delay_ms=0)
    assert window._update_timer is not None and window._update_timer.isActive()
    assert not checker.started()                           # not before the delay is up
    assert _pump_until(checker.started)
    assert _pump_until(window.topbar.update_indicator_visible)
    assert not window.topbar.settings_button.isVisible()    # still the start view
    assert window.folder_settings.app_update_row.state() == "unsupported"


def test_the_default_delay_is_the_promised_two_and_a_half_seconds():
    """The brief's "2-3 seconds after the app opens", as one number a later
    edit cannot quietly move out of that window."""
    assert 2000 <= UPDATE_DELAY_MS <= 3000


def test_a_window_that_closes_before_its_check_takes_the_timer_with_it(make_window, opening):
    """Closing in the first seconds is normal (a mis-double-click). The
    pending timer is the window's own child, so it goes with it rather than
    firing into a checker whose window is gone."""
    opened, open_url = opening
    checker = UpdateChecker(check=lambda: Update("99.0.0", "v99.0.0", RELEASE), enabled=True)
    window = make_window(update_checker=checker, open_url=open_url)
    window._check_for_updates(delay_ms=0)
    timer = window._update_timer
    window._closing = True
    window.close()
    assert timer.parent() is window
    assert not timer.isActive()
