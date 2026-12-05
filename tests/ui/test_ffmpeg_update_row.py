"""The ffmpeg row of Folder settings: what it says, and when it offers a button.

What is pinned here, and why each one matters
    * A check that finds a newer build offers ONE button naming it, and the
      line names what is installed now. The user must be able to tell "this is
      what I have" from "this is what I could have" without reading a log.
    * A check that finds nothing newer offers NO button at all. A disabled
      button would ask the user to wonder why it cannot be pressed.
    * A check that could not run says so in its own words and still names the
      installed version -- "up to date" is a fact, "could not check" is not,
      and the row must never present the second as the first.
    * The install path is not exercised against the network here: it is
      stubbed at the row's own seam (`_on_progress`/`_on_installed`/
      `_on_failed` are the slots the worker emits into), because the real one
      downloads 178 MB and replaces the ffmpeg this checkout is using.

The thread
    `FfmpegRow.check()` starts a real `QThread`; `OCR_MANAGER_UPDATE_CHECK=0`
    (set for the whole suite by tests/ui/conftest.py) makes `check()` a no-op,
    so these tests drive the slots directly. That is deliberate: the states the
    row can be in are the contract, and a test that waited on a real request
    would be testing GitHub.
"""
from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from app.ffmpeg_update import UpdateState
from app.views import ffmpeg_update_row as row_module
from app.views.ffmpeg_update_row import (
    AVAILABLE_TEXT,
    CHECKING_TEXT,
    CURRENT_TEXT,
    DONE_TEXT,
    DOWNLOADING_TEXT,
    FAILED_TEXT,
    UNAVAILABLE_TEXT,
    FfmpegRow,
)
from core.ffmpeg_update import InstalledBuild, ToolRelease


def settle() -> None:
    QApplication.processEvents()


def installed(version: str = "8.1.2", stamp: str = "20260831") -> InstalledBuild:
    return InstalledBuild(version=version, series=(8, 1), stamp=stamp, path="bin/ffmpeg.exe")


def release(label: str = "9.1-20261205") -> ToolRelease:
    return ToolRelease(series=(9, 1), label=label, asset_name=f"ffmpeg-{label}-win64-lgpl.zip",
                       url="https://example.invalid/a.zip", size=178_511_217,
                       sha256="9c" * 32, published="2026-12-05T13:49:52Z")


@pytest.fixture
def row(qapp):
    made = FfmpegRow(autocheck=False)
    made.show()
    settle()
    yield made
    made.shutdown()
    made.close()
    made.deleteLater()
    settle()


# --------------------------------------------------------------------------
# What it says
# --------------------------------------------------------------------------

def test_an_available_update_names_both_versions_and_offers_one_button(row):
    row._on_checked(UpdateState(installed=installed(), release=release()))
    settle()
    assert row.note_text() == AVAILABLE_TEXT.format(version="8.1.2-20260831", new="9.1-20261205")
    assert row.button_visible()
    assert row.button_text() == "Update to 9.1-20261205"
    assert row.button.isEnabled()


def test_up_to_date_says_so_and_offers_no_button(row):
    """No button at all, not a disabled one: there is nothing to do, and a
    greyed control only asks the user why it is greyed."""
    row._on_checked(UpdateState(installed=installed()))
    settle()
    assert row.note_text() == CURRENT_TEXT.format(version="8.1.2-20260831")
    assert not row.button_visible()


def test_a_failed_check_never_claims_the_build_is_current(row):
    """The distinction the whole row is built around: "could not check" must
    not be shown as "up to date", or the user trusts a fact nobody verified."""
    row._on_checked(UpdateState(installed=installed(), error="HTTP 403 rate limit exceeded"))
    settle()
    assert row.note_text() == UNAVAILABLE_TEXT.format(version="8.1.2-20260831")
    assert row.note_text() != CURRENT_TEXT.format(version="8.1.2-20260831")
    assert "rate limit" not in row.note_text()      # the reason is in the log, not the row
    assert not row.button_visible()


def test_a_build_without_a_stamp_still_reads_as_a_version(row):
    """A build from a plain release has no date stamp; the installed version
    must not end in a dangling dash. (The release's own date is separate: it
    reads "9.1-20261205", which is where that dash belongs.)"""
    row._on_checked(UpdateState(installed=installed(stamp=""), release=release()))
    settle()
    assert row.note_text() == AVAILABLE_TEXT.format(version="8.1.2", new="9.1-20261205")
    installed_part = row.note_text().split(" is installed")[0]
    assert installed_part == "ffmpeg 8.1.2", installed_part


def test_checking_says_so_before_the_answer_arrives(row, monkeypatch):
    started = []
    monkeypatch.setattr(row, "_start", lambda *, install: started.append(install))
    monkeypatch.setattr(row_module, "update_check_enabled", lambda: True)
    row.check()
    settle()
    assert started == [False]
    assert row.note_text() == CHECKING_TEXT


def test_the_suite_switch_makes_a_check_do_nothing(row, monkeypatch):
    """`OCR_MANAGER_UPDATE_CHECK=0` is set for the whole suite; the row must
    honour it rather than send a request per sheet."""
    started = []
    monkeypatch.setattr(row, "_start", lambda *, install: started.append(install))
    monkeypatch.setattr(row_module, "update_check_enabled", lambda: False)
    row.check()
    settle()
    assert started == []
    assert row.note_text() == ""
    assert not row.button_visible()


# --------------------------------------------------------------------------
# The install's three outcomes
# --------------------------------------------------------------------------

def test_progress_names_the_download_and_its_percentage(row):
    row._on_checked(UpdateState(installed=installed(), release=release()))
    row._on_progress(50_000_000, 178_511_217)
    settle()
    assert row.note_text() == f"{DOWNLOADING_TEXT.format(new='9.1-20261205')} 28%"


def test_progress_without_a_total_says_it_is_installing(row):
    """The last step has no byte count to report -- the archive is unpacked
    and the pair replaced -- so the row must not sit on a stale percentage."""
    row._on_checked(UpdateState(installed=installed(), release=release()))
    row._on_progress(178_511_217, 0)
    settle()
    assert "Replacing ffmpeg" in row.note_text()
    assert "%" not in row.note_text()


def test_a_finished_install_names_the_new_version_and_hides_the_button(row):
    row._on_checked(UpdateState(installed=installed(), release=release()))
    row._on_installed(UpdateState(installed=installed("9.1", "20261205")))
    settle()
    assert row.note_text() == DONE_TEXT.format(version="9.1-20261205")
    assert not row.button_visible()


def test_a_failed_install_shows_the_reason_and_offers_a_retry(row):
    row._on_checked(UpdateState(installed=installed(), release=release()))
    row._on_failed("could not replace ffmpeg.exe: it is in use. Stop the run and try again.")
    settle()
    assert row.note_text() == FAILED_TEXT.format(
        reason="could not replace ffmpeg.exe: it is in use. Stop the run and try again.")
    assert row.button_visible()
    assert row.button_text() == "Check again"
    assert row.button.isEnabled()


# --------------------------------------------------------------------------
# The button does the right thing in each state
# --------------------------------------------------------------------------

def test_the_button_installs_when_an_update_is_on_offer(row, monkeypatch):
    installed_calls = []
    monkeypatch.setattr(row, "install", lambda: installed_calls.append(True))
    row._on_checked(UpdateState(installed=installed(), release=release()))
    row._on_button()
    assert installed_calls == [True]


def test_the_button_checks_again_when_there_is_nothing_on_offer(row, monkeypatch):
    checked = []
    monkeypatch.setattr(row, "check", lambda: checked.append(True))
    row._on_checked(UpdateState(installed=installed()))
    row._on_button()
    assert checked == [True]


def test_installing_without_an_offered_release_does_nothing(row, monkeypatch):
    started = []
    monkeypatch.setattr(row, "_start", lambda *, install: started.append(install))
    row.install()
    assert started == []
    assert not row.busy()


def test_the_row_imports_no_core_module():
    """The views-import rule (`test_views_import_no_core_modules`) applies to
    this module too: the updater it drives lives in `app.ffmpeg_update`, which
    is the door to core. A `from core import ...` here would fail the suite."""
    import ast
    import pathlib

    source = pathlib.Path(row_module.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert not any(name == "core" or name.startswith("core.") for name in names), names
