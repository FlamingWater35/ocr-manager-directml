"""The ffmpeg row of Folder settings: which build is installed, and an update.

Why this lives in Folder settings rather than a dialog of its own
    The binaries belong to the installation, not to a folder, so the row sits
    in the sheet's last section with the other "applies to everything" values
    and says so. A separate window would need its own open/close, its own
    focus chain and its own place in the tab order; this way the user finds it
    where every other whole-install setting already is, and the sheet's own
    Esc/âœ•/commit behaviour applies unchanged.

What the row says, and why it says nothing when there is nothing to say
    Two states matter and they are not the same sentence:

    * up to date -- the row is a dim line naming the installed version, with
      no button, because there is nothing to do. Offering a disabled button
      would ask the user to wonder why.
    * an update exists -- a real button, "Update to 9.1", and a line naming
      what is installed now. Clicking it downloads and replaces, in the
      background, with the sheet's own progress line saying where it is.

    A check that could not run (no network, GitHub down, rate limit) is not
    an error the user must act on: it says "could not check" in dim text and
    keeps the version. The log has the reason. This mirrors `app/updates.py`,
    which is silent about a failed app-update check for the same reason.

Why a separate thread, and what it must not do
    The download is 170-180 MB, so it cannot run on the GUI thread. It runs on
    a `QThread` the row owns, and every result comes back as a queued signal;
    the row never touches a widget from the worker. The worker calls
    `core.ffmpeg_update` (Qt-free) and nothing else, so the views-import rule
    is kept: this module imports `app.ffmpeg_update`, which imports core.

    Replacing the binaries while a run is using them is refused by the OS
    (the file is in use); `core.ffmpeg_update.install` raises UpdateError with
    a sentence saying so, and the row shows it. Nothing here retries behind
    the user's back.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import QHBoxLayout, QWidget

from app.ffmpeg_update import (
    UpdateState,
    check_for_ffmpeg_update,
    ffmpeg_paths,
    install_ffmpeg_update,
)
from app.theme import tokens
from app.updates import update_check_enabled
from app.widgets.base import Button, ElidedLabel

logger = logging.getLogger(__name__)

CHECKING_TEXT = "Checking for a newer ffmpegâ€¦"
CURRENT_TEXT = "ffmpeg {version} â€” up to date"
AVAILABLE_TEXT = "ffmpeg {version} is installed; {new} is available"
AVAILABLE_NOTE = "The update is downloaded from the FFmpeg-Builds releases and checked against its SHA-256."
UNAVAILABLE_TEXT = "ffmpeg {version} â€” could not check for a newer build"
MISSING_TEXT = "ffmpeg was not found next to the app, so it cannot be updated from here"
DOWNLOADING_TEXT = "Downloading ffmpeg {new}â€¦"
INSTALLING_TEXT = "Replacing ffmpeg with {new}â€¦"
DONE_TEXT = "ffmpeg {version} is up to date"
FAILED_TEXT = "The update failed: {reason}"
BUTTON_UPDATE = "Update to {new}"
BUTTON_RETRY = "Check again"
TOOLTIP_UPDATE = "Download the new ffmpeg and ffprobe, check them, and replace the installed pair"
TOOLTIP_RETRY = "Ask the FFmpeg-Builds releases again for the newest build"


class UpdateWorker(QObject):
    """Runs the check and the install off the GUI thread.

    One object does both so the row only ever owns one thread at a time: a
    check and an install cannot run at once, which would otherwise need two
    lifetimes and a rule about which one wins.
    """

    checked = Signal(object)                # an UpdateState
    progress = Signal(int, int)             # downloaded bytes, total bytes
    installed = Signal(object)              # an UpdateState, now up to date
    failed = Signal(str)

    def __init__(self, *, install: bool, ffmpeg: str, ffprobe: str):
        super().__init__()
        self._install = install
        self._ffmpeg = ffmpeg
        self._ffprobe = ffprobe

    @Slot()
    def run(self) -> None:
        try:
            if not self._install:
                self.checked.emit(check_for_ffmpeg_update(self._ffmpeg, self._ffprobe))
                return
            self.installed.emit(install_ffmpeg_update(
                self._ffmpeg, self._ffprobe, progress=self._on_progress))
        except Exception as exc:                # noqa: BLE001 - it becomes the row's sentence
            logger.warning("ffmpeg update failed: %s", exc)
            self.failed.emit(str(exc) or type(exc).__name__)

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.emit(int(done), int(total))


class FfmpegRow(QWidget):
    """The installed-build line, its update button, and the thread that works."""

    changed = Signal()                      # the row's text or buttons changed (tests, and the sheet)

    def __init__(self, parent: QWidget | None = None, *, autocheck: bool = True):
        super().__init__(parent)
        self.setObjectName("FfmpegRow")
        self._state: UpdateState | None = None
        self._thread: QThread | None = None
        self._worker: UpdateWorker | None = None
        self._busy = False
        self._note = ElidedLabel("", tip_when_elided=True)
        self._note.setObjectName("Note")
        self._note.setWordWrap(True)
        self.button = Button(BUTTON_RETRY, "ghost", small=True)
        self.button.setToolTip(TOOLTIP_RETRY)
        self.button.clicked.connect(self._on_button)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(tokens.px(8))
        row.addWidget(self._note, 1)
        row.addWidget(self.button)
        self._set_note("", "")
        if autocheck:
            self.check()

    # --- reading (tests) ----------------------------------------------------

    def state(self) -> UpdateState | None:
        return self._state

    def note_text(self) -> str:
        return self._note.full_text()

    def busy(self) -> bool:
        return self._busy

    def button_text(self) -> str:
        return self.button.text()

    def button_visible(self) -> bool:
        return not self.button.isHidden()

    # --- commands -----------------------------------------------------------

    def check(self) -> None:
        """Ask the releases page what the newest build is (off the GUI thread)."""
        if self._busy:
            return
        if not update_check_enabled():
            # The same switch that turns the app's own check off. It matters
            # for more than politeness: the suite builds hundreds of windows,
            # and a check per sheet would be a request per window and a
            # timeout each on a machine that is offline.
            self._set_note("", "")
            self.button.hide()
            return
        self._start(install=False)
        self._set_note(CHECKING_TEXT, "")
        self.button.hide()

    def install(self) -> None:
        """Download and replace the pair. Refused while a job is running."""
        state = self._state
        if self._busy or state is None or state.release is None:
            return
        self._start(install=True)
        self._set_note(DOWNLOADING_TEXT.format(new=state.release.label), "")
        self.button.setEnabled(False)

    def shutdown(self) -> None:
        """Stop the worker's thread when the window goes away.

        The worker is a download in progress, which cannot be cancelled
        mid-file without leaving a partial archive behind; quitting the thread
        waits for the current step to return, and `core.ffmpeg_update.download`
        checks the checksum before anything is replaced. So the worst case is
        a wait, never a corrupt pair.
        """
        thread = self._thread
        if thread is None:
            return
        thread.quit()
        thread.wait(5000)
        self._thread = None
        self._worker = None

    # --- internals ----------------------------------------------------------

    def _start(self, *, install: bool) -> None:
        ffmpeg, ffprobe = self._paths()
        if not ffmpeg:
            self._busy = False
            self._set_note(MISSING_TEXT, "")
            self.button.hide()
            return
        self._busy = True
        thread = QThread(self)
        worker = UpdateWorker(install=install, ffmpeg=ffmpeg, ffprobe=ffprobe)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.checked.connect(self._on_checked)
        worker.progress.connect(self._on_progress)
        worker.installed.connect(self._on_installed)
        worker.failed.connect(self._on_failed)
        for signal in (worker.checked, worker.installed, worker.failed):
            signal.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self._worker = worker
        thread.start()

    def _paths(self) -> tuple[str, str]:
        """The pair's paths, through the app layer (views may not import core)."""
        return ffmpeg_paths()

    def _on_thread_finished(self) -> None:
        self._busy = False
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.deleteLater()
        self.changed.emit()

    def _on_button(self) -> None:
        state = self._state
        if state is not None and state.release is not None and state.update_available:
            self.install()
        else:
            self.check()

    def _on_checked(self, state: UpdateState) -> None:
        self._state = state
        if state.release is None:
            # No newer build: the plain sentence, and no button -- there is
            # nothing to do, and a disabled button would only ask why.
            if state.error:
                self._set_note(UNAVAILABLE_TEXT.format(version=state.installed.describe()), "")
            else:
                self._set_note(CURRENT_TEXT.format(version=state.installed.describe()), "")
            self.button.hide()
        else:
            self._set_note(
                AVAILABLE_TEXT.format(version=state.installed.describe(), new=state.release.label),
                AVAILABLE_NOTE)
            self.button.setText(BUTTON_UPDATE.format(new=state.release.label))
            self.button.setToolTip(TOOLTIP_UPDATE)
            self.button.setEnabled(True)
            self.button.show()

    def _on_progress(self, done: int, total: int) -> None:
        state = self._state
        new = state.release.label if state is not None and state.release is not None else ""
        if total > 0:
            percent = int(done * 100 / total)
            self._set_note(f"{DOWNLOADING_TEXT.format(new=new)} {percent}%", "")
        elif done > 0:
            self._set_note(INSTALLING_TEXT.format(new=new), "")

    def _on_installed(self, state: UpdateState) -> None:
        self._state = state
        self._set_note(DONE_TEXT.format(version=state.installed.describe()), "")
        self.button.hide()

    def _on_failed(self, reason: str) -> None:
        self._set_note(FAILED_TEXT.format(reason=reason), "")
        self.button.setText(BUTTON_RETRY)
        self.button.setToolTip(TOOLTIP_RETRY)
        self.button.setEnabled(True)
        self.button.show()

    def _set_note(self, text: str, _detail: str) -> None:
        self._note.set_full_text(text)
        self._note.setVisible(bool(text))
        self.changed.emit()
