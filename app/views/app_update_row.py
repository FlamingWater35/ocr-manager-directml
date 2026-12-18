"""The OCR Manager row of Folder settings: offer, download, restart.

Why it lives here
    The launch-time update check no longer puts a button in the workbench's
    top bar.  An available release is a thing to act on in Settings, beside
    the ffmpeg row.  The top bar only carries a small dot on its settings
    button, so the offer does not take space from the workbench or appear on
    the start screen before any folder is open.

What the row promises
    * A build with a writable Windows bundle offers "Update to x.y.z".
      Clicking it downloads the official portable zip in the background and
      fills a real progress bar; no installer or console is launched.
    * Once the verified bundle is staged, the window asks before restarting.
      Declining leaves a "Restart to update" button here, so the download is
      not thrown away and the question is not asked again without a click.
    * A source checkout or any build without a writable bundle offers
      "Open release page" instead.  It never presents a download it cannot
      install itself.

Threading
    ``SelfUpdateTask`` (app.updates) owns a daemon thread and emits queued
    signals for progress, phase and result.  The row never touches a widget
    from that thread.  The state transitions are plain slots so the UI tests
    drive them without a network or a 300 MB download.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app.theme import tokens
from app.updates import SelfUpdateTask, Update, release_from_location
from app.version import __version__
from app.widgets.base import Button, ProgressBar

INSTALLED_TEXT = "OCR Manager {version}"
AVAILABLE_TEXT = "OCR Manager {version} is installed; {new} is available"
RELEASE_ONLY_TEXT = ("OCR Manager {new} is available. This build cannot update itself; "
                     "open the release page to download it.")
BUTTON_UPDATE = "Update to {new}"
BUTTON_RELEASE = "Open release page"
BUTTON_RESTART = "Restart to update"
BUTTON_RETRY = "Try again"
DOWNLOADING_TEXT = "Downloading OCR Manager {new}… {percent}%"
DOWNLOADING_UNKNOWN_TEXT = "Downloading OCR Manager {new}…"
PREPARING_TEXT = "Preparing OCR Manager {new}…"
READY_TEXT = "OCR Manager {new} is ready to install. Restart to finish."
FAILED_TEXT = "The update failed: {reason}"

TOOLTIP_UPDATE = "Download this update in the background. You will be asked before OCR Manager restarts."
TOOLTIP_RELEASE = "Open the latest release on GitHub in your browser"
TOOLTIP_RESTART = "Close OCR Manager, install the downloaded update, and start it again"
TOOLTIP_RETRY = "Try downloading and preparing the update again"


def update_tag(version: str, url: str) -> str:
    """The tag the release page URL names, or the conventional ``v<version>``."""
    found = release_from_location(url)
    if found is not None and found[0].lstrip("vV") == version:
        return found[0]
    return version if version[:1] in ("v", "V") else f"v{version}"


class AppUpdateRow(QWidget):
    """Current version, update offer, download progress, and restart button."""

    release_requested = Signal(str)          # release page URL
    ready = Signal(object)                   # UpdatePackage just staged
    restart_requested = Signal(object)       # user clicked "Restart to update"

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("AppUpdateRow")
        self._state = "idle"
        self._update: Update | None = None
        self._target: str | None = None
        self._package = None
        self._task: SelfUpdateTask | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tokens.px(6))
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(tokens.px(8))
        self.note_label = QLabel()
        self.note_label.setObjectName("Note")
        self.note_label.setWordWrap(True)
        self.button = Button(BUTTON_UPDATE.format(new=""), "ghost", small=True)
        self.button.clicked.connect(self._on_button)
        top.addWidget(self.note_label, 1, Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.button, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)
        self.progress_bar = ProgressBar()
        self.progress_bar.setObjectName("AppUpdateProgress")
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        self._set_button(False, "", "")
        self._show_note(INSTALLED_TEXT.format(version=__version__))

    # --- reading (tests and the settings sheet) ---------------------------------

    def state(self) -> str:
        return self._state

    def note_text(self) -> str:
        return self.note_label.text()

    def button_text(self) -> str:
        return self.button.text()

    def button_visible(self) -> bool:
        return not self.button.isHidden()

    def progress_visible(self) -> bool:
        return not self.progress_bar.isHidden()

    def progress_value(self) -> float:
        return self.progress_bar.value()

    def busy(self) -> bool:
        return self._task is not None and self._task.wait(0) is False

    def package(self):
        return self._package

    # --- states -----------------------------------------------------------------

    def offer(self, version: str, url: str, target: str | Path | None) -> None:
        """Show the newer release; ``target`` is None when this build cannot
        install it itself."""
        found = release_from_location(url)
        tag = found[0] if found is not None else update_tag(version, url)
        self._update = Update(version=version, tag=tag, url=url)
        self._target = str(target) if target else None
        self._package = None
        self._task = None
        self.progress_bar.hide()
        self.progress_bar.set_value(0.0)
        self._show_note(AVAILABLE_TEXT.format(version=__version__, new=version))
        if self._target is None:
            self._state = "unsupported"
            self._show_note(RELEASE_ONLY_TEXT.format(new=version))
            self._set_button(True, BUTTON_RELEASE, TOOLTIP_RELEASE)
        else:
            self._state = "available"
            self._set_button(True, BUTTON_UPDATE.format(new=version), TOOLTIP_UPDATE)
        self.button.setEnabled(True)

    def _on_button(self) -> None:
        if self._state == "ready" and self._package is not None:
            self.restart_requested.emit(self._package)
            return
        if self._state == "unsupported":
            if self._update is not None:
                self.release_requested.emit(self._update.url)
            return
        if self._state in ("available", "failed"):
            self._begin_download()

    def _begin_download(self) -> None:
        update = self._update
        target = self._target
        if update is None or target is None or self._state == "downloading":
            return
        self._state = "downloading"
        self._package = None
        self.progress_bar.set_value(0.0)
        self.progress_bar.show()
        self._set_button(False, BUTTON_UPDATE.format(new=update.version), TOOLTIP_UPDATE)
        self._show_note(DOWNLOADING_UNKNOWN_TEXT.format(new=update.version))
        task = SelfUpdateTask(update.version, update.tag, target)
        task.progress.connect(self._on_progress)
        task.phase.connect(self._on_phase)
        task.ready.connect(self._on_ready)
        task.failed.connect(self._on_failed)
        self._task = task
        task.start()

    def _on_progress(self, done: int, total: int) -> None:
        if self._update is None or self._state not in ("downloading", "extracting"):
            return
        new = self._update.version
        if total > 0:
            fraction = min(1.0, max(0.0, done / total))
            self.progress_bar.set_value(fraction)
            percent = min(100, int(done * 100 / total))
            self._show_note(DOWNLOADING_TEXT.format(new=new, percent=percent))
        else:
            self._show_note(DOWNLOADING_UNKNOWN_TEXT.format(new=new))

    def _on_phase(self, phase: str) -> None:
        if phase != "extracting" or self._update is None or self._state != "downloading":
            return
        self._state = "extracting"
        self.progress_bar.set_value(1.0)
        self._show_note(PREPARING_TEXT.format(new=self._update.version))

    def _on_ready(self, package) -> None:
        if self._update is None:
            return
        self._state = "ready"
        self._package = package
        self.progress_bar.set_value(1.0)
        self.progress_bar.hide()
        self._show_note(READY_TEXT.format(new=self._update.version))
        self._set_button(True, BUTTON_RESTART, TOOLTIP_RESTART)
        self.button.setEnabled(True)
        self.ready.emit(package)

    def _on_failed(self, reason: str) -> None:
        if self._update is None:
            return
        self._state = "failed"
        self.progress_bar.hide()
        self._show_note(FAILED_TEXT.format(reason=reason))
        self._set_button(True, BUTTON_RETRY, TOOLTIP_RETRY)
        self.button.setEnabled(True)

    # --- presentation helpers ----------------------------------------------------

    def _show_note(self, text: str) -> None:
        self.note_label.setText(text)
        self.note_label.setVisible(bool(text))

    def _set_button(self, visible: bool, text: str, tooltip: str) -> None:
        self.button.setText(text)
        self.button.setToolTip(tooltip)
        self.button.setAccessibleName(text)
        self.button.setVisible(visible)
