"""The app layer's door to `core.ffmpeg_update`.

Why this exists at all
    The views may not import `core` (`tests/ui/test_main_window.py::
    test_views_import_no_core_modules` AST-scans for it), and the ffmpeg
    updater is a `core` concern: it speaks HTTP, verifies a SHA-256, unzips
    an archive and replaces files. So the updater lives in
    `core/ffmpeg_update.py` -- Qt-free, testable without a window -- and this
    module is the thin, Qt-free re-export the views are allowed to reach. It
    also holds the one dataclass the *view* needs (`UpdateState`), so the row
    can hold a result without knowing what a `ToolRelease` is.

What it deliberately does not do
    It does not decide anything. `check_for_ffmpeg_update` returns a state and
    never raises: a network failure, a rate limit or a malformed payload all
    become `UpdateState.error` with the installed build intact, because a
    failed check is not something the user must act on (the same rule
    `app/updates.py` follows for the app's own update check).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from core import ffmpeg as ffmpeg_tool
from core.ffmpeg_update import (
    InstalledBuild,
    ToolRelease,
    UpdateError,
    installed_pair,
    is_newer,
    latest_release,
    target_folder,
    update_ffmpeg,
)

logger = logging.getLogger(__name__)

__all__ = [
    "UpdateState",
    "check_for_ffmpeg_update",
    "ffmpeg_paths",
    "install_ffmpeg_update",
    "installed_build",
    "can_update",
]


@dataclass(frozen=True)
class UpdateState:
    """What the row needs to know: what is installed, and what could be.

    `release` is None when there is nothing newer -- and also when the check
    itself failed, which `error` distinguishes. Keeping those apart matters:
    "up to date" is a fact the user can trust, "could not check" is not.
    """

    installed: InstalledBuild
    release: ToolRelease | None = None
    error: str = ""

    @property
    def update_available(self) -> bool:
        return self.release is not None

    @property
    def failed(self) -> bool:
        return bool(self.error)


def ffmpeg_paths() -> tuple[str, str]:
    """Where the app's ffmpeg and ffprobe are, or ("", "") when either is missing.

    The resolver in `core.ffmpeg` decides (a bundle's own `bin/`, then the
    checkout's, then `OCR_MANAGER_FFMPEG_DIR`, then the bare name); a view must
    not re-implement that, and this is the one function it calls for it.
    """
    return ffmpeg_tool.ffmpeg_path() or "", ffmpeg_tool.ffprobe_path() or ""


def installed_build(ffmpeg: str | None = None, ffprobe: str | None = None) -> InstalledBuild | None:
    """The pair's version, or None when it is missing or will not start."""
    found_ffmpeg, found_ffprobe = ffmpeg_paths()
    ffmpeg = ffmpeg or found_ffmpeg
    ffprobe = ffprobe or found_ffprobe
    if not ffmpeg or not ffprobe:
        return None
    return installed_pair(ffmpeg, ffprobe)


def can_update(ffmpeg: str | None = None) -> tuple[bool, str]:
    """Whether the binaries may be replaced, and why not when they may not.

    A checkout's `bin/` and a folder named by `OCR_MANAGER_FFMPEG_DIR` are
    both writable, but only the first is the app's own; the core function owns
    that rule and this only passes it on.
    """
    ffmpeg = ffmpeg or ffmpeg_tool.ffmpeg_path() or ""
    return target_folder(ffmpeg)


def check_for_ffmpeg_update(ffmpeg: str | None = None,
                            ffprobe: str | None = None) -> UpdateState:
    """Ask the releases page for the newest build and compare it to this one.

    Never raises: every failure becomes `UpdateState.error`, because this runs
    on a worker thread whose exception would otherwise reach a slot on the GUI
    thread with no user-facing text.
    """
    installed = installed_build(ffmpeg, ffprobe)
    if installed is None:
        return UpdateState(installed=InstalledBuild(version="", series=(), stamp="", path=""),
                           error="ffmpeg was not found next to the app")
    try:
        release = latest_release()
    except Exception as exc:                    # noqa: BLE001 - it becomes the row's sentence
        logger.info("could not check for a newer ffmpeg: %s", exc)
        return UpdateState(installed=installed, error=str(exc) or type(exc).__name__)
    if not is_newer(release, installed):
        logger.debug("ffmpeg %s is current; newest build is %s",
                     installed.version, release.label)
        return UpdateState(installed=installed)
    return UpdateState(installed=installed, release=release)


def install_ffmpeg_update(ffmpeg: str | None = None, ffprobe: str | None = None,
                          *, progress=None) -> UpdateState:
    """Download, verify and replace the pair; returns the new installed state.

    Raises `UpdateError` when it cannot, because the caller is a worker thread
    that turns the exception into the row's sentence -- unlike the check,
    which must not fail a user who never asked for anything.
    """
    ffmpeg = ffmpeg or ffmpeg_tool.ffmpeg_path() or ""
    ffprobe = ffprobe or ffmpeg_tool.ffprobe_path() or ""
    build = update_ffmpeg(ffmpeg, ffprobe, progress=progress)
    if build is None:
        raise UpdateError("the new ffmpeg did not start, so the old one was kept")
    return UpdateState(installed=build)
