"""Download, verify and stage a newer OCR Manager bundle for self-update.

What is downloaded
    The same portable zip the release page publishes.  Its name is derived
    from the tag the update checker already found:
    ``ocr-manager-directml-v<version>-windows.zip``.  Next to it the release
    publishes ``SHA256SUMS.txt``, so the expected digest comes from the same
    release over HTTPS and is checked before a byte is unpacked.

What is staged
    The archive is extracted *beside* the running bundle, not over it.  The
    running ``pythonw.exe`` keeps its files open on Windows, so no process
    living inside the target can replace that target.  The new bundle carries
    a native launcher that knows how to wait for this process, swap the two
    directories, and start the new launcher again without ever showing a
    console.  ``launch_update_helper`` starts a copy of that launcher with
    ``--apply`` before the window asks the process to exit.

What this module deliberately does not do
    It never writes into the installed tree and never decides when to close
    the app.  Those belong to the window and its confirmation prompt.  All
    failures the user can act on are ``UpdateError`` with a sentence meant to
    appear in Settings.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from core.proc import hidden_child
from core.runtime.paths import BundleError, current_bundle, data_dir

logger = logging.getLogger(__name__)

LAUNCHER_NAME = "OCR Manager.exe"
HELPER_NAME = "update-helper.exe"
DOWNLOAD_TIMEOUT_SECONDS = 180.0
CHECKSUM_TIMEOUT_SECONDS = 15.0
HASH_CHUNK = 1024 * 1024
CHECKSUM_LIMIT = 512 * 1024
USER_AGENT = "OCR-Manager-updater"
SHA256_LINE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
BACKUP_MARKER = ".ocr-old-"
STAGE_PREFIX = ".ocr-update-"


class UpdateError(RuntimeError):
    """A failed download or preparation step, phrased for the settings row."""


@dataclass(frozen=True)
class UpdatePackage:
    """A completely downloaded and verified bundle, ready to be swapped in."""

    version: str
    tag: str
    target: Path
    stage_dir: Path
    package_dir: Path
    helper: Path

    def helper_argv(self, pid: int, log_path: str | Path, *, launch: bool = True) -> list[str]:
        argv = [str(self.helper), "--apply", str(self.package_dir), str(self.target),
                str(int(pid)), str(log_path)]
        if not launch:
            argv.append("--no-launch")
        return argv


# --------------------------------------------------------------------------
# Is this build allowed to replace itself?
# --------------------------------------------------------------------------

def self_update_target(env: Mapping[str, str] | None = None) -> tuple[Path | None, str]:
    """(the bundle folder this process may replace, why it may not when None).

    Only a complete, writable bundle has a stable folder to swap.  A source
    checkout, a stripped build, or one installed under a folder the user
    cannot write keeps the release-page button instead.  The write probe is a
    short-lived empty file in the parent: Windows ACLs are not described by
    ``os.access``, and a failed swap after the app already closed would be
    too late to offer that fallback.
    """
    try:
        bundle = current_bundle(env)
    except BundleError as exc:
        return None, str(exc)
    if bundle is None:
        return None, "This build runs from source and cannot replace itself."
    target = Path(bundle.root).resolve()
    required = (target / LAUNCHER_NAME, target / "python" / "pythonw.exe",
                target / "src" / "main.py", target / "bundle.json")
    if not target.is_dir() or not all(path.is_file() for path in required):
        return None, "This build does not contain a complete Windows bundle, so it cannot replace itself."
    try:
        with tempfile.NamedTemporaryFile(prefix=".ocr-manager-write-test-", dir=target.parent):
            pass
    except OSError as exc:
        logger.debug("bundle folder %s is not writable: %s", target, exc)
        return None, "The application folder is not writable, so this build cannot replace itself."
    return target, ""


# --------------------------------------------------------------------------
# Finding and verifying the release files
# --------------------------------------------------------------------------

def asset_locations(repository: str, tag: str, version: str) -> tuple[str, str, str]:
    """(zip URL, SHA256SUMS URL, zip file name) for one release tag."""
    asset = f"ocr-manager-directml-v{version}-windows.zip"
    encoded_tag = urllib.parse.quote(tag, safe="")
    base = f"https://github.com/{repository}/releases/download/{encoded_tag}"
    return f"{base}/{asset}", f"{base}/SHA256SUMS.txt", asset


def fetch_expected_sha256(checksums_url: str, asset_name: str, *,
                          timeout: float = CHECKSUM_TIMEOUT_SECONDS, opener=None) -> str:
    """Read the published SHA-256 for ``asset_name``; raise UpdateError if absent."""
    request = urllib.request.Request(checksums_url, headers={"User-Agent": USER_AGENT})
    open_ = opener.open if opener is not None else urllib.request.urlopen
    try:
        with open_(request, timeout=timeout) as response:
            payload = response.read(CHECKSUM_LIMIT + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
        logger.debug("could not fetch update checksum from %s: %s", checksums_url, exc)
        raise UpdateError("could not download the update's checksum file") from exc
    if len(payload) > CHECKSUM_LIMIT:
        raise UpdateError("the update's checksum file is unexpectedly large")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UpdateError("the update's checksum file is not readable text") from exc
    for line in text.splitlines():
        match = SHA256_LINE.match(line)
        if match is None:
            continue
        digest, name = match.groups()
        if PurePosixPath(name.replace("\\", "/")).name == asset_name:
            return digest.lower()
    raise UpdateError(f"the release does not publish a checksum for {asset_name}")


def download_update(url: str, destination: str | Path, expected_sha256: str, *,
                    progress: Callable[[int, int], None] | None = None,
                    timeout: float = DOWNLOAD_TIMEOUT_SECONDS, opener=None) -> Path:
    """Stream the zip to ``destination``, reporting bytes and verifying SHA-256.

    ``progress(done, total)`` is called after every block; ``total`` is zero
    when GitHub omits Content-Length.  A partial file is always removed on
    failure, so a later attempt never mistakes it for a finished download.
    """
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept": "application/octet-stream"})
    open_ = opener.open if opener is not None else urllib.request.urlopen
    digest = hashlib.sha256()
    received = 0
    try:
        with open_(request, timeout=timeout) as response, open(part, "wb") as handle:
            headers = getattr(response, "headers", None)
            total = int((headers.get("Content-Length") if headers is not None else 0) or 0)
            while True:
                block = response.read(HASH_CHUNK)
                if not block:
                    break
                handle.write(block)
                digest.update(block)
                received += len(block)
                if progress is not None:
                    progress(received, total)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
        part.unlink(missing_ok=True)
        logger.debug("could not download update from %s: %s", url, exc)
        raise UpdateError("could not download the update") from exc
    actual = digest.hexdigest()
    if actual != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise UpdateError("the downloaded update did not match its published checksum")
    os.replace(part, target)
    logger.info("downloaded app update (%d bytes, sha256 %s)", received, actual[:16])
    return target


def _extract_verified(archive: Path, stage_dir: Path, version: str, stem: str) -> Path:
    """Unpack one publisher-shaped zip safely and prove it is the right bundle."""
    extraction = stage_dir / "extract"
    try:
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                if not name:
                    continue
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
                    raise UpdateError("the update archive contains an unsafe path")
                if path.parts[0] != stem:
                    raise UpdateError("the update archive has an unexpected layout")
            zf.extractall(extraction)
    except UpdateError:
        raise
    except (zipfile.BadZipFile, OSError, RuntimeError, ValueError) as exc:
        raise UpdateError("the downloaded update archive could not be unpacked") from exc
    package = extraction / stem
    metadata_path = package / "bundle.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UpdateError("the downloaded update bundle has no readable version file") from exc
    if not isinstance(metadata, dict) or str(metadata.get("version", "")) != version:
        raise UpdateError("the downloaded update bundle does not match the offered version")
    if metadata.get("os") != "win" or metadata.get("arch") != "x86_64":
        raise UpdateError("the downloaded update is not a Windows x64 bundle")
    required = (package / LAUNCHER_NAME, package / "python" / "pythonw.exe", package / "src" / "main.py")
    if not all(path.is_file() for path in required):
        raise UpdateError("the downloaded update bundle is incomplete")
    return package


def stage_update(target: str | Path, version: str, tag: str, repository: str, *,
                 progress: Callable[[int, int], None] | None = None,
                 phase: Callable[[str], None] | None = None,
                 timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
                 opener=None) -> UpdatePackage:
    """Fetch, verify, unpack and prepare the helper for one available release."""
    target_path = Path(target).resolve()
    if not target_path.is_dir():
        raise UpdateError("the application folder could not be found")
    stem = f"ocr-manager-directml-v{version}-windows"
    zip_url, sums_url, asset = asset_locations(repository, tag, version)
    expected = fetch_expected_sha256(sums_url, asset, opener=opener)
    try:
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{target_path.name}{STAGE_PREFIX}",
                                          dir=target_path.parent))
    except OSError as exc:
        raise UpdateError("the update could not be prepared beside the application folder") from exc
    try:
        if phase is not None:
            phase("downloading")
        archive = download_update(zip_url, stage_dir / asset, expected, progress=progress,
                                  timeout=timeout, opener=opener)
        if phase is not None:
            phase("extracting")
        package = _extract_verified(archive, stage_dir, version, stem)
        archive.unlink(missing_ok=True)
        helper = stage_dir / HELPER_NAME
        shutil.copy2(package / LAUNCHER_NAME, helper)
        logger.info("staged OCR Manager %s in %s", version, stage_dir)
        return UpdatePackage(version=version, tag=tag, target=target_path,
                             stage_dir=stage_dir, package_dir=package, helper=helper)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


# --------------------------------------------------------------------------
# The hand-off to the native launcher
# --------------------------------------------------------------------------

def update_helper_log() -> Path:
    """Where the native helper records a swap it could not complete."""
    path = data_dir() / "logs" / "update-helper.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def launch_update_helper(package: UpdatePackage, parent_pid: int | None = None, *,
                         log_path: str | Path | None = None) -> subprocess.Popen:
    """Start the silent native helper; it waits for this process to exit, then swaps."""
    pid = os.getpid() if parent_pid is None else int(parent_pid)
    log = update_helper_log() if log_path is None else Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = package.helper_argv(pid, log)
    logger.info("starting update helper for %s: pid=%d", package.version, pid)
    return subprocess.Popen(argv, cwd=str(package.stage_dir), stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            close_fds=True, **hidden_child())


def cleanup_stale_updates(target: str | Path) -> None:
    """Remove staging folders and the previous bundle left by an earlier update.

    Called at window start.  A new app launched by the helper runs while the
    helper itself is still exiting; its copied launcher is then locked and
    ``rmtree`` fails partway, which is fine -- the next launch removes the
    remainder.  Only siblings whose names belong to this target are touched.
    """
    root = Path(target)
    parent = root.parent
    if not parent.is_dir():
        return
    stage_prefix = f".{root.name}{STAGE_PREFIX}"
    backup_prefix = f"{root.name}{BACKUP_MARKER}"
    for child in list(parent.iterdir()):
        if not child.is_dir() or not (child.name.startswith(stage_prefix)
                                       or child.name.startswith(backup_prefix)):
            continue
        try:
            shutil.rmtree(child)
            logger.debug("removed stale update folder %s", child)
        except OSError as exc:
            logger.debug("could not remove stale update folder %s yet: %s", child, exc)
