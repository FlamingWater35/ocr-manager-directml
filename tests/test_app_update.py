"""The Qt-free half of the in-app updater: find the right bundle, verify it,
stage it beside the install, and hand off to the silent native helper.

Nothing here downloads from GitHub.  A tiny fake urllib opener serves a
checksum file and a generated bundle zip; the native swap itself is exercised
separately by packaging/windows/launcher.c's --apply mode.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from core import app_update
from core.app_update import (
    BACKUP_MARKER,
    HELPER_NAME,
    LAUNCHER_NAME,
    UpdateError,
    UpdatePackage,
    asset_locations,
    cleanup_stale_updates,
    download_update,
    fetch_expected_sha256,
    launch_update_helper,
    self_update_target,
    stage_update,
)
from core.runtime.paths import BUNDLE_ENV


class Response:
    def __init__(self, data: bytes):
        self._data = data
        self._offset = 0
        self.headers = {"Content-Length": str(len(data))}

    def read(self, limit: int = -1) -> bytes:
        if limit is None or limit < 0:
            limit = len(self._data) - self._offset
        block = self._data[self._offset:self._offset + limit]
        self._offset += len(block)
        return block

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Opener:
    """One response per requested URL; each entry is used once."""

    def __init__(self, responses):
        self.responses = {url: list(items) for url, items in responses.items()}
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request.full_url, timeout))
        return self.responses[request.full_url].pop(0)


def make_bundle(root: Path, version: str = "99.0.0") -> None:
    (root / "python").mkdir(parents=True)
    (root / "src").mkdir()
    (root / LAUNCHER_NAME).write_bytes(b"MZ launcher")
    (root / "python" / "pythonw.exe").write_bytes(b"MZ pythonw")
    (root / "src" / "main.py").write_text("print('app')\n", encoding="utf-8")
    (root / "bundle.json").write_text(json.dumps({"version": version, "os": "win", "arch": "x86_64"}),
                                      encoding="utf-8")


def bundle_zip(version: str = "99.0.0", stem_version: str | None = None) -> tuple[bytes, str]:
    import io

    stem = f"ocr-manager-directml-v{stem_version or version}-windows"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{stem}/OCR Manager.exe", b"MZ new launcher")
        zf.writestr(f"{stem}/python/pythonw.exe", b"MZ new pythonw")
        zf.writestr(f"{stem}/src/main.py", "print('new app')\n")
        zf.writestr(f"{stem}/bundle.json", json.dumps({"version": version, "os": "win", "arch": "x86_64"}))
    data = out.getvalue()
    return data, hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Which builds may replace themselves
# --------------------------------------------------------------------------

def test_a_complete_writable_bundle_can_replace_itself(tmp_path):
    root = tmp_path / "OCR Manager"
    make_bundle(root)
    target, reason = self_update_target({BUNDLE_ENV: str(root)})
    assert target == root.resolve()
    assert reason == ""


def test_a_source_checkout_or_incomplete_bundle_cannot_replace_itself(tmp_path):
    target, reason = self_update_target({})
    assert target is None and "source" in reason
    root = tmp_path / "OCR Manager"
    make_bundle(root)
    (root / "src" / "main.py").unlink()
    target, reason = self_update_target({BUNDLE_ENV: str(root)})
    assert target is None and reason


def test_a_bundle_whose_parent_cannot_be_written_cannot_replace_itself(tmp_path, monkeypatch):
    root = tmp_path / "OCR Manager"
    make_bundle(root)

    def refuse(*args, **kwargs):
        raise PermissionError("read-only folder")

    monkeypatch.setattr(app_update.tempfile, "NamedTemporaryFile", refuse)
    target, reason = self_update_target({BUNDLE_ENV: str(root)})
    assert target is None
    assert "not writable" in reason


# --------------------------------------------------------------------------
# Locations and checksums
# --------------------------------------------------------------------------

def test_asset_locations_derive_the_release_zip_and_checksum_urls():
    zip_url, sums_url, name = asset_locations("owner/repo", "v99.0.0", "99.0.0")
    assert name == "ocr-manager-directml-v99.0.0-windows.zip"
    assert zip_url == ("https://github.com/owner/repo/releases/download/v99.0.0/"
                       "ocr-manager-directml-v99.0.0-windows.zip")
    assert sums_url == "https://github.com/owner/repo/releases/download/v99.0.0/SHA256SUMS.txt"


def test_the_published_checksum_is_read_from_sha256sums_text():
    name = "ocr-manager-directml-v99.0.0-windows.zip"
    digest = "Ab" * 32
    payload = (f"{'0' * 64}  OCR Manager.exe\n"
               f"{digest.lower()} *{name}\n").encode()
    opener = Opener({"https://example.test/SHA256SUMS.txt": [Response(payload)]})
    assert fetch_expected_sha256("https://example.test/SHA256SUMS.txt", name,
                                 opener=opener) == digest.lower()
    assert opener.requests == [("https://example.test/SHA256SUMS.txt", 15.0)]


def test_a_missing_or_malformed_checksum_refuses_the_update():
    url = "https://example.test/SHA256SUMS.txt"
    name = "ocr-manager-directml-v99.0.0-windows.zip"
    for payload in (b"", b"not a checksum list\n", (b"a" * 64 + b"  other.zip\n")):
        with pytest.raises(UpdateError, match="checksum"):
            fetch_expected_sha256(url, name, opener=Opener({url: [Response(payload)]}))


# --------------------------------------------------------------------------
# Download and staging
# --------------------------------------------------------------------------

def test_download_reports_progress_and_verifies_the_sha256(tmp_path):
    payload = b"release bytes" * 1000
    digest = hashlib.sha256(payload).hexdigest()
    seen = []
    destination = tmp_path / "release.zip"
    download_update("https://example.test/release.zip", destination, digest,
                    progress=lambda done, total: seen.append((done, total)),
                    opener=Opener({"https://example.test/release.zip": [Response(payload)]}))
    assert destination.read_bytes() == payload
    assert seen[-1] == (len(payload), len(payload))
    assert all(done <= total for done, total in seen)
    assert not destination.with_name(destination.name + ".part").exists()


def test_a_bad_digest_leaves_no_download_behind(tmp_path):
    destination = tmp_path / "release.zip"
    with pytest.raises(UpdateError, match="checksum"):
        download_update("https://example.test/release.zip", destination, "0" * 64,
                        opener=Opener({"https://example.test/release.zip": [Response(b"wrong")]}))
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".part").exists()


def test_stage_update_fetches_checksum_then_zip_and_prepares_the_helper(tmp_path):
    version = "99.0.0"
    stem = f"ocr-manager-directml-v{version}-windows"
    data, digest = bundle_zip(version)
    zip_url, sums_url, asset = asset_locations("owner/repo", f"v{version}", version)
    opener = Opener({
        sums_url: [Response(f"{digest}  {asset}\n".encode())],
        zip_url: [Response(data)],
    })
    target = tmp_path / "OCR Manager"
    target.mkdir()
    progress, phases = [], []
    package = stage_update(target, version, f"v{version}", "owner/repo", opener=opener,
                           progress=lambda done, total: progress.append((done, total)),
                           phase=phases.append)
    assert isinstance(package, UpdatePackage)
    assert package.target == target.resolve()
    assert phases == ["downloading", "extracting"]
    assert progress and progress[-1] == (len(data), len(data))
    assert package.package_dir.is_dir() and package.stage_dir.parent == tmp_path
    assert (package.package_dir / "OCR Manager.exe").read_bytes() == b"MZ new launcher"
    assert package.helper.read_bytes() == b"MZ new launcher"
    assert package.helper.name == HELPER_NAME
    assert not (package.stage_dir / asset).exists()
    assert [entry[0] for entry in opener.requests] == [sums_url, zip_url]

    argv = package.helper_argv(4321, "helper.log")
    assert argv == [str(package.helper), "--apply", str(package.package_dir), str(target),
                    "4321", "helper.log"]
    assert package.helper_argv(4321, "helper.log", launch=False)[-1] == "--no-launch"


def test_stage_update_rejects_a_bundle_for_another_version(tmp_path):
    data, digest = bundle_zip("98.0.0", stem_version="99.0.0")
    zip_url, sums_url, asset = asset_locations("owner/repo", "v99.0.0", "99.0.0")
    opener = Opener({sums_url: [Response(f"{digest}  {asset}\n".encode())],
                     zip_url: [Response(data)]})
    target = tmp_path / "OCR Manager"
    target.mkdir()
    before = set(tmp_path.iterdir())
    with pytest.raises(UpdateError, match="does not match"):
        stage_update(target, "99.0.0", "v99.0.0", "owner/repo", opener=opener)
    assert set(tmp_path.iterdir()) == before                 # stage directory cleaned up


def test_stage_update_rejects_a_zip_slip_member(tmp_path):
    import io

    version = "99.0.0"
    stem = f"ocr-manager-directml-v{version}-windows"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr(f"{stem}/bundle.json", json.dumps({"version": version, "os": "win", "arch": "x86_64"}))
        zf.writestr(f"{stem}/../outside.txt", "bad")
    data = out.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    zip_url, sums_url, asset = asset_locations("owner/repo", "v99.0.0", version)
    target = tmp_path / "OCR Manager"
    target.mkdir()
    with pytest.raises(UpdateError, match="unsafe path"):
        stage_update(target, version, "v99.0.0", "owner/repo",
                     opener=Opener({sums_url: [Response(f"{digest}  {asset}\n".encode())],
                                    zip_url: [Response(data)]}))
    assert not (tmp_path / "outside.txt").exists()


def test_cleanup_stale_updates_removes_only_this_targets_leftovers(tmp_path):
    target = tmp_path / "OCR Manager"
    target.mkdir()
    stage = tmp_path / f".{target.name}{app_update.STAGE_PREFIX}abc"
    backup = tmp_path / f"{target.name}{BACKUP_MARKER}123"
    other = tmp_path / "something-else"
    for folder in (stage, backup, other):
        folder.mkdir()
        (folder / "payload.bin").write_bytes(b"x")
    cleanup_stale_updates(target)
    assert not stage.exists()
    assert not backup.exists()
    assert other.is_dir()


def test_launch_update_helper_runs_the_helper_without_a_console(tmp_path, monkeypatch):
    target = tmp_path / "OCR Manager"
    target.mkdir()
    stage = tmp_path / "stage"
    stage.mkdir()
    helper = stage / "update-helper.exe"
    helper.write_bytes(b"MZ helper")
    package = UpdatePackage("99.0.0", "v99.0.0", target.resolve(), stage.resolve(), stage / "pkg", helper)
    calls = []

    class FakeProcess:
        pid = 123

    def fake_popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return FakeProcess()

    monkeypatch.setattr(app_update.subprocess, "Popen", fake_popen)
    log = tmp_path / "logs" / "update-helper.log"
    process = launch_update_helper(package, 4321, log_path=log)
    assert process.pid == 123
    argv, kwargs = calls[0]
    assert argv == package.helper_argv(4321, log)
    assert kwargs["cwd"] == str(stage)
    assert kwargs["stdin"] is app_update.subprocess.DEVNULL
    assert kwargs["stdout"] is app_update.subprocess.DEVNULL
    assert kwargs["stderr"] is app_update.subprocess.DEVNULL
    assert kwargs["close_fds"] is True
    if app_update.os.name == "nt":
        assert kwargs["creationflags"] == 0x08000000
    assert log.parent.is_dir()
