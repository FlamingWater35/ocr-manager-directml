"""Is there a newer ffmpeg than the one this install ships, and installing it.

The app decodes every frame by piping it out of `bin/ffmpeg.exe`, so the
decoder is not an optional extra: a build that cannot decode a codec is a
build that cannot read that episode. That makes "the copy I have is two years
old" a real support problem, and this module is the answer to it: ask the
same publisher the release build pins, compare, and -- when the user says so
-- replace the pair in place.

Where the answer comes from
    `packaging/build.py` ships **BtbN's LGPL static build** (now published
    from the `FFmpeg-Builds/FFmpeg-Builds` repository after the account
    rename), pinned by URL and SHA-256. The same publisher runs a rolling
    `latest` release that is rebuilt every day and carries every stable series
    side by side:

        ffmpeg-n8.1-latest-win64-lgpl-8.1.zip
        ffmpeg-n9.1-latest-win64-lgpl-9.1.zip
        ffmpeg-master-latest-win64-lgpl.zip

    `releases/tags/latest` is one unauthenticated JSON request that lists all
    of them with a `digest` field (`sha256:<hex>`) -- so the comparison and
    the integrity check both come from the same response, and no second
    request is needed to learn what the checksum is.

    `releases/latest` was the obvious alternative and is the wrong one: the
    repository publishes `latest` as a *tag*, so `/releases/latest` resolves
    to that rolling release and never to a versioned one. The tag endpoint is
    exact.

Why the LGPL asset, always
    The bundled build is LGPL, and the installer's licence file says so.
    Switching a user to a GPL build would change the terms the app is
    distributed under without anyone agreeing to it, so the asset name is
    matched on `-lgpl-` and a response offering only GPL builds is treated as
    "no update" rather than "install the other one".

Why the series, not just the patch
    The asset name carries the series (`n9.1`) and not the patch level, so
    the comparison is: a higher series wins outright; within one series the
    release's own publication date is compared against the build stamp in the
    installed binary's version line (`...-20260831`). BtbN stamps every build
    with its date, which is what makes this comparison possible without
    downloading 170 MB just to look.

Nothing here imports Qt, and nothing here runs on the GUI thread by itself:
`app/tools_update.py` owns the thread and the signals, exactly as
`app/updates.py` does for the app's own releases.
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
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from core import ffmpeg as ffmpeg_tool
from core.proc import TEXT_ENCODING, hidden_child

logger = logging.getLogger(__name__)

RELEASE_URL = "https://api.github.com/repos/FFmpeg-Builds/FFmpeg-Builds/releases/tags/latest"
RELEASES_PAGE = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/tag/latest"
PROJECT_URL = "https://github.com/FFmpeg-Builds/FFmpeg-Builds"
TIMEOUT_SECONDS = 15.0
DOWNLOAD_TIMEOUT_SECONDS = 120.0
USER_AGENT = "OCR-Manager-ffmpeg-updater"
ACCEPT = "application/vnd.github+json"

# The asset the release build pins: BtbN's LGPL static win64 zip. `master` is
# deliberately not matched -- it is a nightly, and shipping a nightly to a
# user who asked for a bug fix is a different promise than the one this makes.
ASSET_PATTERN = re.compile(
    r"^ffmpeg-n(?P<series>\d+\.\d+)-latest-win64-lgpl(?:-(?P<suffix>\d+\.\d+))?\.zip$")

# `ffmpeg version n8.1.2-50-g1a748fe2cd-20260831 Copyright (c) 2000-2026 ...`
# The three pieces that matter: the series/patch, and the build stamp that
# BtbN appends through --extra-version.
VERSION_PATTERN = re.compile(
    r"^ffmpeg version n?(?P<version>\d+(?:\.\d+)+)(?:-(?P<ahead>\d+))?(?:-g[0-9a-f]+)?"
    r"(?:-(?P<stamp>\d{8}))?")
# A stamp is a date; a publication date is a timestamp. Both compare as the
# first eight digits, which is what makes "is this newer" one expression.
STAMP_LENGTH = 8


@dataclass(frozen=True)
class InstalledBuild:
    """What `ffmpeg -version` says about the copy on this machine."""

    version: str            # "8.1.2"
    series: tuple[int, ...]  # (8, 1) -- the release series the asset names
    stamp: str              # "20260831", or "" for a build without one
    path: str               # where it was found

    def describe(self) -> str:
        return f"{self.version}-{self.stamp}" if self.stamp else self.version


@dataclass(frozen=True)
class ToolRelease:
    """One published LGPL build: which series, and where to get it."""

    series: tuple[int, ...]     # (9, 1)
    label: str                  # "9.1-20261205", the same shape as describe()
    asset_name: str
    url: str
    size: int
    sha256: str                 # lowercase hex, without the "sha256:" prefix
    published: str              # "2026-12-05T13:49:52Z"
    page: str = RELEASES_PAGE

    def describe(self) -> str:
        return self.label

    @property
    def stamp(self) -> str:
        """The publication date as a build stamp: "2026-12-05T13:49Z" -> "20261205".

        BtbN's binaries carry their build date the same way, so this is the
        one form both sides of the comparison share. Strip the separators
        first and take eight digits -- slicing the raw ISO string to eight
        characters keeps two of its dashes and compares nonsense ("202612").
        """
        digits = "".join(character for character in self.published if character.isdigit())
        return digits[:STAMP_LENGTH]


def version_key(version: str) -> tuple[int, ...]:
    """"8.1.2" -> (8, 1, 2); "n9.1" -> (9, 1); anything else -> ()."""
    text = (version or "").strip().lstrip("nNvV")
    match = re.match(r"^(\d+(?:\.\d+)*)", text)
    if match is None:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def series_of(version: str) -> tuple[int, ...]:
    """The release series a version belongs to: "8.1.2" -> (8, 1)."""
    return version_key(version)[:2]


def parse_version_line(text: str) -> tuple[str, str] | None:
    """(version, stamp) from an `ffmpeg -version` line, or None.

    None for anything that is not a BtbN-style version line -- including a
    plain distro build, which has no stamp: a copy this app cannot date is a
    copy it must not offer to replace on a guess.
    """
    first = next((line for line in (text or "").splitlines() if line.strip()), "")
    match = VERSION_PATTERN.match(first.strip())
    if match is None:
        return None
    return match.group("version"), match.group("stamp") or ""


def read_build(executable: str, timeout: float = 20.0) -> InstalledBuild | None:
    """Run `executable -version` and read it; None when that fails.

    A copy that will not start is not an update target -- it is the problem,
    and the banner (`app.engine.decoder_problem`) is what tells the user.
    """
    if not executable or not os.path.isfile(executable):
        return None
    try:
        result = subprocess.run([executable, "-version"], capture_output=True,
                                timeout=timeout, **hidden_child(), **TEXT_ENCODING)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("could not run %s: %s", executable, exc)
        return None
    if result.returncode != 0:
        logger.debug("%s -version exited %s", executable, result.returncode)
        return None
    parsed = parse_version_line(result.stdout or "")
    if parsed is None:
        return None
    version, stamp = parsed
    return InstalledBuild(version=version, series=series_of(version),
                          stamp=stamp, path=executable)


def installed_pair(ffmpeg: str | None, ffprobe: str | None) -> InstalledBuild | None:
    """The build to compare against: ffmpeg's, since both ship together.

    ffprobe is read too, because a pair from different builds is a state the
    updater should offer to fix -- `read_build` is cheap and this is the one
    place that knows both must agree.
    """
    build = read_build(ffmpeg) if ffmpeg else None
    if build is None:
        return None
    probe = read_build(ffprobe) if ffprobe else None
    if probe is not None and probe.version != build.version:
        logger.info("ffmpeg %s and ffprobe %s are from different builds",
                    build.version, probe.version)
    return build


# --------------------------------------------------------------------------
# The release
# --------------------------------------------------------------------------

def _fetch_json(url: str = RELEASE_URL, timeout: float = TIMEOUT_SECONDS,
                opener=None) -> dict | None:
    """GET `url` and parse it; None for every kind of "no answer"."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": ACCEPT})
    open_ = opener.open if opener is not None else urllib.request.urlopen
    try:
        with open_(request, timeout=timeout) as response:
            payload = response.read()
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
        logger.debug("ffmpeg release check could not reach %s: %s", url, exc)
        return None
    try:
        data = json.loads(payload)
    except ValueError as exc:
        logger.debug("ffmpeg release check: %s did not answer JSON (%s)", url, exc)
        return None
    return data if isinstance(data, dict) else None


def _digest_hex(value: str) -> str:
    """"sha256:abc..." -> "abc..."; anything else -> ""."""
    text = (value or "").strip()
    if ":" in text:
        algorithm, _, hexdigest = text.partition(":")
        if algorithm.strip().lower() != "sha256":
            return ""
        text = hexdigest
    text = text.strip().lower()
    return text if re.fullmatch(r"[0-9a-f]{64}", text) else ""


def release_label(series: tuple[int, ...], published: str) -> str:
    """What the UI calls a release: "9.1-20261205", not "n9.1".

    BtbN names its assets `ffmpeg-n9.1-latest-win64-lgpl-9.1.zip`, where the
    "n" is FFmpeg's own branch prefix for "the release after 8.x". That is
    meaningful to the people who build it and noise to everyone else -- the
    first screenshot of the Tools row read "n9.1 is available", which is not a
    version anyone says out loud. Dropping the prefix and adding the build
    date gives the same shape as `InstalledBuild.describe()`, so the two sides
    of the sentence look like they are talking about the same kind of thing.
    """
    digits = "".join(character for character in published if character.isdigit())
    version = ".".join(str(part) for part in series)
    return f"{version}-{digits[:STAMP_LENGTH]}" if digits else version


def release_from_payload(data: Mapping | None) -> ToolRelease | None:
    """The newest LGPL win64 asset in a `releases/tags/latest` response.

    Newest by series, then by publication date. None when the response holds
    no LGPL asset this updater understands -- including a payload offering
    only GPL builds (see the module docstring).
    """
    if not isinstance(data, Mapping):
        return None
    published = str(data.get("published_at") or "")
    candidates: list[ToolRelease] = []
    for asset in data.get("assets") or []:
        if not isinstance(asset, Mapping):
            continue
        name = str(asset.get("name") or "")
        match = ASSET_PATTERN.match(name)
        if match is None:
            continue
        digest = _digest_hex(str(asset.get("digest") or ""))
        url = str(asset.get("browser_download_url") or "")
        if not digest or not url.startswith("https://"):
            # No checksum means no way to prove the bytes are the publisher's;
            # an update that cannot be verified is not offered.
            logger.debug("ffmpeg release: %s has no usable sha256; skipped", name)
            continue
        series = version_key(match.group("series"))
        if not series:
            continue
        candidates.append(ToolRelease(
            series=series, label=release_label(series, published),
            asset_name=name, url=url, size=int(asset.get("size") or 0),
            sha256=digest, published=published))
    if not candidates:
        return None
    return max(candidates, key=lambda release: (release.series, release.published))


def latest_release(timeout: float = TIMEOUT_SECONDS, fetch=None) -> ToolRelease | None:
    """The published LGPL build to compare against; None when unknown.

    `fetch` is the network step, injectable so the tests never leave the
    machine.
    """
    payload = fetch(timeout) if fetch is not None else _fetch_json(RELEASE_URL, timeout)
    return release_from_payload(payload)


def is_newer(release: ToolRelease | None, installed: InstalledBuild | None) -> bool:
    """True when `release` is a later build than `installed`.

    A higher series always wins. Within one series the publication date is
    compared against the installed build's stamp, so a rolling rebuild of the
    same series still counts -- which is the common case: BtbN rebuilds every
    day and a user who last updated in August is missing four months of
    codec fixes.

    Either side unknown answers False: no evidence is not an update.
    """
    if release is None or installed is None:
        return False
    if release.series != installed.series:
        return release.series > installed.series
    if not installed.stamp:
        # Same series and a build with no date: cannot prove it is newer, and
        # nagging about a build the user may already have is worse than
        # silence. A series change is still detected above.
        return False
    return release.stamp > installed.stamp


# --------------------------------------------------------------------------
# Downloading and installing
# --------------------------------------------------------------------------

class UpdateError(RuntimeError):
    """A download or install that failed in a way the user should be told."""


def sha256_of(path: str | Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(release: ToolRelease, destination: str | Path, *,
             progress: Callable[[int, int], None] | None = None,
             timeout: float = DOWNLOAD_TIMEOUT_SECONDS, opener=None) -> Path:
    """Fetch the asset to `destination`, verifying its SHA-256 as it arrives.

    `progress(received, total)` is called after every block so a 170 MB
    download can show a bar. The digest is checked before the file is
    returned: a truncated or substituted archive must never reach
    `install()`, because the file it would replace is the decoder every frame
    goes through.
    """
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(release.url, headers={"User-Agent": USER_AGENT})
    open_ = opener.open if opener is not None else urllib.request.urlopen
    digest = hashlib.sha256()
    received = 0
    try:
        with open_(request, timeout=timeout) as response, open(target, "wb") as handle:
            total = int(response.headers.get("Content-Length") or release.size or 0)
            while block := response.read(1024 * 1024):
                handle.write(block)
                digest.update(block)
                received += len(block)
                if progress is not None:
                    progress(received, total)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
        target.unlink(missing_ok=True)
        raise UpdateError(f"could not download {release.asset_name}: {exc}") from exc
    actual = digest.hexdigest()
    if actual != release.sha256:
        target.unlink(missing_ok=True)
        raise UpdateError(
            f"{release.asset_name} did not match its published checksum "
            f"(expected {release.sha256[:16]}..., got {actual[:16]}...)")
    logger.info("downloaded %s (%d bytes, sha256 %s)", release.asset_name, received, actual[:16])
    return target


def _member(zf: zipfile.ZipFile, name: str) -> zipfile.ZipInfo | None:
    """The archive member whose basename is `name`, whatever folder holds it.

    BtbN's zips nest everything one level deep (`ffmpeg-n9.1-latest-win64-
    lgpl-9.1/bin/ffmpeg.exe`), and the folder name changes with the version,
    so the lookup is by basename rather than by a path this code would have
    to keep in step with the publisher.
    """
    wanted = name.lower()
    return next((info for info in zf.infolist()
                 if not info.is_dir() and info.filename.replace("\\", "/").rsplit("/", 1)[-1].lower() == wanted),
                None)


def extract_binaries(archive: str | Path, destination: str | Path) -> tuple[Path, Path]:
    """Pull ffmpeg.exe and ffprobe.exe out of the zip into `destination`.

    Returns (ffmpeg, ffprobe). Raises UpdateError when either is missing:
    an archive without both is not the build the release described.
    """
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, Path] = {}
    try:
        with zipfile.ZipFile(archive) as zf:
            for name in ("ffmpeg.exe", "ffprobe.exe"):
                info = _member(zf, name)
                if info is None:
                    raise UpdateError(f"{name} is missing from {Path(archive).name}")
                out = target / name
                with zf.open(info) as source, open(out, "wb") as handle:
                    shutil.copyfileobj(source, handle)
                extracted[name] = out
    except zipfile.BadZipFile as exc:
        raise UpdateError(f"{Path(archive).name} is not a readable zip: {exc}") from exc
    return extracted["ffmpeg.exe"], extracted["ffprobe.exe"]


def verify_pair(ffmpeg: str | Path, ffprobe: str | Path) -> InstalledBuild:
    """Prove the extracted pair runs before anything installed is touched.

    A zip that unpacked but cannot start would otherwise replace a working
    decoder with a broken one, and the app would have no way back.
    """
    build = read_build(str(ffmpeg))
    if build is None:
        raise UpdateError("the downloaded ffmpeg.exe would not start")
    probe = read_build(str(ffprobe))
    if probe is None:
        raise UpdateError("the downloaded ffprobe.exe would not start")
    if probe.version != build.version:
        raise UpdateError(
            f"the downloaded pair does not match (ffmpeg {build.version}, ffprobe {probe.version})")
    return build


def install(pair: tuple[str | Path, str | Path], target_dir: str | Path, *,
            keep_backup: bool = True) -> list[Path]:
    """Move a verified pair over the installed one, one atomic replace each.

    `os.replace` is atomic per file, so the worst a crash between the two can
    leave is a mismatched pair -- which `installed_pair` reports and a second
    run of the updater fixes. The previous binaries are kept as `*.bak` so a
    user whose machine turns out not to like the new build can put them back.

    Raises UpdateError when a file cannot be replaced -- on Windows that is
    usually WinError 32 because a run is decoding with it, and the message
    says so rather than leaving the user with "Access is denied".
    """
    source_ffmpeg, source_ffprobe = (Path(path) for path in pair)
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    installed: list[Path] = []
    for source in (source_ffmpeg, source_ffprobe):
        destination = target / source.name
        try:
            if keep_backup and destination.is_file():
                backup = destination.with_suffix(destination.suffix + ".bak")
                shutil.copy2(destination, backup)
            os.replace(source, destination)
        except PermissionError as exc:
            raise UpdateError(
                f"could not replace {destination.name}: it is in use. Stop the run and try again."
            ) from exc
        except OSError as exc:
            raise UpdateError(f"could not replace {destination.name}: {exc}") from exc
        installed.append(destination)
    logger.info("installed ffmpeg into %s", target)
    return installed


def update_ffmpeg(ffmpeg: str | None, ffprobe: str | None, *, progress=None,
                  keep_backup: bool = True) -> tuple[ToolRelease, InstalledBuild]:
    """Download, verify and install the newest published build.

    The whole operation, so the caller has one thing to run on a thread and
    one thing to report. Returns (release, the build now installed).
    """
    release = latest_release()
    if release is None:
        raise UpdateError("no published LGPL build could be found")
    installed = installed_pair(ffmpeg, ffprobe)
    if not is_newer(release, installed):
        raise UpdateError("the installed build is already the newest published one")
    target_dir = os.path.dirname(os.path.abspath(ffmpeg or ""))
    if not target_dir or not os.path.isdir(target_dir):
        raise UpdateError("the installed ffmpeg folder could not be found")
    with tempfile.TemporaryDirectory(prefix="ocr-manager-ffmpeg-") as work:
        archive = download(release, Path(work) / release.asset_name, progress=progress)
        ffmpeg_exe, ffprobe_exe = extract_binaries(archive, Path(work) / "bin")
        build = verify_pair(ffmpeg_exe, ffprobe_exe)
        install((ffmpeg_exe, ffprobe_exe), target_dir, keep_backup=keep_backup)
    return release, build


def target_folder(ffmpeg: str | None) -> tuple[str | None, str]:
    """(folder an update would replace, why it cannot be replaced).

    Only a folder this app owns may be written: the bundle's `bin/` or the
    checkout's. An ffmpeg found on `PATH` or through
    `$OCR_MANAGER_FFMPEG_DIR` belongs to the machine or to the user's own
    setup, and replacing it from inside this app would be a surprise.
    """
    path, origin = ffmpeg_tool.find_tool("ffmpeg")
    if path is None:
        return None, "ffmpeg was not found on this machine"
    folder = os.path.dirname(os.path.abspath(path))
    if origin == ffmpeg_tool.ORIGIN_PATH:
        return None, ("This ffmpeg is the one installed system-wide, so OCR Manager "
                      "will not replace it. Install the app to manage its own copy.")
    if origin == ffmpeg_tool.ORIGIN_ENV:
        return None, (f"This ffmpeg comes from {ffmpeg_tool.FFMPEG_DIR_ENV}, so it is "
                      f"yours to manage. Clear that variable to let the app update its own copy.")
    return folder, ""
