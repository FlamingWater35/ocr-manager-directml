"""The ffmpeg updater's domain logic: what it reads, and what it offers.

Why this file exists
    The row in Folder settings had tests, but they built `ToolRelease` objects
    by hand -- so when the row printed "n9.1 is available", every test passed
    and the defect went out. `release_label` is the function that decides what
    a release is called, and it had no test at all. This file covers the
    decisions `core.ffmpeg_update` makes from a payload and from a build:
    which release is newest, which is newer than what is installed, and what
    either is called.

    No network: `latest_release(fetch=...)` takes the request as an argument
    for exactly this, and every payload here is a literal.

What is pinned, and why
    * A release is called "9.1-20261205", the same shape as the installed
      build's "8.1.2-20260831". The asset's own "n9.1" is FFmpeg's branch
      prefix, not a version anyone says out loud.
    * Only `-lgpl-` static win64 zips are candidates: the bundled build is
      LGPL, `-master-` is a nightly, and `-shared-` is a second DLL set this
      app does not ship.
    * An asset with no digest is never offered -- an update that cannot be
      verified is not an update.
    * A build with no stamp (a plain distro ffmpeg) is never offered a
      replacement on a guess.
"""
from __future__ import annotations

import pytest

from core.ffmpeg_update import (
    ASSET_PATTERN,
    InstalledBuild,
    ToolRelease,
    is_newer,
    parse_version_line,
    release_from_payload,
    release_label,
    series_of,
    version_key,
)


def asset(name: str, digest: str | None = "sha256:" + "ab" * 32, size: int = 178_511_217) -> dict:
    payload = {"name": name, "size": size,
               "browser_download_url": f"https://example.invalid/{name}"}
    if digest is not None:
        payload["digest"] = digest
    return payload


def payload(*assets: dict, published: str = "2026-12-05T13:49:52Z") -> dict:
    return {"published_at": published, "assets": list(assets)}


def installed(version: str = "8.1.2", stamp: str = "20260831") -> InstalledBuild:
    return InstalledBuild(version=version, series=series_of(version), stamp=stamp,
                          path="bin/ffmpeg.exe")


# --------------------------------------------------------------------------
# What a release is called
# --------------------------------------------------------------------------

def test_a_release_is_named_the_way_an_installed_build_is():
    """The defect this covers: the row read "n9.1 is available" beside
    "ffmpeg 8.1.2-20260831 is installed", two different shapes for the same
    kind of thing. The "n" is FFmpeg's branch prefix, not a version."""
    assert release_label((9, 1), "2026-12-05T13:49:52Z") == "9.1-20261205"
    assert release_label((8, 1), "2026-08-31T13:27:00Z") == "8.1-20260831"
    assert installed().describe() == "8.1.2-20260831"


def test_a_release_without_a_publication_date_keeps_just_the_version():
    assert release_label((9, 1), "") == "9.1"
    assert release_label((9, 1), "not a date") == "9.1"


def test_the_label_never_starts_with_the_branch_prefix():
    for series in ((8, 1), (9, 1), (10, 0)):
        label = release_label(series, "2026-12-05T13:49:52Z")
        assert not label.startswith("n"), label
        assert label[0].isdigit(), label


# --------------------------------------------------------------------------
# Reading a payload
# --------------------------------------------------------------------------

def test_the_newest_series_wins_over_an_older_one_listed_first():
    """BtbN lists 8.1, 9.1 and master in one release; the newest series is the
    update, wherever it sits in the asset list."""
    data = payload(
        asset("ffmpeg-n8.1-latest-win64-lgpl-8.1.zip"),
        asset("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip"),
        asset("ffmpeg-master-latest-win64-lgpl.zip"),
    )
    release = release_from_payload(data)
    assert release is not None
    assert release.series == (9, 1)
    assert release.label == "9.1-20261205"
    assert release.asset_name == "ffmpeg-n9.1-latest-win64-lgpl-9.1.zip"


def test_the_master_nightly_is_never_offered():
    """A nightly is not a release: it is rebuilt daily and can be older than
    the stable branch it sits above."""
    data = payload(asset("ffmpeg-master-latest-win64-lgpl.zip"))
    assert release_from_payload(data) is None


def test_a_gpl_asset_is_never_offered():
    """The bundled build is LGPL and the installer's licence says so. Swapping
    it for a GPL build would change terms nobody agreed to."""
    data = payload(asset("ffmpeg-n9.1-latest-win64-gpl-9.1.zip"))
    assert release_from_payload(data) is None


def test_a_shared_build_is_never_offered():
    """`-shared-` is a second set of DLLs the app does not ship beside its
    static ffmpeg.exe; installing it would be a different product."""
    data = payload(asset("ffmpeg-n9.1-latest-win64-lgpl-shared-9.1.zip"))
    assert release_from_payload(data) is None


def test_an_asset_without_a_digest_is_skipped():
    """An update that cannot be verified is not an update."""
    data = payload(
        asset("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip", digest=None),
        asset("ffmpeg-n8.1-latest-win64-lgpl-8.1.zip"),
    )
    release = release_from_payload(data)
    assert release is not None
    assert release.series == (8, 1), "the unverifiable 9.1 was offered anyway"


def test_a_digest_that_is_not_a_sha256_is_skipped():
    for bad in ("md5:" + "ab" * 32, "sha256:nothex", "sha256:" + "ab" * 31, ""):
        assert release_from_payload(
            payload(asset("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip", digest=bad))) is None, bad


def test_a_download_url_that_is_not_https_is_skipped():
    """The bytes are replaced on disk; a plain-http fetch of them is not worth
    the digest check it would then rely on."""
    data = payload(asset("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip"))
    data["assets"][0]["browser_download_url"] = "http://example.invalid/a.zip"
    assert release_from_payload(data) is None


def test_a_payload_that_is_not_a_mapping_is_not_a_crash():
    for nothing in (None, [], "nonsense", 0):
        assert release_from_payload(nothing) is None


def test_an_empty_release_is_not_an_update():
    assert release_from_payload(payload()) is None
    assert release_from_payload({"assets": []}) is None


def test_the_sha256_is_stored_without_its_prefix():
    release = release_from_payload(payload(asset("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip")))
    assert release is not None
    assert release.sha256 == "ab" * 32
    assert not release.sha256.startswith("sha256:")


def test_the_asset_pattern_matches_exactly_the_names_btbn_publishes():
    """The real names, from the release payload; a pattern that drifts would
    silently stop finding updates."""
    matches = [
        "ffmpeg-n9.1-latest-win64-lgpl-9.1.zip",
        "ffmpeg-n8.1-latest-win64-lgpl-8.1.zip",
    ]
    misses = [
        "ffmpeg-n9.1-latest-win64-gpl-9.1.zip",
        "ffmpeg-n9.1-latest-win64-lgpl-shared-9.1.zip",
        "ffmpeg-master-latest-win64-lgpl.zip",
        "checksums.sha256",
    ]
    for name in matches:
        assert ASSET_PATTERN.match(name) is not None, name
    for name in misses:
        assert ASSET_PATTERN.match(name) is None, name


# --------------------------------------------------------------------------
# Is it newer than what is installed?
# --------------------------------------------------------------------------

def test_a_higher_series_is_always_newer():
    release = ToolRelease(series=(9, 1), label="9.1-20261205", asset_name="a.zip",
                          url="https://example.invalid/a.zip", size=1,
                          sha256="ab" * 32, published="2026-12-05T13:49:52Z")
    assert is_newer(release, installed("8.1.2", "20261205"))
    assert not is_newer(release, installed("9.1.0", "20261231"))


def test_within_a_series_the_build_date_decides():
    older = ToolRelease(series=(8, 1), label="8.1-20260101", asset_name="a.zip",
                        url="https://example.invalid/a.zip", size=1,
                        sha256="ab" * 32, published="2026-01-01T00:00:00Z")
    assert is_newer(older, installed("8.1.2", "20260101")) is False
    assert is_newer(older, installed("8.1.2", "20251231")) is True


def test_within_a_series_a_build_without_a_stamp_is_not_offered_a_replacement():
    """Same series, no build date: there is nothing to compare, and nagging
    about a build the user may already have is worse than silence.

    A *series* change is still detected without a stamp -- see the test above:
    8.1 -> 9.1 is newer whatever the dates say.
    """
    release = ToolRelease(series=(8, 1), label="8.1-20261205", asset_name="a.zip",
                          url="https://example.invalid/a.zip", size=1,
                          sha256="ab" * 32, published="2026-12-05T13:49:52Z")
    assert is_newer(release, installed("8.1.2", "")) is False
    # But a higher series is still an update with no stamp to compare.
    higher = ToolRelease(series=(9, 1), label="9.1-20261205", asset_name="a.zip",
                         url="https://example.invalid/a.zip", size=1,
                         sha256="ab" * 32, published="2026-12-05T13:49:52Z")
    assert is_newer(higher, installed("8.1.2", "")) is True


def test_no_release_or_no_installed_build_is_never_an_update():
    release = ToolRelease(series=(9, 1), label="9.1-20261205", asset_name="a.zip",
                          url="https://example.invalid/a.zip", size=1,
                          sha256="ab" * 32, published="2026-12-05T13:49:52Z")
    assert is_newer(None, installed()) is False
    assert is_newer(release, None) is False


# --------------------------------------------------------------------------
# Reading a build
# --------------------------------------------------------------------------

def test_a_btbn_version_line_gives_its_version_and_build_date():
    line = ("ffmpeg version n8.1.2-50-g1a748fe2cd-20260831 Copyright (c) 2000-2026 "
            "the FFmpeg developers")
    assert parse_version_line(line) == ("8.1.2", "20260831")


def test_a_plain_version_line_has_no_build_date():
    assert parse_version_line("ffmpeg version 6.1.1 Copyright (c) 2000-2023") == ("6.1.1", "")


def test_a_line_that_is_not_a_version_line_is_not_guessed_at():
    for text in ("", "N-112233-gabcdef", "not ffmpeg at all", "ffmpeg version"):
        assert parse_version_line(text) is None, text


def test_a_version_key_orders_numerically_not_lexically():
    """The defect a string comparison would have: "8.10" < "8.9" lexically."""
    assert version_key("8.10") > version_key("8.9")
    assert version_key("n9.1") == (9, 1)
    assert version_key("8.1.2") == (8, 1, 2)
    assert version_key("") == ()
    assert version_key("nonsense") == ()


def test_the_series_is_the_first_two_parts():
    assert series_of("8.1.2") == (8, 1)
    assert series_of("9.1") == (9, 1)
    assert series_of("10.0.1") == (10, 0)


# --------------------------------------------------------------------------
# The release object
# --------------------------------------------------------------------------

def test_a_release_describes_itself_with_its_label():
    release = release_from_payload(payload(asset("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip")))
    assert release is not None
    assert release.describe() == release.label == "9.1-20261205"
    assert release.stamp == "20261205"
