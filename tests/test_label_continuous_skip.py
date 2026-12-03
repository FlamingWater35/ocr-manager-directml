"""Tests for the phase 3 skip of continuous over-long clusters.

The rule has two halves and both are load-bearing:

  * over-long alone is NOT enough -- phase 4's outward scan can shorten a
    segment with gaps inside its span into the duration window, and skipping
    such a cluster loses a real label (measured: a 3.3 s label disappeared);
  * over-long AND near-continuous cannot be shortened, because there is no
    gap in the span for the scan to stop at, so its readings are discarded
    regardless.

The corpus that motivated this: a 1080p clip whose top-right corner
watermark is detected in 327 of 336 sampled frames and grouped into one span
covering the whole file -- 336 of phase 3's 401 samples, every reading
thrown away by phase 4's duration test.
"""
from __future__ import annotations

import pytest

from videocr.label_scanner import LabelScanner


def _scanner(tmp_path, *, min_duration=1.0, max_duration=5.0):
    return LabelScanner(
        str(tmp_path / "clip.mp4"), 30.0, 1920, 1080, 3000,
        None, None, None, None,
        label_min_duration=min_duration, label_max_duration=max_duration,
    )


def _cluster(first_pts, last_pts, observations):
    """A cluster dict shaped like the ones phase 2 hands to phase 3."""
    return [{
        "encompassing_box": None,
        "observations": [(first_pts + i, None) for i in range(observations)],
        "first_pts": first_pts,
        "last_pts": last_pts,
    }]


def _density(cluster, scanner):
    first = min(g["first_pts"] for g in cluster)
    last = max(g["last_pts"] for g in cluster)
    span = last - first
    samples = max(1, int(span / scanner.SAMPLE_INTERVAL_SECONDS) + 1)
    return sum(len(g["observations"]) for g in cluster) / samples


def test_the_watermark_density_is_above_the_skip_threshold(tmp_path):
    """The real numbers from the clip this was measured on."""
    scanner = _scanner(tmp_path)
    cluster = _cluster(0.0, 167.5, 327)
    samples = max(1, int(167.5 / scanner.SAMPLE_INTERVAL_SECONDS) + 1)

    assert samples == 336
    assert _density(cluster, scanner) == pytest.approx(327 / 336)
    assert _density(cluster, scanner) >= scanner.CONTINUOUS_MIN_DENSITY


def test_a_group_with_gaps_stays_below_the_skip_threshold(tmp_path):
    """The 11.5 s group that phase 4 shortened, and whose label would have
    been lost by a rule that skipped on span alone."""
    scanner = _scanner(tmp_path)
    cluster = _cluster(88.0, 99.5, 10)

    density = _density(cluster, scanner)
    assert density < scanner.CONTINUOUS_MIN_DENSITY


def test_the_threshold_sits_between_the_measured_cases(tmp_path):
    """0.973 (skipped) against 0.917 (kept) -- the constant must separate
    them, and 0.95 is the only round value in that gap."""
    scanner = _scanner(tmp_path)
    assert 0.917 < scanner.CONTINUOUS_MIN_DENSITY < 0.973


def test_a_short_cluster_is_never_skipped_however_dense(tmp_path):
    """Density alone is not the rule: a 4 s cluster is inside the window and
    must still be sampled."""
    scanner = _scanner(tmp_path)
    cluster = _cluster(42.5, 46.5, 9)

    assert 46.5 - 42.5 <= scanner.label_max_duration
    assert _density(cluster, scanner) >= scanner.CONTINUOUS_MIN_DENSITY
    # The span test is what keeps it, so assert that half explicitly.
    assert not (46.5 - 42.5 > scanner.label_max_duration)


def test_the_skip_needs_both_conditions(tmp_path):
    """Restated as the predicate phase 3 uses, over all four combinations."""
    scanner = _scanner(tmp_path)
    over_long = _cluster(0.0, 20.0, 41)      # 21 samples, density 1.0
    short = _cluster(0.0, 4.0, 9)            # 9 samples, density 1.0
    gappy = _cluster(0.0, 20.0, 8)           # 21 samples, density 0.38

    def skipped(cluster):
        first = min(g["first_pts"] for g in cluster)
        last = max(g["last_pts"] for g in cluster)
        span = last - first
        if span <= scanner.label_max_duration:
            return False
        return _density(cluster, scanner) >= scanner.CONTINUOUS_MIN_DENSITY

    assert skipped(over_long) is True
    assert skipped(short) is False
    assert skipped(gappy) is False
