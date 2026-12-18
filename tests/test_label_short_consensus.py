"""Short labels and repeated below-threshold readings must not be discarded.

Measured before the fix: a 0.8 s label in a synthetic clip was read twice and
then dropped because phase 2 required three observations (about two seconds at
the old 0.5 s sample spacing). On test_video_2, the 3-character name plate 乔蚩光
was read six times at 0.68-0.77 -- below the 0.80 group floor, so every
reading was thrown away and only 3 of 4 labels were emitted. Conversely, pull
the 4K clip's label box geometry into pixels and note that the 99x41 PS5 logo
moving 15 px looked "static" under the old flat 50 px rule, while real 4K
plates with 25-30 px jitter are far larger. These unit tests pin those cases
without decoding video or loading a model.
"""
from __future__ import annotations

import numpy as np
import pytest

from videocr.label_scanner import LabelScanner


def _box(x: int, y: int, width: int, height: int) -> np.ndarray:
    return np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
                    dtype=np.float32)


def _scanner(min_duration=0.5, fps=25.0):
    return LabelScanner("unused.mp4", fps, 1920, 1080, 1000, None, None, None, None,
                        label_min_duration=min_duration, label_max_duration=5.0,
                        conf_threshold_min=80)


def _group(boxes, span=None):
    first = boxes[0]
    if span is None:
        span = 0.5 * (len(boxes) - 1) * 0.25
    observations = [(0.0 if i == 0 else 0.25 * i, box) for i, box in enumerate(boxes)]
    return {
        "observations": observations,
        "first_pts": observations[0][0],
        "last_pts": observations[-1][0],
        "encompassing_box": first,
    }


def test_short_min_duration_allows_two_observations_on_the_normal_grid():
    scanner = _scanner(min_duration=0.5, fps=25.0)
    # The normal 0.5 s grid stays in place: making it denser changed the
    # grouping of test_video_2. Two observations, not the old three (~1.0 s),
    # are enough for a 0.8 s label.
    assert scanner.SAMPLE_INTERVAL_SECONDS == pytest.approx(0.5)
    assert scanner.MIN_OBSERVATIONS == 2

    box = _box(100, 100, 80, 300)
    group = _group([box, box.copy()])
    assert scanner._filter_moving_groups([group]) == [group]

    # Keep the default (and test) 1 s setting at the old sampling rate.
    assert _scanner(min_duration=1.0).SAMPLE_INTERVAL_SECONDS == pytest.approx(0.5)

    # A minimum below the normal spacing needs a finer grid to fit two hits.
    finer = _scanner(min_duration=0.25, fps=25.0)
    frame_step = max(1, int(finer.fps * finer.SAMPLE_INTERVAL_SECONDS))
    assert frame_step / finer.fps <= 0.25 / 2


def test_one_observation_is_still_discarded():
    scanner = _scanner()
    group = _group([_box(100, 100, 80, 300)])
    assert scanner._filter_moving_groups([group]) == []


def test_a_sparse_two_observation_flicker_is_still_discarded():
    scanner = _scanner()
    box = _box(100, 100, 80, 300)
    sparse = {
        "observations": [(0.0, box), (2.0, box.copy())],
        "first_pts": 0.0,
        "last_pts": 2.0,
        "encompassing_box": box,
    }
    assert scanner._filter_moving_groups([sparse]) == []


def test_drift_limit_scales_with_box_size():
    scanner = _scanner()
    # PS5 logo geometry from test_video_3's false "LPSS" label: a 99x41 box
    # jumping 13 x, 15 y over the observation window is moving scene art.
    logo0 = _box(528, 409, 99, 41)
    logo1 = _box(528 + 13, 409 + 15, 99, 41)
    assert scanner._filter_moving_groups([_group([logo0, logo1])]) != []
    assert scanner._relative_position_is_stable(_group([logo0, logo1])) is False

    # A real 4K name plate box from test_video_2: 391x303 with a 9 px x and
    # 14 px y detector jitter is still a static overlay once compared with
    # its own size, despite exceeding the logo's pixel drift limit.
    sign0 = _box(691, 130, 391, 303)
    sign1 = _box(691 + 9, 130 + 14, 391, 303)
    group = _group([sign0, sign1])
    assert scanner._filter_moving_groups([group]) == [group]
    assert scanner._relative_position_is_stable(group) is True


def test_repeated_below_threshold_readings_are_rescued():
    scanner = _scanner()
    box = _box(700, 100, 80, 300)
    readings = [
        (0.0, "乔蚩光", 0.7165, box),
        (0.25, "乔蚩光", 0.7733, box),
        (0.50, "乔蚩光", 0.7483, box),
    ]
    segments = scanner._best_single_reading(readings, box)
    assert len(segments) == 1
    assert segments[0]["text"] == "乔蚩光"
    assert segments[0]["confidence"] == pytest.approx(sum(r[2] for r in readings) / 3)
    assert segments[0]["start_pts"] == 0.0
    assert segments[0]["end_pts"] == 0.50


def test_single_or_below_floor_reading_is_not_rescued():
    scanner = _scanner()
    box = _box(700, 100, 80, 300)
    assert scanner._best_single_reading([(0.0, "乔蚩光", 0.7165, box)], box) == []
    assert scanner._best_single_reading(
        [(0.0, "乔蚩光", 0.55, box), (0.25, "乔蚩光", 0.57, box)], box
    ) == []
    assert scanner._best_single_reading(
        [(0.0, "乔", 0.75, box), (0.25, "乔", 0.77, box)], box
    ) == []


def test_high_confidence_reading_still_wins_without_consensus():
    scanner = _scanner()
    box = _box(700, 100, 80, 300)
    readings = [
        (0.0, "正确文本", 0.93, box),
        (0.25, "正确文本", 0.70, box),
        (0.50, "误识别", 0.75, box),
    ]
    segments = scanner._best_single_reading(readings, box)
    assert [segment["text"] for segment in segments] == ["正确文本"]
