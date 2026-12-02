import subprocess

import cv2
import numpy as np
import pytest

from core import ffmpeg as ffmpeg_tool
from core.detect import crop


def _poly(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


FRAME = (1920, 1080)  # width, height


def test_union_covers_a_two_line_subtitle():
    one_line = [_poly(400, 980, 1500, 1030)]
    two_line = [_poly(400, 920, 1500, 970), _poly(400, 980, 1500, 1030)]
    box = crop.aggregate_box([one_line, two_line], FRAME, band_frac=0.55, settings=None)
    x, y, w, h = box
    assert y <= 920, "union must reach the upper line"
    assert y + h >= 1030, "union must reach the lower line"


def test_tightest_single_frame_would_have_clipped():
    one_line = [_poly(400, 980, 1500, 1030)]
    box_single = crop.aggregate_box([one_line], FRAME, band_frac=0.55, settings=None)
    two_line = [_poly(400, 920, 1500, 970), _poly(400, 980, 1500, 1030)]
    box_union = crop.aggregate_box([one_line, two_line], FRAME, band_frac=0.55, settings=None)
    assert box_union[3] > box_single[3]


def test_width_is_the_configured_fraction_and_centred():
    box = crop.aggregate_box([[_poly(400, 980, 1500, 1030)]], FRAME, 0.55, None)
    x, _, w, _ = box
    assert w == int(FRAME[0] * 0.70)
    assert x == (FRAME[0] - w) // 2


def test_minimum_height_floor_is_applied():
    tiny = [[_poly(900, 1000, 1000, 1004)]]
    _, _, _, h = crop.aggregate_box(tiny, FRAME, 0.55, None)
    assert h >= int(FRAME[1] * 0.05)


def test_ceiling_rejects_an_absurd_box():
    huge = [[_poly(100, 600, 1800, 1070)]]
    assert crop.aggregate_box(huge, FRAME, 0.55, None) is None


def test_no_polys_returns_none():
    assert crop.aggregate_box([[], []], FRAME, 0.55, None) is None


def test_static_content_across_all_frames_is_rejected_as_a_watermark():
    # An identical box in every frame is a logo, not a subtitle.
    same = _poly(1600, 1000, 1850, 1040)
    box = crop.aggregate_box([[same], [same], [same], [same], [same]], FRAME, 0.55, None)
    assert box is None


def test_padding_is_applied_before_the_floor():
    # Pins the exact padded value (56px) as distinct from the unpadded
    # value (54px, which happens to equal the 5%-of-1080 floor and so
    # would pass this same input even with padding deleted entirely).
    box = crop.aggregate_box([[_poly(400, 980, 1500, 1030)]], FRAME, 0.55, None)
    assert box == (288, 977, 1344, 56)


def test_watermark_five_vad_minimum_spaced_picks_is_not_confirmed_static():
    # vad.probe_times() guarantees only 0.75s minimum separation between
    # picks (_PEAK_MIN_SEPARATION_SEC), so 5 chronological picks can span
    # as little as (5-1)*0.75 = 3.0s -- well under WATERMARK_MIN_SPAN_SEC
    # (label_max_duration + margin, 6.0s by default). This is precisely
    # the boundary a prior version of this rule got wrong: it must NOT be
    # confirmed as static content, and the box must still be returned.
    same = _poly(1600, 1000, 1850, 1040)
    polys_per_frame = [[same]] * 5
    times = [10.0, 10.75, 11.5, 12.25, 13.0]
    assert times[-1] - times[0] < crop.WATERMARK_MIN_SPAN_SEC

    _union, _agreed, status, _position_flag = crop._union_extent(polys_per_frame, FRAME[1], 0.55, times)
    assert status == "uncertain"
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is not None


def test_watermark_three_minimum_spaced_picks_is_not_silently_accepted():
    # 3 identical-extent picks at minimum VAD spacing span only 1.5s --
    # too little evidence to confirm a watermark, but also too little to
    # silently wave through as an ordinary clean detection: it must carry
    # the "could not judge" status/flag rather than either extreme.
    same = _poly(1600, 1000, 1850, 1040)
    polys_per_frame = [[same]] * 3
    times = [10.0, 10.75, 11.5]

    _union, _agreed, status, _position_flag = crop._union_extent(polys_per_frame, FRAME[1], 0.55, times)
    assert status == "uncertain"
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is not None


def test_watermark_wide_span_is_still_confirmed_and_rejected():
    # A genuine watermark sampled across a span no single subtitle could
    # plausibly last must still be rejected -- the fix for the false
    # positive/negative boundaries must not have gutted the rule entirely.
    same = _poly(1600, 1000, 1850, 1040)
    polys_per_frame = [[same]] * 5
    times = [10.0, 30.0, 50.0, 70.0, 90.0]  # span 80s
    assert times[-1] - times[0] >= crop.WATERMARK_MIN_SPAN_SEC

    _union, _agreed, status, _position_flag = crop._union_extent(polys_per_frame, FRAME[1], 0.55, times)
    assert status == "confirmed"
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is None


def test_convergence_captures_a_two_line_subtitle_regardless_of_probe_order(monkeypatch):
    """Regression test for the round-2 fix's own regression: _spread_order()
    reorders which candidates get probed first, and with a fixed hit-count
    stop (PROBE_BATCH_SIZE == STOP_HITS == 5), whichever batch happened to
    land first -- content-blind -- became the ENTIRE contributing set.

    10 candidate timestamps t=0..9, exactly one (t=3) carries a two-line
    subtitle, the rest single-line. _spread_order(range(10))'s first batch
    is [0, 9, 4, 2, 6] -- confirmed by direct computation, and matching the
    reviewer's own reproduction -- which excludes t=3 entirely and, under
    the old fixed-count stop, would resolve as a confident one-line box
    with agreed=5 and flagged=None: the second line silently dropped. The
    union must capture the two-line extent regardless of which batch t=3
    lands in.
    """
    one_line = [_poly(400, 980, 1500, 1030)]
    two_line = [_poly(400, 920, 1500, 970), _poly(400, 980, 1500, 1030)]
    times_all = [float(t) for t in range(10)]

    assert crop._spread_order(times_all)[:5] == [0.0, 9.0, 4.0, 2.0, 6.0], (
        "test assumes this exact first batch -- if _spread_order()'s "
        "algorithm changes, update or re-derive this expectation"
    )

    last_chunk_times: list[float] = []

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        # Identity geometry: crop==out, no offset, so _map_poly_to_full_frame
        # passes the canned polys through unchanged for simple assertions.
        last_chunk_times[:] = times
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
        return pairs, geometry

    class FakeEngine:
        def predict(self, frames):
            results = []
            for t in last_chunk_times:
                polys = two_line if t == 3.0 else one_line
                results.append({"dt_scores": [1.0] * len(polys), "dt_polys": polys})
            return results

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)

    polys_per_frame, sample_pts, raw_hits, frame_times = crop._run_round(
        "dummy.mp4", times_all, FakeEngine(), band_frac=0.55, consensus=None,
        frame_size=FRAME, settings=None,
    )
    assert 3.0 in sample_pts, "the batch containing the two-line subtitle must actually get probed"

    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=frame_times)
    assert box is not None
    x, y, w, h = box
    assert y <= 920, "union must still reach the upper line even though its batch arrived second"
    assert y + h >= 1030, "union must still reach the lower line"


def test_repositioned_subtitle_does_not_silently_vanish():
    """Round-5 regression: Y-centre-based outlier rejection (round 4)
    could drop a subtitle legitimately repositioned to avoid on-screen
    graphics, since it's a Y-centre-position minority indistinguishable
    from noise by that signal alone. Baseline (bottom-edge) clustering
    must either include it (if enough samples support it) or discard it
    with an explicit flag -- never silently."""
    normal = _poly(400, 980, 1500, 1030)        # baseline (bottom edge) 1030
    repositioned = _poly(400, 650, 1500, 700)   # baseline 700 -- still in-band (centre 675 >= 594)
    polys_per_frame = [[normal]] * 9 + [[repositioned]]
    times = [float(t) for t in range(10)]

    union, agreed, watermark_status, position_flag = crop._union_extent(
        polys_per_frame, FRAME[1], 0.55, times,
    )
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)

    assert box is not None, "the dominant (normal) cluster alone must still produce a valid box"
    if position_flag is not None and crop.FLAG_OUTLIER_DISCARDED in position_flag:
        pass  # discarded, but flagged -- acceptable per the ruling
    else:
        # included: the union must actually reach the repositioned instance
        assert union[1] <= 650, f"repositioned instance silently excluded: {union}"
        assert position_flag is not None, "inclusion of a second cluster must still be flagged"
        assert crop.FLAG_MULTIPLE_POSITIONS in position_flag


def test_two_noise_detections_do_not_let_the_noise_pair_decide_the_baseline():
    """2 detections that happen to cluster together at a shared (noise)
    baseline must not out-vote 1 genuine hit just by being a 2-vs-1
    majority at this tiny a sample size -- BASELINE_CLUSTER_MIN_DOMINANT_SIZE
    gates confident exclusion on requiring the SAME baseline to recur at
    least that many times, not just "most of what's been seen so far"."""
    noise1 = _poly(300, 850, 500, 900)    # baseline 900
    noise2 = _poly(1300, 860, 1500, 910)  # baseline 910 -- clusters with noise1 (within tolerance)
    genuine = _poly(400, 980, 1500, 1030)  # baseline 1030 -- its own cluster, size 1
    polys_per_frame = [[noise1], [noise2], [genuine]]
    times = [1.0, 2.0, 3.0]

    union, agreed, watermark_status, position_flag = crop._union_extent(
        polys_per_frame, FRAME[1], 0.55, times,
    )
    assert union is not None
    assert union[3] >= 1030, f"the noise pair (only 2 members) must not decide the baseline: {union}"

    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is not None
    x, y, w, h = box
    assert y + h >= 1030


def test_two_line_frame_is_admitted_once_baseline_clustering_is_active():
    """Once there's enough data for baseline clustering's dominant-size
    gate to activate (>=BASELINE_CLUSTER_MIN_DOMINANT_SIZE), a genuine
    two-line frame sharing the SAME baseline as one-line frames from the
    same track must still be admitted by construction -- clustering by
    bottom edge doesn't care that its top edge differs."""
    one_line = [_poly(400, 980, 1500, 1030)]   # baseline 1030
    two_line = [_poly(400, 920, 1500, 970), _poly(400, 980, 1500, 1030)]  # per-frame union also baseline 1030
    polys_per_frame = [one_line] * 8 + [two_line]
    times = [float(t) for t in range(9)]

    union, agreed, watermark_status, position_flag = crop._union_extent(
        polys_per_frame, FRAME[1], 0.55, times,
    )
    assert union is not None
    assert union[1] <= 920, "the two-line frame's upper line must be admitted into the dominant cluster"
    assert position_flag is None, "sharing one baseline leaves nothing else to flag"

    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is not None
    x, y, w, h = box
    assert y <= 920
    assert y + h >= 1030


def test_discarding_does_not_shorten_probing_relative_to_unfiltered_union(monkeypatch):
    """The convergence stop (see _run_round()) must read the RAW,
    unfiltered union -- baseline clustering only runs once, afterward, in
    _union_extent()/aggregate_box(). If clustering ran inside the probing
    loop instead, discarding an outlier before the convergence check could
    make the FILTERED union look stable while the RAW union was still
    changing, stopping probing early -- exactly what a re-reviewer
    demonstrated against an earlier version of this file.

    Runs the real _run_round() twice, identical except one probe's canned
    detection is an outlier far from the rest: the outlier run must use
    at least as many probes as the no-outlier run, since its contribution
    to the raw union can only ever extend convergence, never shorten it.
    """
    normal = _poly(400, 980, 1500, 1030)
    outlier = _poly(300, 650, 500, 700)
    times_all = [float(t) for t in range(25)]
    outlier_time = 9.0  # lands in the 2nd batch under _spread_order(range(25))

    def run(with_outlier):
        last_chunk_times: list[float] = []

        def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
            last_chunk_times[:] = times
            pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
            geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
            return pairs, geometry

        class FakeEngine:
            def predict(self, frames):
                results = []
                for t in last_chunk_times:
                    is_outlier = with_outlier and t == outlier_time
                    polys = [outlier] if is_outlier else [normal]
                    results.append({"dt_scores": [1.0], "dt_polys": polys})
                return results

        monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)
        _polys, sample_pts, _raw_hits, _frame_times = crop._run_round(
            "dummy.mp4", times_all, FakeEngine(), band_frac=0.55, consensus=None,
            frame_size=FRAME, settings=None,
        )
        return sample_pts

    without_outlier = run(with_outlier=False)
    with_outlier = run(with_outlier=True)

    assert outlier_time in with_outlier, "the batch containing the outlier must actually get probed"
    # Strict `>`, not `>=`: a mutant that filters before the convergence
    # check again makes both runs converge identically (15 vs 15),
    # trivially satisfying `>=` while reintroducing the exact regression
    # this test is named for. Current code: 15 without the outlier, 20
    # with it -- genuinely more, not merely "not fewer".
    assert len(with_outlier) > len(without_outlier), (
        f"discarding-eligible evidence failed to extend probing: "
        f"{len(with_outlier)} probes with the outlier vs {len(without_outlier)} without"
    )


def test_second_cluster_with_multiple_members_is_included():
    """Guard against a mutant that discards every non-dominant cluster
    with a flag regardless of size: a second cluster with >=2 members,
    recurring at a baseline far enough from the dominant cluster that it
    could not qualify as an "adjacent singleton" either, is substantial
    evidence of a genuinely repositioned subtitle and MUST be included,
    not merely "possibly" included."""
    normal = _poly(400, 980, 1500, 1030)         # baseline 1030, line height 50, dominant (8 members)
    repositioned = _poly(400, 850, 1500, 900)    # baseline 900 -- gap to dominant top (980) is 80px,
                                                  # >1 line height (50px), so NOT eligible via adjacency;
                                                  # only the >=2-member rule can admit it here
    polys_per_frame = [[normal]] * 8 + [[repositioned]] * 2
    times = [float(t) for t in range(10)]

    union, agreed, watermark_status, position_flag = crop._union_extent(
        polys_per_frame, FRAME[1], 0.55, times,
    )
    assert union is not None
    assert union[1] <= 850, f"a second cluster with >=2 members must be included: {union}"
    assert position_flag is not None
    assert crop.FLAG_MULTIPLE_POSITIONS in position_flag

    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is not None


def test_consensus_relaxes_convergence_but_never_stops_on_hit_count(monkeypatch):
    """Round-6 fix 1, reproducing the reviewer's exact scenario: 10
    candidates, a two-line subtitle only at t=3 (which _spread_order()
    places in the 2nd batch, not the 1st -- see
    test_convergence_captures_a_two_line_subtitle_regardless_of_probe_order),
    consensus set to match the ONE-LINE shape. The old consensus fast
    path stopped after a single batch (5 probes) the moment raw_hits
    reached 2 and a provisional one-line box matched consensus -- zero
    stability confirmed, and using a box that had already been through
    baseline clustering rather than the raw evidence. Must now use the
    same probe count and produce the same box as the no-consensus case.
    """
    def one_line_for(t):
        # Varying width per probe (like different dialogue lines) avoids
        # the watermark check's "identical extent everywhere" trigger,
        # without changing the subtitle's Y-position at all.
        w = 300 + int(t) * 37 % 400
        x0 = 400 + int(t) * 13 % 200
        return [_poly(x0, 980, x0 + w, 1030)]

    two_line = [_poly(400, 920, 1500, 970), _poly(400, 980, 1500, 1030)]
    times_all = [float(t) for t in range(10)]
    consensus = [(977.0 / 1080, 56.0 / 1080)] * 3  # matches the one-line shape

    last_chunk_times: list[float] = []

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        last_chunk_times[:] = times
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
        return pairs, geometry

    class FakeEngine:
        def predict(self, frames):
            results = []
            for t in last_chunk_times:
                polys = two_line if t == 3.0 else one_line_for(t)
                results.append({"dt_scores": [1.0] * len(polys), "dt_polys": polys})
            return results

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)
    polys_per_frame, sample_pts, raw_hits, frame_times = crop._run_round(
        "dummy.mp4", times_all, FakeEngine(), band_frac=0.55, consensus=consensus,
        frame_size=FRAME, settings=None,
    )
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=frame_times)

    assert len(sample_pts) > 5, "must not stop after a single batch on hit count alone"
    assert 3.0 in sample_pts, "the batch containing the two-line subtitle must actually get probed"
    assert box is not None
    x, y, w, h = box
    assert y <= 920, "the two-line subtitle's upper line must not be clipped"
    assert y + h >= 1030


def test_consensus_stop_reads_the_unfiltered_union_not_a_clustered_box(monkeypatch):
    """Round-6 fix 1, reproducing the reviewer's second scenario: the
    first batch of 5 holds 4 one-line frames and 1 upper-line-only frame
    (a singleton, non-adjacent under a mutant / an earlier version of
    baseline clustering that discarded it outright). Consensus set to
    match the one-line shape. Evaluating the consensus check through
    aggregate_box() (which clusters) sees only the 4 one-line frames and
    stops after 5 probes with the upper line clipped; evaluating it on
    the raw union catches the mismatch (the raw union is taller than
    consensus expects) and keeps probing.
    """
    def one_line_for(t):
        w = 300 + int(t) * 37 % 400
        x0 = 400 + int(t) * 13 % 200
        return [_poly(x0, 980, x0 + w, 1030)]

    upper_only = [_poly(400, 920, 1500, 970)]
    times_all = [float(t) for t in range(10)]
    outlier_time = 4.0  # lands in the 1st batch under _spread_order(range(10)) == [0,9,4,2,6,...]
    consensus = [(977.0 / 1080, 56.0 / 1080)] * 3

    last_chunk_times: list[float] = []

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        last_chunk_times[:] = times
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
        return pairs, geometry

    class FakeEngine:
        def predict(self, frames):
            results = []
            for t in last_chunk_times:
                polys = upper_only if t == outlier_time else one_line_for(t)
                results.append({"dt_scores": [1.0] * len(polys), "dt_polys": polys})
            return results

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)
    polys_per_frame, sample_pts, raw_hits, frame_times = crop._run_round(
        "dummy.mp4", times_all, FakeEngine(), band_frac=0.55, consensus=consensus,
        frame_size=FRAME, settings=None,
    )
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=frame_times)

    assert len(sample_pts) > 5, "must not stop after a single batch on a clustered provisional box"
    assert box is not None
    x, y, w, h = box
    assert y <= 920, "the upper-line-only frame must not be clipped from the final box"
    assert y + h >= 1030


def test_consensus_never_relaxes_toward_a_union_shorter_than_the_series(monkeypatch):
    """Round-7 fix: `_consistent_with_consensus()` only rejected a union
    that was too TALL relative to consensus (`h_frac > med_h *
    CONSENSUS_MAX_HEIGHT_RATIO`) -- it never rejected one that was too
    SHORT. Reproduces the review's exact numbers: consensus fixed at the
    padded TWO-LINE shape (y_frac=917/1080, h_frac=116/1080 -- see
    test_union_covers_a_two_line_subtitle's fixture), checked against a
    raw ONE-LINE union (y_frac=977/1080, h_frac=56/1080). That one-line
    union clears both the too-tall check (56/1080 is nowhere near
    1.5x116/1080) and the Y-deviation check (|0.905-0.849| < 0.10), so the
    old, one-sided rule returned True -- RELAXING the stop requirement
    exactly when the consensus is evidence the box should be TALLER, not
    proof it's safe to stop early.

    End-to-end: 15 candidate timestamps, a two-line subtitle only at
    t=6.0, which _spread_order() places in the 3rd batch (not the 1st or
    2nd). Before the fix: the run incorrectly stabilizes after 2 batches
    (10 probes) on the one-line-only evidence seen so far, NEVER reaching
    the batch containing the two-line frame, and resolves to the clipped
    one-line box (288, 977, 1344, 56) with no signal anything was missed.
    After the fix, the relaxed (CONSENSUS_STABLE_ROUNDS) stop must not
    fire on a union that disagrees with consensus in the "too short"
    direction either, so probing continues, the two-line batch is
    reached, and the box matches the no-consensus result exactly:
    (288, 917, 1344, 116).
    """
    def one_line_for(t):
        # Varying width per probe (like different dialogue lines) avoids
        # the watermark check's "identical extent everywhere" trigger,
        # without changing the subtitle's Y-position at all.
        w = 300 + int(t) * 37 % 400
        x0 = 400 + int(t) * 13 % 200
        return [_poly(x0, 980, x0 + w, 1030)]

    two_line = [_poly(400, 920, 1500, 970), _poly(400, 980, 1500, 1030)]
    times_all = [float(t) for t in range(15)]
    two_line_time = 6.0  # lands in the 3rd batch under _spread_order(range(15))
    assert crop._spread_order(times_all)[10:15] == [6.0, 8.0, 9.0, 11.0, 13.0], (
        "test assumes this exact 3rd-batch composition -- if _spread_order()'s "
        "algorithm changes, update or re-derive this expectation"
    )
    consensus = [(917.0 / 1080, 116.0 / 1080)] * 3  # matches the TWO-LINE shape

    last_chunk_times: list[float] = []

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        last_chunk_times[:] = times
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
        return pairs, geometry

    class FakeEngine:
        def predict(self, frames):
            results = []
            for t in last_chunk_times:
                polys = two_line if t == two_line_time else one_line_for(t)
                results.append({"dt_scores": [1.0] * len(polys), "dt_polys": polys})
            return results

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)
    polys_per_frame, sample_pts, raw_hits, frame_times = crop._run_round(
        "dummy.mp4", times_all, FakeEngine(), band_frac=0.55, consensus=consensus,
        frame_size=FRAME, settings=None,
    )
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=frame_times)

    assert two_line_time in sample_pts, (
        "consensus must not relax the stop toward a union SHORTER than the "
        "series -- the batch containing the two-line subtitle must still "
        "get probed"
    )
    assert box == (288, 917, 1344, 116), (
        f"the two-line subtitle must not be silently clipped to the "
        f"one-line box: got {box}"
    )


def test_consistent_with_consensus_rejects_a_union_too_short_for_the_series():
    """Unit-level pin, isolated from _run_round()'s batching: the exact
    numbers from the review. A one-line union must NOT be judged
    consistent with a two-line consensus."""
    assert crop._consistent_with_consensus(
        y_frac=977.0 / 1080, h_frac=56.0 / 1080,
        consensus=[(917.0 / 1080, 116.0 / 1080)],
    ) is False


def test_adjacent_singleton_upper_line_is_included_not_clipped():
    """Round-6 fix 2: an isolated singleton hit directly adjacent to the
    dominant cluster (within ~1 detected line height) is a missing line,
    not noise -- an earlier version discarded every singleton
    unconditionally, clipping a genuine two-line subtitle back to one
    line whenever OCR only caught the upper line on a single probe."""
    normal = [_poly(400, 980, 1500, 1030)]      # baseline 1030, line height 50, dominant (8 members)
    upper_only = [_poly(400, 920, 1500, 970)]   # baseline 970 -- gap to dominant top (980) is 10px, adjacent
    polys_per_frame = [normal] * 8 + [upper_only]
    times = [float(t) for t in range(9)]

    union, agreed, watermark_status, position_flag = crop._union_extent(
        polys_per_frame, FRAME[1], 0.55, times,
    )
    assert union is not None
    assert union[1] <= 920, f"the adjacent upper line must be included, not clipped: {union}"
    assert position_flag is not None
    assert crop.FLAG_MULTIPLE_POSITIONS in position_flag

    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is not None
    x, y, w, h = box
    assert y <= 920
    assert y + h >= 1030


def test_slay_stray_hit_geometry_stays_rejected_after_adjacency_fix():
    """Regression guard for the adjacency fix above: a genuinely unrelated
    detection, geometrically far from the dominant cluster, must still be
    discarded. Slay's real stray hit (the one that originally motivated
    outlier rejection -- see task-2-report.md) measured ~2.4 detected
    line heights above the dominant cluster's top edge; this reproduces
    that ratio synthetically to confirm the adjacency exception does not
    reopen the original noise-vs-signal failure."""
    normal = [_poly(400, 980, 1500, 1030)]  # baseline 1030, line height 50 (1030-980), dominant
    # 2.4 line heights above the dominant union's top edge (980):
    # 980 - 2.4*50 = 860.
    stray = [_poly(686, 830, 704, 860)]     # baseline 860, in-band (centre 845 >= 594)
    polys_per_frame = [normal] * 8 + [stray]
    times = [float(t) for t in range(9)]

    union, agreed, watermark_status, position_flag = crop._union_extent(
        polys_per_frame, FRAME[1], 0.55, times,
    )
    assert union is not None
    assert union[1] >= 970, f"a genuinely distant stray hit must stay rejected: {union}"
    assert position_flag is not None
    # Either reason is correct here and both are true of this hit: it is far
    # from the dominant baseline AND (18px against a 1100px line) far too
    # narrow to be a line of the same text. The narrowness test runs first
    # because it is the stronger statement -- it does not depend on a tuned
    # distance -- so this reports narrow-excluded rather than
    # outlier-discarded. What the test exists to pin is that the hit stays
    # OUT of the union, which the assertion above holds.
    assert (crop.FLAG_OUTLIER_DISCARDED in position_flag
            or crop.FLAG_NARROW_EXCLUDED in position_flag), position_flag

    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)
    assert box is not None


def test_run_round_cancel_check_stops_within_a_couple_of_batches(monkeypatch):
    """Task-3 review ruling A: cancellation must be checked BETWEEN probe
    batches, not only after the whole candidate list (or
    MAX_PROBES_PER_ROUND) is exhausted. 200 candidate timestamps, no text
    ever detected (nothing to converge on, so without cancellation this
    would run every batch up to MAX_PROBES_PER_ROUND=30 probes);
    cancel_check() reports cancelled starting on its 3rd call, so at most
    2 batches worth of probes (10) should be fetched."""
    times_all = [float(t) for t in range(200)]

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
        return pairs, geometry

    class FakeEngine:
        def predict(self, frames):
            return [{"dt_scores": [], "dt_polys": []} for _ in frames]

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)

    calls = {"n": 0}

    def cancel_check():
        calls["n"] += 1
        return calls["n"] > 2

    polys_per_frame, sample_pts, raw_hits, frame_times = crop._run_round(
        "dummy.mp4", times_all, FakeEngine(), band_frac=0.55, consensus=None,
        frame_size=FRAME, settings=None, cancel_check=cancel_check,
    )

    assert len(sample_pts) <= crop.PROBE_BATCH_SIZE * 3, (
        f"cancellation must stop probing within a couple of batches, got "
        f"{len(sample_pts)} probes ({len(sample_pts) / crop.PROBE_BATCH_SIZE} batches)"
    )


def test_hit_pts_reflects_a_real_hit_after_a_fallback_round(monkeypatch):
    """Task-3 review ruling D: CropResult.hit_pts must be the timestamps
    that actually contributed to the kept union, NOT the full probe
    history (sample_pts). Forces the speech-guided round to find zero
    hits (so detect_crop() falls back to uniform probing, flagged
    speech-probes-exhausted), and only ONE of the uniform-fallback probes
    -- not the first one tried -- carries real text. sample_pts[0] is
    therefore guaranteed to be a no-text frame by construction; hit_pts[0]
    must not be.
    """
    hit_text = [_poly(400, 980, 1500, 1030)]
    duration = 60.0
    uniform_times = crop._uniform_probe_times(duration)
    hit_time = 25.5
    assert hit_time in uniform_times and hit_time != uniform_times[0]

    monkeypatch.setattr(crop, "_probe_source", lambda video_path: (1920, 1080, None))
    monkeypatch.setattr(
        crop.vad, "probe_times",
        lambda video_path, duration_sec, window_frac=(0.4, 0.6), cancel_check=None: [1.0, 2.0, 3.0],
    )

    last_chunk_times: list[float] = []

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        last_chunk_times[:] = times
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
        return pairs, geometry

    class FakeEngine:
        def predict(self, frames):
            results = []
            for t in last_chunk_times:
                if t == hit_time:
                    results.append({"dt_scores": [1.0], "dt_polys": hit_text})
                else:
                    results.append({"dt_scores": [], "dt_polys": []})
            return results

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)

    result = crop.detect_crop("dummy.mp4", duration, FakeEngine())

    assert result.flagged is not None and crop.FLAG_SPEECH_PROBES_EXHAUSTED in result.flagged
    assert result.box is not None
    assert result.sample_pts[0] != hit_time, (
        "sanity check: the old (buggy) sample_pts[0] basis is NOT the hit frame"
    )
    assert result.hit_pts, "hit_pts must not be empty when a box was found"
    assert result.hit_pts[0] == hit_time, (
        f"hit_pts[0] must be the real hit timestamp ({hit_time}), got {result.hit_pts[0]}"
    )
    assert result.frame_size == (1920, 1080)


def _detect_crop_with_fakes(monkeypatch, vad_times, predict_fn, duration=60.0, cancel_check=None,
                            real_geometry=False, **detect_kwargs):
    """Shared plumbing for the end-to-end box=None/flag tests below: drives
    the real detect_crop() orchestration with vad.probe_times(),
    _probe_source() and _grab_frames_with_times() faked out, and
    `predict_fn(t) -> (scores, polys)` controlling what the engine "sees"
    at each probed timestamp.

    By default the fake grab reports identity geometry, so the polys
    `predict_fn` returns are already full-frame pixels. `real_geometry=True`
    reports the crop/scale geometry a real grab of that round's band uses
    instead (_crop_geometry()), so the polys are in the grabbed band's
    downscaled coordinates and detect_crop() has to map them back.
    `detect_kwargs` (consensus, settings) go to detect_crop() as given."""
    monkeypatch.setattr(crop, "_probe_source", lambda video_path: (1920, 1080, None))
    monkeypatch.setattr(
        crop.vad, "probe_times",
        lambda video_path, duration_sec, window_frac=(0.4, 0.6), cancel_check=None: vad_times,
    )

    last_chunk_times: list[float] = []

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        last_chunk_times[:] = times
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        geometry = (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)
        if real_geometry:
            geometry = (1920, 1080) + crop._crop_geometry(1920, 1080, band_frac, target_height)
        return pairs, geometry

    class FakeEngine:
        def predict(self, frames):
            results = []
            for t in last_chunk_times:
                scores, polys = predict_fn(t)
                results.append({"dt_scores": scores, "dt_polys": polys})
            return results

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)

    return crop.detect_crop("dummy.mp4", duration, FakeEngine(), cancel_check=cancel_check, **detect_kwargs)


def _detect_crop_at_resolution(monkeypatch, dims, predict=None):
    """detect_crop() at `dims`, with vad/ffprobe faked and a spy on the one
    fetch layer there is now. Returns (result, fetch_calls)."""
    w, h = dims
    requested = [float(t) for t in range(10, 40)]
    fetch_calls = {"n": 0}
    last_pairs: list = []

    monkeypatch.setattr(crop, "_probe_source", lambda video_path: (*dims, None))
    monkeypatch.setattr(crop.vad, "probe_times",
                        lambda video_path, duration_sec, window_frac=(0.4, 0.6), cancel_check=None: list(requested))

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        fetch_calls["n"] += 1
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        last_pairs[:] = pairs
        return pairs, (w, h, w, h, 0, 0, w, h)

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)

    class FakeEngine:
        def predict(self, frames):
            if predict is not None:
                predict()
            line_top, line_bottom = h * 0.92, h * 0.96
            return [
                {"dt_scores": [1.0], "dt_polys": [_poly(w * 0.4 - int(t), line_top, w * 0.6 + int(t), line_bottom)]}
                for t, _ in last_pairs
            ]

    result = crop.detect_crop("dummy-4k.mp4", 60.0, FakeEngine())
    return result, fetch_calls["n"]


def _detect_crop_with_mocked_rounds(monkeypatch, round_outcomes, vad_times=None, duration=60.0,
                                     cancel_check=None):
    """Mocks _run_round() itself (not the frame-grab/engine layer), so
    each of detect_crop()'s up-to-3 sequential round calls can be
    scripted independently, including side effects -- used for the
    cancellation-mid-round-2/3 tests below, where exactly WHEN
    cancellation becomes visible to detect_crop() matters more than
    _run_round()'s own internal batching (already covered by
    test_run_round_cancel_check_stops_within_a_couple_of_batches).

    `round_outcomes`: list of zero-arg callables, one per expected
    _run_round() call, each returning
    (polys_per_frame, sample_pts, raw_hits, frame_times); may have side
    effects (e.g. flipping a cancellation flag). Returns (result,
    number_of_run_round_calls) -- the latter lets a test assert a later
    round was never reached at all.
    """
    monkeypatch.setattr(crop, "_probe_source", lambda video_path: (1920, 1080, None))
    monkeypatch.setattr(
        crop.vad, "probe_times",
        lambda video_path, duration_sec, window_frac=(0.4, 0.6), cancel_check=None: (
            vad_times if vad_times is not None else [1.0, 2.0, 3.0]
        ),
    )
    calls = {"n": 0}

    def fake_run_round(video_path, times, det_engine, band_frac, consensus, frame_size,
                        settings, known_dims=None, cancel_check=None, transfer=None):
        idx = calls["n"]
        calls["n"] += 1
        assert idx < len(round_outcomes), f"_run_round called more times than scripted ({idx + 1})"
        return round_outcomes[idx]()

    monkeypatch.setattr(crop, "_run_round", fake_run_round)
    result = crop.detect_crop("dummy.mp4", duration, object(), cancel_check=cancel_check)
    return result, calls["n"]


def test_confirmed_watermark_sets_static_content_flag_end_to_end(monkeypatch):
    """Task-3 round-2 review, finding 1: _union_extent_detailed()'s
    confirmed-watermark branch returns an empty kept_idx (by design --
    nothing is "kept" into a real union), which made detect_crop()'s old
    `agreed > 0` gate silently skip FLAG_STATIC_CONTENT for exactly the
    case it exists to flag: a confirmed watermark left result.flagged as
    None instead of "static-content" -- a silent no-box-no-reason result.
    Drives detect_crop() end-to-end (not just the pure _union_extent()
    layer, which existing tests already cover but discard the count) with
    an identical extent on every sampled frame, spread across well more
    than WATERMARK_MIN_SPAN_SEC.
    """
    same = _poly(1600, 1000, 1850, 1040)
    watermark_times = crop._uniform_probe_times(60.0)  # 24.0..36.0, 12s span

    result = _detect_crop_with_fakes(
        monkeypatch, watermark_times, lambda t: ([1.0], [same]),
    )

    assert result.box is None, "a confirmed watermark must not produce a box"
    assert result.flagged is not None, (
        "a confirmed watermark must never resolve with flagged=None -- "
        "a silent no-box-no-reason result"
    )
    assert crop.FLAG_STATIC_CONTENT in result.flagged, (
        f"expected {crop.FLAG_STATIC_CONTENT!r} in flagged, got {result.flagged!r}"
    )
    assert crop.FLAG_UNKNOWN_REJECTION not in result.flagged, (
        "a KNOWN no-box scenario must never reach the generic safety-net fallback"
    )


def test_ceiling_exceeded_sets_a_flag_end_to_end(monkeypatch):
    """The other box=None exit that depends on `agreed > 0`: real
    (non-watermark) hits exist, but the resulting box is too tall.
    Varying x-position per probe (like the existing consensus tests) keeps
    this from also being classified as a confirmed watermark."""
    def predict_fn(t):
        x0 = 100 + (int(t * 10) % 300)
        return [1.0], [_poly(x0, 600, x0 + 1700, 1070)]  # ~470px tall, way over the 25% ceiling

    ceiling_times = crop._uniform_probe_times(60.0)
    result = _detect_crop_with_fakes(monkeypatch, ceiling_times, predict_fn)

    assert result.box is None, "an absurdly tall box must still be rejected"
    assert result.flagged is not None, "ceiling-exceeded must never resolve with flagged=None"
    assert crop.FLAG_CEILING_EXCEEDED in result.flagged, (
        f"expected {crop.FLAG_CEILING_EXCEEDED!r} in flagged, got {result.flagged!r}"
    )
    assert crop.FLAG_UNKNOWN_REJECTION not in result.flagged, (
        "a KNOWN no-box scenario must never reach the generic safety-net fallback"
    )


def test_no_hits_anywhere_sets_a_flag_end_to_end(monkeypatch):
    """Third box=None exit: nothing is ever detected, even after every
    fallback round (uniform probing, then the full-frame retry). Already
    covered indirectly by the fallback-flag composition logic (independent
    of the agreed>0 gate this round's regression was in), included here so
    every box=None exit of detect_crop() is checked the same, explicit
    way."""
    result = _detect_crop_with_fakes(monkeypatch, [1.0, 2.0, 3.0], lambda t: ([], []))

    assert result.box is None
    assert result.flagged is not None, "exhausting every fallback must never resolve with flagged=None"
    assert crop.FLAG_SPEECH_PROBES_EXHAUSTED in result.flagged
    assert crop.FLAG_TOP_POSITIONED in result.flagged
    assert crop.FLAG_UNKNOWN_REJECTION not in result.flagged, (
        "a KNOWN no-box scenario must never reach the generic safety-net fallback"
    )


def test_no_speech_available_and_no_hits_sets_a_flag_end_to_end(monkeypatch):
    """Fourth box=None exit: vad.probe_times() finds true digital silence
    (returns []), so detect_crop() falls back to uniform probing
    immediately (flagged="no-speech") -- and nothing is found there
    either, so the full-frame retry also runs and also finds nothing."""
    result = _detect_crop_with_fakes(monkeypatch, [], lambda t: ([], []))

    assert result.box is None
    assert result.flagged is not None, "no-speech + no hits must never resolve with flagged=None"
    assert crop.FLAG_NO_SPEECH in result.flagged
    assert crop.FLAG_TOP_POSITIONED in result.flagged
    assert crop.FLAG_UNKNOWN_REJECTION not in result.flagged, (
        "a KNOWN no-box scenario must never reach the generic safety-net fallback"
    )


def test_cancellation_during_round_1_sets_cancelled_flag_end_to_end(monkeypatch):
    """Task-3 review round 3, the reported regression: cancel_check()
    returning True from the very start makes _run_round() break before
    any batch on round 1, leaving raw_hits==0 -- both the round-2 and
    round-3 entry gates then evaluate False *because* cancellation is
    True, so neither FLAG_SPEECH_PROBES_EXHAUSTED nor FLAG_TOP_POSITIONED
    is ever composed. Before this fix, nothing else explained the
    resulting box=None: result.flagged came back None. FLAG_CANCELLED
    exists precisely to name this case explicitly rather than leaving it
    to be inferred from an absent flag."""
    result = _detect_crop_with_fakes(
        monkeypatch, [1.0, 2.0, 3.0], lambda t: ([], []),
        cancel_check=lambda: True,
    )

    assert result.box is None
    assert result.flagged is not None, (
        "cancellation during round 1 must never resolve with flagged=None"
    )
    assert crop.FLAG_CANCELLED in result.flagged, (
        f"expected {crop.FLAG_CANCELLED!r} in flagged, got {result.flagged!r}"
    )
    assert crop.FLAG_UNKNOWN_REJECTION not in result.flagged, (
        "a KNOWN no-box scenario must never reach the generic safety-net fallback"
    )


def test_cancellation_during_round_2_sets_cancelled_flag_end_to_end(monkeypatch):
    """Cancellation taking effect specifically during round 2 (the
    uniform-probing fallback): round 1 completes normally with zero hits
    (not cancelled), round 2 starts, and is cut short by cancellation
    partway through -- round 3 must then be skipped (cancellation, not
    "found something"), and the result must carry both
    FLAG_SPEECH_PROBES_EXHAUSTED (round 2 did run) and FLAG_CANCELLED
    (it didn't finish on its own)."""
    cancel_state = {"cancelled": False}

    def round_1():
        return [], [1.0, 2.0, 3.0], 0, [1.0, 2.0, 3.0]

    def round_2():
        cancel_state["cancelled"] = True  # cancellation happens DURING this round
        return [], [4.0, 5.0], 0, [4.0, 5.0]

    result, n_calls = _detect_crop_with_mocked_rounds(
        monkeypatch, [round_1, round_2],
        cancel_check=lambda: cancel_state["cancelled"],
    )

    assert n_calls == 2, "round 3 must be skipped once cancellation is visible after round 2"
    assert result.box is None
    assert result.flagged is not None
    assert crop.FLAG_SPEECH_PROBES_EXHAUSTED in result.flagged
    assert crop.FLAG_CANCELLED in result.flagged, (
        f"expected {crop.FLAG_CANCELLED!r} in flagged, got {result.flagged!r}"
    )
    assert crop.FLAG_TOP_POSITIONED not in result.flagged, "round 3 never ran"
    assert crop.FLAG_UNKNOWN_REJECTION not in result.flagged, (
        "a KNOWN no-box scenario must never reach the generic safety-net fallback"
    )


def test_cancellation_during_round_3_sets_cancelled_flag_end_to_end(monkeypatch):
    """Cancellation taking effect specifically during round 3 (the
    full-frame retry): rounds 1 and 2 both complete normally with zero
    hits (not cancelled), round 3 starts and is cut short -- the result
    must carry FLAG_SPEECH_PROBES_EXHAUSTED, FLAG_TOP_POSITIONED (round 3
    did run) AND FLAG_CANCELLED (it didn't finish on its own)."""
    cancel_state = {"cancelled": False}

    def round_1():
        return [], [1.0, 2.0, 3.0], 0, [1.0, 2.0, 3.0]

    def round_2():
        return [], [4.0, 5.0], 0, [4.0, 5.0]

    def round_3():
        cancel_state["cancelled"] = True  # cancellation happens DURING this round
        return [], [6.0], 0, [6.0]

    result, n_calls = _detect_crop_with_mocked_rounds(
        monkeypatch, [round_1, round_2, round_3],
        cancel_check=lambda: cancel_state["cancelled"],
    )

    assert n_calls == 3
    assert result.box is None
    assert result.flagged is not None
    assert crop.FLAG_SPEECH_PROBES_EXHAUSTED in result.flagged
    assert crop.FLAG_TOP_POSITIONED in result.flagged
    assert crop.FLAG_CANCELLED in result.flagged, (
        f"expected {crop.FLAG_CANCELLED!r} in flagged, got {result.flagged!r}"
    )
    assert crop.FLAG_UNKNOWN_REJECTION not in result.flagged, (
        "a KNOWN no-box scenario must never reach the generic safety-net fallback"
    )


def test_safety_net_fallback_flag_fires_for_a_truly_unanticipated_no_box_path(monkeypatch, caplog):
    """Task-3 review round 3, rulings 2 and 4: test the safety net itself,
    not a specific case. Forces raw_hits > 0 (so none of the fallback-round
    flags fire) while the internal union/aggregation machinery is
    monkeypatched to report "nothing found" regardless (so neither
    FLAG_STATIC_CONTENT nor FLAG_CEILING_EXCEEDED fires either) -- i.e. a
    box=None outcome that NO currently-known branch accounts for,
    simulating a future no-box path nobody remembered to flag. The
    structural post-condition just before CropResult is built must catch
    this and compose FLAG_UNKNOWN_REJECTION, and log a warning naming the
    file."""
    monkeypatch.setattr(crop, "_probe_source", lambda video_path: (1920, 1080, None))
    monkeypatch.setattr(
        crop.vad, "probe_times",
        lambda video_path, duration_sec, window_frac=(0.4, 0.6), cancel_check=None: [1.0, 2.0, 3.0],
    )

    def fake_run_round(video_path, times, det_engine, band_frac, consensus, frame_size,
                        settings, known_dims=None, cancel_check=None, transfer=None):
        # raw_hits > 0 so neither fallback round ever runs -- only
        # _union_extent_detailed()/aggregate_box() decide box/flag from
        # here, and those are the ones forced to "find nothing" below.
        return [["something"]], [1.0], 1, [1.0]

    monkeypatch.setattr(crop, "_run_round", fake_run_round)
    monkeypatch.setattr(
        crop, "_union_extent_detailed",
        lambda polys_per_frame, frame_h, cutoff_frac, sample_times=None: (None, [], None, None),
    )
    monkeypatch.setattr(
        crop, "aggregate_box",
        lambda polys_per_frame, frame_size, band_frac, settings, sample_times=None: None,
    )

    with caplog.at_level("WARNING"):
        result = crop.detect_crop("dummy-unflagged-path.mp4", 60.0, object())

    assert result.box is None
    assert result.flagged is not None
    assert crop.FLAG_UNKNOWN_REJECTION in result.flagged, (
        f"expected the safety-net fallback flag, got {result.flagged!r}"
    )
    assert any(
        "dummy-unflagged-path.mp4" in rec.message and rec.levelname == "WARNING"
        for rec in caplog.records
    ), "a warning naming the file must be logged when the fallback fires"


# --------------------------------------------------------------------------
# Task 2b: tolerant convergence
# --------------------------------------------------------------------------

def _drive_run_round_by_rank(monkeypatch, n_candidates, polys_for_rank, consensus=None):
    """Runs the real _run_round() over `n_candidates` timestamps, with the
    frame-grab layer faked out and the engine answering by each probe's
    VISITATION rank (its index in _spread_order()), so a test can script
    exactly what each successive batch of PROBE_BATCH_SIZE probes sees."""
    times_all = [float(t) for t in range(n_candidates)]
    rank = {t: i for i, t in enumerate(crop._spread_order(times_all))}
    last_chunk_times: list[float] = []

    def fake_grab_frames_with_times(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        last_chunk_times[:] = times
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times]
        return pairs, (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)

    class FakeEngine:
        def predict(self, frames):
            results = []
            for t in last_chunk_times:
                polys = polys_for_rank(rank[t])
                results.append({"dt_scores": [1.0] * len(polys), "dt_polys": polys})
            return results

    monkeypatch.setattr(crop, "_grab_frames_with_times", fake_grab_frames_with_times)
    return crop._run_round(
        "dummy.mp4", times_all, FakeEngine(), band_frac=0.55, consensus=consensus,
        frame_size=FRAME, settings=None,
    )


def _dialogue_line(rank, top=980.0, bottom=1030.0):
    """One subtitle line whose WIDTH differs on every probe, the way
    successive dialogue lines do -- each later probe is a little wider than
    any before it, so the raw union's horizontal extent grows every batch."""
    half = 150 + 6 * rank
    return [_poly(960 - half, top, 960 + half, bottom)]


def _vertical_tolerance_px():
    return crop.CONVERGENCE_VERTICAL_TOLERANCE_FRAC * FRAME[1]


# The largest batch-to-batch vertical growth of the raw union measured on the
# reference corpus without a new line appearing -- pure edge jitter (XWZ 169,
# 12.4px of a 2160px frame -- see task-2b-report.md).
LARGEST_MEASURED_BATCH_JITTER_FRAC = 12.4 / 2160.0


def test_dialogue_width_variance_and_edge_jitter_converge_before_the_probe_cap(monkeypatch):
    """Task 2b: exact-equality convergence never fired on real dialogue (slay
    hit the 30-probe cap on every run) because each new line's width nudges
    the union's horizontal edges. The crop's width is a fixed centred fraction
    of the frame, so horizontal growth cannot change the box; and the
    vertical edges jitter by a few px between frames of the same line. Both
    must count as stable: here the width grows on every probe, and batches 2
    and 3 each move the top and bottom edges by the largest jitter measured
    on the corpus, so the run must stop after exactly
    CONVERGENCE_STABLE_ROUNDS stable batches, well under the cap."""
    jitter = LARGEST_MEASURED_BATCH_JITTER_FRAC * FRAME[1]

    def polys_for_rank(rank):
        batch = min(rank // crop.PROBE_BATCH_SIZE, 2)
        return _dialogue_line(rank, top=980.0 - jitter * batch, bottom=1030.0 + jitter * batch)

    _polys, sample_pts, _hits, _times = _drive_run_round_by_rank(monkeypatch, 60, polys_for_rank)

    expected = crop.PROBE_BATCH_SIZE * (crop.CONVERGENCE_STABLE_ROUNDS + 1)
    assert len(sample_pts) == expected < crop.MAX_PROBES_PER_ROUND, (
        f"ordinary width variance and edge jitter must converge after {expected} probes, "
        f"got {len(sample_pts)}"
    )


# The smallest single-line height measured on the reference corpus (XWZ 168
# and 169, 87px of a 2160px frame -- see task-2b-report.md). A second subtitle line
# grows the union by at least this much, so no tolerance may swallow it.
SMALLEST_MEASURED_LINE_HEIGHT_FRAC = 87.0 / 2160.0


@pytest.mark.parametrize("edge,growth", [
    ("top", "just-over-tolerance"),
    ("bottom", "just-over-tolerance"),
    ("top", "second-line"),
])
def test_growth_beyond_the_convergence_tolerance_is_never_treated_as_stable(monkeypatch, edge, growth):
    """Task 2b gate: a union that grows by more than the tolerance across
    batches must not count as stable. Batches 1-2 hold steady (1 stable
    round); batch 3 grows one vertical edge by either 1px more than the
    tolerance or by one second subtitle line (the smallest line height
    measured on the corpus). That batch must reset stability, so probing
    cannot stop before batch 5 -- a tolerance loose enough to absorb it would
    stop after batch 3, exactly the "width-variance-sized tolerance swallows
    a second line" failure this guards."""
    tol = _vertical_tolerance_px()
    amount = tol + 1.0 if growth == "just-over-tolerance" else SMALLEST_MEASURED_LINE_HEIGHT_FRAC * FRAME[1]

    def polys_for_rank(rank):
        if rank == 12:  # batch 3
            if edge == "top":
                return _dialogue_line(rank, top=980.0 - amount)
            return _dialogue_line(rank, bottom=1030.0 + amount)
        return _dialogue_line(rank)

    polys_per_frame, sample_pts, _hits, frame_times = _drive_run_round_by_rank(monkeypatch, 60, polys_for_rank)

    assert len(sample_pts) >= crop.PROBE_BATCH_SIZE * 5, (
        f"growth of {amount:.1f}px (tolerance {tol:.1f}px) on the {edge} edge was treated as "
        f"stable: probing stopped after {len(sample_pts)} probes"
    )
    union, *_ = crop._union_extent(polys_per_frame, FRAME[1], 0.55, frame_times)
    if edge == "top":
        assert union[1] == pytest.approx(980.0 - amount, abs=0.01)
    else:
        assert union[3] == pytest.approx(1030.0 + amount, abs=0.01)


def test_convergence_tolerance_is_cumulative_so_creeping_growth_cannot_mask_a_late_second_line(monkeypatch):
    """Task 2b gate, the per-batch loophole: if stability compared each batch
    only against the batch before it, a union creeping upward by 0.6x the
    tolerance per batch would look stable twice in a row and stop after 3
    batches -- never reaching the two-line frame in batch 4. Growth is
    measured against the union at the START of the stable streak, so 1.2x
    the tolerance of cumulative creep resets it and the second line is
    captured."""
    tol = _vertical_tolerance_px()
    two_line = [_poly(400, 920, 1500, 970), _poly(400, 980, 1500, 1030)]

    def polys_for_rank(rank):
        if rank == 7:    # batch 2
            return _dialogue_line(rank, top=980.0 - 0.6 * tol)
        if rank == 12:   # batch 3
            return _dialogue_line(rank, top=980.0 - 1.2 * tol)
        if rank == 17:   # batch 4
            return two_line
        return _dialogue_line(rank)

    polys_per_frame, sample_pts, _hits, frame_times = _drive_run_round_by_rank(monkeypatch, 60, polys_for_rank)
    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=frame_times)

    assert len(sample_pts) > crop.PROBE_BATCH_SIZE * 3, (
        f"creeping growth (1.2x tolerance over two batches) was treated as stable: stopped after "
        f"{len(sample_pts)} probes"
    )
    assert box is not None and box[1] <= 920, f"the late second line was clipped: {box}"


# --------------------------------------------------------------------------
# Task 2b: probe fetching -- recorded timestamps and the persistent path
# --------------------------------------------------------------------------

def test_failed_grabs_are_not_recorded_but_still_spend_the_probe_budget(monkeypatch):
    """A grab that fails returns no frame, so nothing was analysed at its time
    and it must not appear in sample_pts -- but it was still attempted, so it
    counts against MAX_PROBES_PER_ROUND, or an unreadable file would walk its
    whole candidate list."""
    times_all = [float(t) for t in range(200)]
    requested: list[float] = []

    def half_failing_grab(video_path, times, band_frac, target_height, known_dims=None, transfer=None):
        requested.extend(times)
        pairs = [(t, np.zeros((4, 4, 3), dtype=np.uint8)) for t in times if int(t) % 2 == 0]
        return pairs, (1920, 1080, 1920, 1080, 0, 0, 1920, 1080)

    class NoTextEngine:
        def predict(self, frames):
            return [{"dt_scores": [], "dt_polys": []} for _ in frames]

    monkeypatch.setattr(crop, "_grab_frames_with_times", half_failing_grab)
    _polys, sample_pts, _hits, _times = crop._run_round(
        "dummy.mp4", times_all, NoTextEngine(), band_frac=0.55, consensus=None,
        frame_size=FRAME, settings=None,
    )

    assert len(requested) == crop.MAX_PROBES_PER_ROUND, (
        f"failed grabs must spend the probe budget: {len(requested)} probes requested"
    )
    assert sample_pts == [t for t in requested if int(t) % 2 == 0], (
        "sample_pts must list exactly the probes that returned a frame"
    )


def _hdr_tags(transfer):
    return ["-vf", f"setparams=color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc",
            "-color_trc", transfer, "-color_primaries", "bt2020", "-colorspace", "bt2020nc"]


# Real PyAV decoding against real one-shot ffmpeg grabs, on small synthetic
# clips: 3s each with a GOP of 50 frames, so an accurate seek has to decode
# forward from a keyframe (skipping non-reference frames or not) to reach
# every requested time below. Each clip lists encoder choices in order of
# preference; the first one this ffmpeg build accepts is used.
_CLIPS = {
    "h264-bframes": dict(size="320x240", rate="25", pix_fmt="yuv420p",
                         encoders=[["-c:v", "libx264", "-g", "50", "-bf", "3"]]),
    # 24000/1001 fps in mp4 gets a 1/24000 time base: frame times are not
    # whole milliseconds, which is what a recorded time has to survive.
    "h264-ntsc-film": dict(size="320x240", rate="24000/1001", pix_fmt="yuv420p",
                           encoders=[["-c:v", "libx264", "-g", "50", "-bf", "3"]]),
    "hevc-bpyramid": dict(size="320x240", rate="25", pix_fmt="yuv420p",
                          encoders=[["-c:v", "libx265", "-x265-params",
                                     "keyint=50:bframes=4:b-pyramid=1:log-level=error"]]),
    "hevc-temporal-layers": dict(size="320x240", rate="25", pix_fmt="yuv420p",
                                 encoders=[["-c:v", "libx265", "-x265-params",
                                            "keyint=50:bframes=4:b-pyramid=1:temporal-layers=3:log-level=error"]]),
    # 10-bit like the 4K reference sources, a non-millisecond time base, and
    # large enough for an odd crop plus a real downscale (see
    # test_crop_invariant_holds_across_decode_ratios' 10-bit rows).
    "hevc10-ntsc-film": dict(size="640x360", rate="24000/1001", pix_fmt="yuv420p10le",
                             encoders=[["-c:v", "libx265", "-x265-params",
                                        "keyint=50:bframes=4:b-pyramid=1:log-level=error"]]),
    # Identity on a codec that decodes every frame. Whether non-reference
    # skipping stays OFF for AV1 is guarded separately, by
    # test_non_reference_skipping_stays_off_where_it_returns_a_different_frame.
    "av1": dict(size="320x240", rate="25", pix_fmt="yuv420p",
                encoders=[["-c:v", "libsvtav1", "-g", "50"],
                          ["-c:v", "libaom-av1", "-cpu-used", "8", "-g", "50"]]),
    # HDR: the OCR pass tone-maps PQ and HLG sources (videocr.pyav_adapter),
    # so probe frames must be tone-mapped the same way on both fetch paths.
    "hevc10-pq": dict(size="640x360", rate="25", pix_fmt="yuv420p10le",
                      encoders=[["-c:v", "libx265", "-x265-params", "keyint=50:bframes=4:log-level=error",
                                 *_hdr_tags("smpte2084")]]),
    "hevc10-hlg": dict(size="640x360", rate="25", pix_fmt="yuv420p10le",
                       encoders=[["-c:v", "libx265", "-x265-params", "keyint=50:bframes=4:log-level=error",
                                  *_hdr_tags("arib-std-b67")]]),
}

# Requested probe times, deliberately out of order (so a reused decoder seeks
# backward). On the 24000/1001 clips, 0.9, 2.2 and 0.3 land on frames whose
# own timestamps (0.917583, 2.210542, 0.333667) round UP to the next
# millisecond -- recording the frame's timestamp instead of the requested
# time would re-fetch the NEXT frame.
_ROUND_TRIP_TIMES = [0.9, 2.2, 0.3, 1.37, 0.05, 2.03, 0.21, 2.9]


@pytest.fixture(scope="module")
def encoded_clips(tmp_path_factory):
    """name -> (path, None), or (None, why no encoder could produce it)."""
    out_dir = tmp_path_factory.mktemp("fetch-clips")
    clips = {}
    for name, spec in _CLIPS.items():
        out = out_dir / f"{name}.mp4"
        tried = []
        for codec_args in spec["encoders"]:
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "lavfi", "-i", f"testsrc2=size={spec['size']}:rate={spec['rate']}:duration=3",
                 "-pix_fmt", spec["pix_fmt"], *codec_args, str(out)],
                capture_output=True,
            )
            if proc.returncode == 0:
                clips[name] = (out, None)
                break
            last_line = (proc.stderr.decode(errors="replace").strip().splitlines() or ["no output"])[-1]
            tried.append(f"{codec_args[1]}: {last_line}")
        else:
            clips[name] = (None, "; ".join(tried))
    return clips


def _clip(encoded_clips, name):
    path, reason = encoded_clips[name]
    if path is None:
        pytest.skip(f"no ffmpeg encoder could produce the {name} clip (tried {reason})")
    return path


def _one_shot(video, t, geometry):
    _w, _h, cw, ch, cx, cy, ow, oh = geometry
    return crop._grab_one(str(video), t, cw, ch, cx, cy, ow, oh,
                          transfer=crop._probe_source(str(video))[2])


def _stream_transfer(video):
    """The stream's colour transfer as AVCOL_TRC_* (16 = PQ, 18 = HLG)."""
    from videocr.ffmpeg_capture import _TRC_ARIB_STD_B67, _TRC_SMPTE2084, _probe

    transfer = _probe(str(video)).transfer
    return {"smpte2084": _TRC_SMPTE2084, "arib-std-b67": _TRC_ARIB_STD_B67}[transfer]


def _ocr_pass_band(video, t, geometry):
    """The frame the OCR pass's own decoder (videocr.ffmpeg_capture, which
    tone-maps PQ and HLG) produces at `t` -- the first frame at or after it,
    the same frame a probe at `t` fetches -- cut to the probe's band and, if
    the geometry downscales, resized to the probe's size with cv2 (so only
    close to a probe, not identical, in that case)."""
    from videocr.ffmpeg_capture import FFmpegCapture, tone_map_filters

    _w, _h, cw, ch, cx, cy, ow, oh = geometry
    with FFmpegCapture(str(video)) as cap:
        assert tone_map_filters(cap._info.transfer), (
            "the OCR pass does not tone-map this clip; the test would prove nothing")
        assert cap.seek_to_pts(crop._seek_seconds(t))
        ok, frame = cap.read()
    assert ok
    band = frame[cy:cy + ch, cx:cx + cw]
    if (ow, oh) == (cw, ch):
        return band
    return cv2.resize(band, (ow, oh), interpolation=cv2.INTER_AREA)


def _untone_mapped_band(video, t, geometry):
    """The same probe decoded WITHOUT a tone map, as crop detection used to."""
    _w, _h, cw, ch, cx, cy, ow, oh = geometry
    return crop._grab_one(str(video), t, cw, ch, cx, cy, ow, oh)


def _mean_abs_diff(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


HDR_TRANSFERS = {"hevc10-pq": 16, "hevc10-hlg": 18}  # AVCOL_TRC_SMPTE2084, AVCOL_TRC_ARIB_STD_B67


@pytest.mark.parametrize("clip", sorted(HDR_TRANSFERS))
def test_hdr_probe_frames_are_tone_mapped_like_the_ocr_pass(encoded_clips, clip):
    """I2: spec section 11 -- detection sampling uses the OCR pass's tone-map
    chain. Measured on synthetic PQ/HLG clips with burned-in subtitles, the
    un-tone-mapped probes differed by 74-114 levels on >99% of pixels and
    moved the detected box by up to 7 px (see the fetch layer's comment).
    At a geometry with no resampling, a probe must be exactly the OCR pass's
    tone-mapped pixels."""
    video = _clip(encoded_clips, clip)
    assert _stream_transfer(video) == HDR_TRANSFERS[clip], "clip is not tagged HDR; the test would prove nothing"
    times = [0.3, 1.37, 2.2]
    pairs, geometry = crop._grab_frames_with_times(str(video), times, 0.55, crop.TARGET_HEIGHT)
    _w, _h, cw, ch, _cx, _cy, ow, oh = geometry
    assert (ow, oh) == (cw, ch), "expected a geometry with no resampling"
    assert [t for t, _ in pairs] == times
    for t, frame in pairs:
        reference = _ocr_pass_band(video, t, geometry)
        assert _mean_abs_diff(_untone_mapped_band(video, t, geometry), reference) > 20, (
            "tone mapping barely changes this clip; the test would prove nothing")
        assert np.array_equal(frame, reference), (
            f"{clip} t={t}: probe is not the OCR pass's tone-mapped frame "
            f"(mean |diff| {_mean_abs_diff(frame, reference):.1f} levels)")


@pytest.mark.parametrize("clip", sorted(HDR_TRANSFERS))
def test_detect_crop_analyses_tone_mapped_frames_on_hdr_sources(monkeypatch, encoded_clips, clip):
    """End to end: detect_crop() has to hand the engine tone-mapped probes,
    including after a real downscale (a band taller than the probe height)."""
    video = _clip(encoded_clips, clip)
    monkeypatch.setattr(crop, "TARGET_HEIGHT", 120)
    monkeypatch.setattr(crop.vad, "probe_times",
                        lambda video_path, duration_sec, window_frac=(0.4, 0.6), cancel_check=None: [0.3, 1.37, 2.2])
    engine = _FrameRecordingEngine()

    result = crop.detect_crop(str(video), 3.0, engine)

    assert sorted(result.sample_pts) == [0.3, 1.37, 2.2]
    assert len(engine.analysed) == len(result.sample_pts)
    orig_w, orig_h = crop._probe_dimensions(str(video))
    geometry = (orig_w, orig_h) + crop._crop_geometry(orig_w, orig_h, crop.BOTTOM_HALF_CUTOFF, 120)
    assert geometry[-1] == 120 and geometry[3] > 120, "expected a real downscale"
    for t, analysed in zip(result.sample_pts, engine.analysed):
        reference = _ocr_pass_band(video, t, geometry)
        untone_mapped = _untone_mapped_band(video, t, geometry)
        assert _mean_abs_diff(untone_mapped, reference) > 20
        assert _mean_abs_diff(analysed, reference) < 3.0, (
            f"{clip} t={t}: analysed frame is {_mean_abs_diff(analysed, reference):.1f} levels "
            f"from the OCR pass's tone-mapped frame (untone-mapped: {_mean_abs_diff(untone_mapped, reference):.1f})")


class _FrameRecordingEngine:
    """Detects one in-band text line in every frame it is given (slightly
    different width each time, so nothing looks like a watermark), and keeps
    a copy of every frame in the order it analysed them."""

    def __init__(self):
        self.analysed: list[np.ndarray] = []

    def predict(self, frames):
        results = []
        for frame in frames:
            self.analysed.append(frame.copy())
            h, w = frame.shape[:2]
            k = len(self.analysed)
            results.append({"dt_scores": [1.0], "dt_polys": [_poly(w * 0.2 + k, h * 0.75, w * 0.8 - k, h * 0.9)]})
        return results


@pytest.mark.parametrize("clip", ["h264-ntsc-film", "hevc10-ntsc-film"])
def test_recorded_sample_and_hit_pts_refetch_exactly_the_analysed_frames(monkeypatch, encoded_clips, clip):
    """Task 2b requirement 4, end to end: every time detect_crop() records in
    sample_pts (and hit_pts, a subset) must re-fetch, through the same fetch
    path, exactly the frame that was analysed -- on a time base where frame
    timestamps are not whole milliseconds. The UI slider, the filmstrip and
    the full-frame retry all re-request these times."""
    video = _clip(encoded_clips, clip)
    monkeypatch.setattr(crop.vad, "probe_times",
                        lambda video_path, duration_sec, window_frac=(0.4, 0.6), cancel_check=None: list(_ROUND_TRIP_TIMES))
    engine = _FrameRecordingEngine()

    result = crop.detect_crop(str(video), 3.0, engine)

    assert result.box is not None
    assert len(result.sample_pts) == len(engine.analysed) == len(_ROUND_TRIP_TIMES)
    assert result.hit_pts and set(result.hit_pts) <= set(result.sample_pts)
    refetched = crop.grab_frames(str(video), result.sample_pts)
    assert len(refetched) == len(result.sample_pts)
    for t, analysed, again in zip(result.sample_pts, engine.analysed, refetched):
        assert np.array_equal(again, analysed), (
            f"{clip}: recorded time {t} re-fetches a different frame than the one analysed"
        )


@pytest.mark.needs_media
@pytest.mark.slow
def test_crop_does_not_drift_from_previously_accepted_values(reference_media, detector_truth):
    """Drift guard, not an accuracy oracle: the stored crops came from the OLD
    detector, so this asserts the band did not move and the new box still
    contains the old one. A TALLER box is expected wherever two-line subtitles
    occur - that is the union rule working."""
    from videocr.utils import create_detection_engine, suppress_output
    with suppress_output():
        engine = create_detection_engine(None, True)

    deviations = []
    containment_pairs = []
    for key, entry in reference_media.items():
        truth = detector_truth.get(key)
        if not truth:
            continue
        name = entry["video"].name
        expected = truth["files"].get(name)
        if not expected:
            continue
        result = crop.detect_crop(str(entry["video"]), entry["duration"], engine)
        assert result is not None and result.box is not None, f"{key}: no crop found"
        _, y, _, h = result.box
        deviations.append((key, abs(y - expected["crop"][1]), abs(h - expected["crop"][3])))
        containment_pairs.append((key, result.box, tuple(expected["crop"])))

    assert deviations, "no reference files resolved"
    worst_y = max(d[1] for d in deviations)
    for key, dy, dh in deviations:
        print(f"{key}: dy={dy}px dh={dh}px")
    assert worst_y <= 40, f"subtitle band moved: {deviations}"

    # The new box must still contain the old one; growth is allowed, shrinkage is not.
    for key, new_box, old_box in containment_pairs:
        nx, ny, nw, nh = new_box
        ox, oy, ow, oh = old_box
        assert ny <= oy and ny + nh >= oy + oh, (
            f"{key}: new box {new_box} does not contain previously accepted {old_box}"
        )
        if nh > oh:
            print(f"{key}: box grew {oh}px -> {nh}px (expected where two-line subtitles occur)")


# --- Which results may be applied without review ---------------------------


def _module_flags():
    return {value for name, value in vars(crop).items() if name.startswith("FLAG_")}


def test_every_crop_flag_has_copy_for_the_inspector():
    """A flag with no copy is shown to the user as its raw token
    ("shape-rejected?"), which is a bug the panel cannot report on its own.
    app/state_text.py is where the wording lives; this is the check that a new
    flag gets some."""
    from app import state_text

    missing = sorted(flag for flag in _module_flags()
                     if flag not in state_text._CROP_FLAG_TEXT)
    assert not missing, f"no user-facing copy for {missing}"
    # And the copy must not just be the token echoed back.
    for flag in _module_flags():
        assert state_text._CROP_FLAG_TEXT[flag] != flag


def test_every_crop_flag_is_classified_as_informational_or_blocking():
    """A flag added later must be classified on purpose, not default into
    either set by omission."""
    assert crop.INFORMATIONAL_FLAGS | crop.BLOCKING_FLAGS == _module_flags()
    assert not crop.INFORMATIONAL_FLAGS & crop.BLOCKING_FLAGS
    # shape-excluded is informational by measurement, not by taste: a detection
    # over TALL_POLY_HEIGHT_RATIO line heights that ends entirely ABOVE the box
    # cannot be a line the box covers, and is not a subtitle line at all (the
    # two reference clips' dropped detections are a hand silhouette and a
    # vertical name-plate column). Its blocking sibling, shape-rejected?, is
    # the case where a dropped detection overlaps the box, which could have
    # clipped the text block the box covers. narrow-excluded is the same kind
    # of statement one step earlier: a cluster whose median box is a fraction
    # of the dominant cluster's width is not a line of that text.
    assert crop.INFORMATIONAL_FLAGS == {
        crop.FLAG_NO_SPEECH, crop.FLAG_SPEECH_PROBES_EXHAUSTED, crop.FLAG_SHAPE_EXCLUDED,
        crop.FLAG_NARROW_EXCLUDED,
    }


BOX = (288, 900, 1344, 90)


@pytest.mark.parametrize("flagged", [None, crop.FLAG_NO_SPEECH, crop.FLAG_SPEECH_PROBES_EXHAUSTED])
def test_a_box_with_only_informational_flags_is_auto_applicable(flagged):
    assert crop.CropResult(box=BOX, flagged=flagged).auto_applicable


@pytest.mark.parametrize("flag", sorted({crop.FLAG_TOP_POSITIONED, crop.FLAG_LOW_AGREEMENT,
                                          crop.FLAG_WATERMARK_UNCERTAIN, crop.FLAG_MULTIPLE_POSITIONS,
                                          crop.FLAG_OUTLIER_DISCARDED, crop.FLAG_CANCELLED}))
def test_a_box_with_any_blocking_flag_is_not_auto_applicable(flag):
    assert not crop.CropResult(box=BOX, flagged=flag).auto_applicable
    # Composed after an informational flag (the order detect_crop() composes in).
    assert not crop.CropResult(box=BOX, flagged=f"{crop.FLAG_NO_SPEECH}+{flag}").auto_applicable
    assert not crop.CropResult(box=BOX, flagged=f"{flag}+{crop.FLAG_SPEECH_PROBES_EXHAUSTED}").auto_applicable


@pytest.mark.parametrize("flagged", [None, crop.FLAG_NO_SPEECH, crop.FLAG_STATIC_CONTENT,
                                     crop.FLAG_CEILING_EXCEEDED, crop.FLAG_UNKNOWN_REJECTION])
def test_no_box_is_never_auto_applicable(flagged):
    assert not crop.CropResult(box=None, flagged=flagged).auto_applicable


def test_an_unrecognised_flag_blocks():
    assert not crop.CropResult(box=BOX, flagged="something-new?").auto_applicable
    assert not crop.CropResult(box=BOX, flagged=f"{crop.FLAG_NO_SPEECH}+something-new?").auto_applicable


def test_a_cancelled_detection_with_a_partial_box_is_not_auto_applicable(monkeypatch):
    """Cancellation keeps whatever box the evidence so far gives -- possibly
    clipped -- so the result must say it cannot be applied."""
    calls = {"n": 0}

    def cancel_after_first_batch():
        calls["n"] += 1
        return calls["n"] > 1

    result = _detect_crop_with_fakes(
        monkeypatch, [float(t) for t in range(20, 40)],
        lambda t: ([1.0], [_poly(400 + int(t), 980, 1500, 1030)]),
        cancel_check=cancel_after_first_batch,
    )
    assert result.box is not None and crop.FLAG_CANCELLED in result.flagged
    assert not result.auto_applicable


# --- Files without an audio stream ------------------------------------------


class _BrightBoxDetector:
    """Detection engine stand-in: one polygon around the bright pixels of
    each frame it is given, scored 1.0; nothing on a dark frame."""

    def __init__(self):
        self.frames_seen = 0

    def predict(self, frames):
        results = []
        for frame in frames:
            self.frames_seen += 1
            ys, xs = np.nonzero(frame.max(axis=2) > 128)
            if len(xs) == 0:
                results.append({"dt_scores": [], "dt_polys": []})
            else:
                results.append({"dt_scores": [1.0],
                                "dt_polys": [_poly(xs.min(), ys.min(), xs.max(), ys.max())]})
        return results


def test_detect_crop_on_a_video_only_file_probes_uniformly_and_flags_no_speech(video_only_clip):
    """A file with no audio stream at all gets what spec 7.1 promises files
    with no speech: uniform probing over the 40-60% window, a box, and the
    no-speech flag -- not an ffmpeg error that skips the file."""
    engine = _BrightBoxDetector()
    result = crop.detect_crop(str(video_only_clip), 20.0, engine)

    assert result.flagged == crop.FLAG_NO_SPEECH
    assert result.box is not None
    _, y, _, h = result.box
    assert y <= 300 and y + h >= 330, f"box {result.box} must contain the bar (y 300-330)"
    uniform = set(crop._uniform_probe_times(20.0))
    assert result.sample_pts and set(result.sample_pts) <= uniform
    assert result.hit_pts and all(int(t) % 2 == 0 for t in result.hit_pts)


def test_detect_crop_still_raises_when_the_audio_stream_cannot_be_decoded(undecodable_audio_clip):
    with pytest.raises(subprocess.CalledProcessError):
        crop.detect_crop(str(undecodable_audio_clip), 4.0, _BrightBoxDetector())


def test_cancelling_while_audio_is_extracted_returns_a_cancelled_result_promptly(
        synthetic_audio_video, tmp_path, monkeypatch):
    """M6: detect_crop's cancel_check reaches audio extraction, so Cancel does
    not wait for ffmpeg; the result is cancelled with nothing probed (not
    no-speech, which would claim the file is silent)."""
    import sys
    import time

    # A Python script, not a shell script: it has to be a real process that
    # kill() can end.  (Killing a .bat on Windows leaves its child holding the
    # pipes open, so the call would not return promptly and the test would
    # prove nothing.)  ffmpeg ships with the app, so the resolver is patched
    # rather than PATH.
    real = ffmpeg_tool.ffmpeg_path()
    script = tmp_path / "fake_ffmpeg.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "args = sys.argv[1:]\n"
        "if '-vn' in args:\n"
        "    time.sleep(8)\n"
        "    sys.exit(0)\n"
        f"sys.exit(subprocess.call([{real!r}, *args]))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ffmpeg_tool, "ffmpeg_argv",
                        lambda *args: [sys.executable, str(script), *args])

    started = time.monotonic()
    result = crop.detect_crop(str(synthetic_audio_video), 10.0, _BrightBoxDetector(),
                              cancel_check=lambda: time.monotonic() - started > 0.3)

    assert time.monotonic() - started < 3.0
    assert result.flagged == crop.FLAG_CANCELLED
    assert result.box is None and result.probes_used == 0 and not result.auto_applicable


@pytest.mark.parametrize("score, accepted", [
    (0.83, True),        # a plain white subtitle on a soft background, PP-OCRv6's usual reading
    (0.814, True),       # the lowest true reading measured on a real subtitle band
    (0.75, True),        # the threshold itself is accepted (>=, not >)
    (0.74, False),
    (0.0, False),
])
def test_the_detector_score_threshold_accepts_the_scores_pp_ocrv6_actually_gives(
        monkeypatch, score, accepted):
    """PP-OCRv6 scores real subtitle text at 0.80-0.87, far below the 0.97 the
    PaddleOCR detector gave, so the old 0.9 threshold accepted nothing and auto
    crop reported "no text found" on files whose subtitles were visible.  This
    pins the calibrated value against those readings: anything at or above the
    measured range's floor must pass, and a score below it must not."""
    result = _detect_crop_with_fakes(monkeypatch, [10.0, 10.8, 11.6, 12.4, 13.2],
                                     lambda t: ([score], [_poly(400, 980, 1500, 1030)]))
    assert (result.box is not None) is accepted
    assert crop.DT_SCORE_THRESHOLD == 0.75


# --------------------------------------------------------------------------
# The shape filter (_drop_tall_polys)
#
# Measured on the two reference clips in test_media/. Accepted subtitle-line
# polygon heights were 115-152 px on the long clip and 138-150 px on the short
# one, i.e. 0.92-1.14x the median line height, while a hand silhouette the
# detector also boxed came out 2.09-2.45x. Those two clips failed in DIFFERENT
# ways, which is why the filter has to be per-POLY and not a baseline-cluster
# rule: on the long clip the silhouette sat 0.83 line heights above the
# subtitle, close enough for the adjacency exception to fold it in (the union
# then hit 32% of frame height and tripped MAX_CROP_HEIGHT_FRAC -> box None),
# and on the short clip it shared a frame with the subtitle, so the per-frame
# union swallowed it and its bottom edge clustered perfectly with every other
# frame.
# --------------------------------------------------------------------------

def test_a_tall_detection_above_the_subtitle_baseline_is_dropped():
    # The long clip's failure: a 284px silhouette ~0.8 line heights above a
    # 125px subtitle line. Unioned, it inflates the box past the height cap.
    frames = [
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 700, 1500, 984)],       # silhouette, 284px tall, ends above
        [_poly(400, 980, 1500, 1030)],
    ]
    filtered, dropped = crop._drop_tall_polys(frames, 1080, 0.55)

    assert dropped == 1
    assert filtered[2] == [], "the silhouette's frame keeps no poly"
    assert [len(f) for i, f in enumerate(filtered) if i != 2] == [1, 1, 1]


def test_a_tall_detection_on_the_baseline_is_kept_as_a_merged_two_liner():
    # A genuine two-line subtitle merged into ONE polygon is tall too (about
    # 2.3x), but it still ENDS on the same baseline as every one-line frame.
    # That is the whole escape hatch: dropping these would lose real lines.
    frames = [
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 740, 1500, 1032)],      # two lines in one poly, ends on baseline
        [_poly(400, 980, 1500, 1030)],
    ]
    filtered, dropped = crop._drop_tall_polys(frames, 1080, 0.55)

    assert dropped == 0
    assert filtered == frames


def test_a_tall_detection_sharing_a_frame_with_the_subtitle_is_dropped():
    # The short clip's failure: silhouette and subtitle in the SAME frame, so
    # the per-frame union covers both and the union's bottom edge clusters
    # with every other frame -- baseline clustering cannot see it at all.
    frames = [
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 600, 1500, 960), _poly(400, 980, 1500, 1030)],   # same frame
        [_poly(400, 980, 1500, 1030)],
    ]
    filtered, dropped = crop._drop_tall_polys(frames, 1080, 0.55)

    assert dropped == 1
    assert len(filtered[2]) == 1
    assert np.array_equal(filtered[2][0], _poly(400, 980, 1500, 1030))


def test_too_few_samples_means_no_filtering():
    # Two in-band polys cannot establish a "typical line height"; guessing one
    # would be worse than leaving a possible false positive in.
    frames = [[_poly(400, 600, 1500, 960)], [_poly(400, 980, 1500, 1030)]]
    filtered, dropped = crop._drop_tall_polys(frames, 1080, 0.55)

    assert dropped == 0
    assert filtered == frames


def test_polys_outside_the_band_are_left_alone():
    # A tall shape above the band cutoff is not this filter's business: the
    # band already excluded it, and dropping it would make the count lie.
    frames = [[_poly(400, 100, 1500, 400)] for _ in range(5)]
    filtered, dropped = crop._drop_tall_polys(frames, 1080, 0.55)

    assert dropped == 0
    assert filtered == frames


def test_a_malformed_polygon_does_not_crash_the_filter():
    # Detectors are external; anything unreadable must read as "malformed"
    # (the documented _poly_extent contract), not raise out of crop detection.
    frames = [[_poly(400, 980, 1500, 1030)] for _ in range(4)]
    frames.append(["something"])
    filtered, dropped = crop._drop_tall_polys(frames, 1080, 0.55)

    assert dropped == 0
    assert filtered[-1] == ["something"], "unparseable polys are passed through"


def test_the_shape_filter_keeps_the_frame_list_aligned():
    # kept_idx / frame_times index into this list, so its length and order must
    # survive filtering exactly.
    frames = [[_poly(400, 980, 1500, 1030)] for _ in range(3)]
    frames.insert(1, [_poly(400, 700, 1500, 984)])
    frames.append([_poly(400, 980, 1500, 1030)])

    filtered, dropped = crop._drop_tall_polys(frames, 1080, 0.55)

    assert len(filtered) == len(frames)
    assert dropped == 1
    assert filtered[1] == []


def test_the_tall_poly_ratio_sits_in_the_measured_gap():
    # Real lines measured 0.92-1.14x their median height and the silhouette
    # 2.09-2.45x. The ratio must reject the silhouette while keeping any
    # genuine line, and must stay well clear of both ends of that gap.
    assert 1.14 < crop.TALL_POLY_HEIGHT_RATIO < 2.09
    assert crop.TALL_POLY_HEIGHT_RATIO == 1.6


# --------------------------------------------------------------------------
# The shape flag's severity (_shape_rejection_clear)
#
# The flag has two meanings and they are not equally doubtful. A dropped
# detection that OVERLAPS the box might have been part of the same text block,
# so the box could be clipping it -- blocking. One that sits entirely ABOVE the
# box cannot be a line the box covers, and being over TALL_POLY_HEIGHT_RATIO
# line heights it is not a subtitle line at all: on the reference clips the
# dropped detections are a hand silhouette and a vertical name-plate column,
# neither readable as a horizontal line. Measured on both clips: with the
# filter the box is (576, 1428, 2688, 153) / (576, 1398, 2688, 160); with it
# disabled BOTH return box=None, so excluding these is what makes a box exist.
# --------------------------------------------------------------------------

def test_a_dropped_detection_above_the_box_is_not_a_doubt_about_the_box():
    frames = [
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 700, 1500, 984)],       # 284px, ends at 984
        [_poly(400, 980, 1500, 1030)],
    ]
    box = (400, 1000, 1100, 60)             # top edge 1000, below the drop's 984

    assert crop._shape_rejection_clear(frames, 1080, 0.55, box) is True


def test_a_dropped_detection_overlapping_the_box_stays_a_doubt():
    # Tall (375px), off-baseline by 45px (over the 32px tolerance, so it IS
    # dropped), but its bottom edge (1075) is below the box's top (1000): it
    # overlaps what the box covers, so the drop could have removed part of
    # that text block. A tall poly ending ON the baseline would not be dropped
    # at all -- that is the escape hatch the previous test pins.
    frames = [
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 980, 1500, 1030)],
        [_poly(400, 700, 1500, 1075)],
        [_poly(400, 980, 1500, 1030)],
    ]
    box = (400, 1000, 1100, 60)

    assert crop._drop_tall_polys(frames, 1080, 0.55)[1] == 1, "the fixture must actually drop"
    assert crop._shape_rejection_clear(frames, 1080, 0.55, box) is False


def test_no_box_means_no_verdict_about_the_box():
    frames = [[_poly(400, 700, 1500, 984)] for _ in range(4)]

    assert crop._shape_rejection_clear(frames, 1080, 0.55, None) is False


def test_too_little_evidence_never_reads_as_clear():
    # Under TALL_POLY_MIN_SAMPLES there is no decision at all, so nothing may
    # be called "excluded safely" either.
    frames = [[_poly(400, 980, 1500, 1030)], [_poly(400, 700, 1500, 984)]]

    assert crop._shape_rejection_clear(frames, 1080, 0.55, (400, 1000, 1100, 60)) is False


def test_the_clear_flag_is_informational_and_the_overlapping_one_is_blocking():
    assert crop.FLAG_SHAPE_EXCLUDED in crop.INFORMATIONAL_FLAGS
    assert crop.FLAG_SHAPE_REJECTED in crop.BLOCKING_FLAGS
    assert crop.FLAG_SHAPE_EXCLUDED not in crop.BLOCKING_FLAGS


# --------------------------------------------------------------------------
# The probe window's minimum span (_probe_window)
#
# (0.40, 0.60) of the duration skips a full episode's titles and credits, which
# is a statement about FRACTIONS and stops working on short files: a 17.4 s
# clip gives a 3.5 s window, and vad.probe_times() spaces candidates ~2.5 s
# apart, so it returned ONE candidate and the box came from one frame --
# "low-agreement" despite a correct box. Convergence needs
# CONVERGENCE_STABLE_ROUNDS * PROBE_BATCH_SIZE candidates to be reachable at
# all. Measured on test_media/test_video_2.mp4: 1 candidate / 1 sample without
# the floor, 7 candidates / 7 samples with it, box unchanged. On a 349 s clip
# the floor changes nothing.
# --------------------------------------------------------------------------

def test_a_long_file_keeps_the_fractional_window():
    # 349 s: the fractional window is already 70 s, far past the floor.
    assert crop._probe_window(349.2) == (crop.PROBE_WINDOW_START_FRAC,
                                         crop.PROBE_WINDOW_END_FRAC)


def test_a_short_file_widens_the_window_about_its_centre():
    start, end = crop._probe_window(17.36)

    assert end - start > crop.PROBE_WINDOW_END_FRAC - crop.PROBE_WINDOW_START_FRAC
    assert (start + end) / 2 == pytest.approx(
        (crop.PROBE_WINDOW_START_FRAC + crop.PROBE_WINDOW_END_FRAC) / 2)
    # 17.36 s cannot reach the 25 s floor without covering the whole file, so
    # this is the "shorter than the floor" case: all of it.
    assert (start, end) == (0.0, 1.0)


def test_a_file_just_past_the_floor_gets_exactly_the_floor():
    duration = 60.0                      # 20% of it is 12 s, under the floor

    start, end = crop._probe_window(duration)

    assert duration * (end - start) == pytest.approx(crop.PROBE_WINDOW_MIN_SPAN_SEC)
    assert start > 0.0 and end < 1.0


def test_a_file_shorter_than_the_floor_uses_all_of_itself():
    start, end = crop._probe_window(10.0)

    assert (start, end) == (0.0, 1.0)


def test_the_floor_is_enough_for_convergence_to_be_reachable():
    # The whole point of the floor: the window must be able to supply the
    # candidates the convergence stop needs, at the spacing probe_times() uses.
    needed = crop.CONVERGENCE_STABLE_ROUNDS * crop.PROBE_BATCH_SIZE
    spacing = 2.5                        # vad._PEAK_TARGET_SPACING_SEC
    assert crop.PROBE_WINDOW_MIN_SPAN_SEC >= needed * spacing


def test_the_floor_does_not_move_the_window_off_centre():
    for duration in (20.0, 30.0, 60.0, 120.0, 349.2):
        start, end = crop._probe_window(duration)
        assert start >= 0.0 and end <= 1.0
        assert start <= end
        if duration * 0.2 < crop.PROBE_WINDOW_MIN_SPAN_SEC:
            assert (start + end) / 2 == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Clip 3: the subtitle must win against the background it shares the band with
#
# test_media/test_video_3.mp4 (1920x1080) is the case that motivated the
# text-mass ranking and the line-shaped population. Its bottom 55% band holds
# BOTH the subtitle (three 400-464px lines, baselines 1056-1074) and a set of
# background detections: a bilibili watermark, small on-screen labels and
# pieces of character art, in six boxes 25-114px wide at baselines 656-858.
# Counting members made the fragments win 6 to 3, and their union (0, 542,
# 1758, 858) tripped MAX_CROP_HEIGHT_FRAC, so auto-crop returned None on a
# file whose subtitles are plainly visible. Measured before the fix:
# box=None, flagged 'ceiling-exceeded+multiple-positions?+shape-rejected?'.
# --------------------------------------------------------------------------

CLIP3_FRAGMENTS = [
    _poly(1486, 831, 1507, 858),   # 21px wide, baseline 858
    _poly(544, 693, 605, 719),     # 61px, baseline 719
    _poly(37, 698, 70, 716),       # 33px, baseline 716
    _poly(1696, 773, 1744, 820),   # 48px, baseline 820
    _poly(0, 678, 25, 700),        # 25px, baseline 700
    _poly(527, 657, 580, 680),     # 53px, baseline 680
    _poly(543, 656, 599, 686),     # 56px, baseline 686
    _poly(1717, 795, 1758, 835),   # 41px, baseline 835
    _poly(1251, 542, 1365, 714),   # 114px, baseline 714
]
CLIP3_SUBTITLE = [
    _poly(765, 955, 1165, 1074),   # 400px wide, baseline 1074
    _poly(727, 974, 1191, 1056),   # 464px, baseline 1056
    _poly(727, 972, 1191, 1056),   # 464px, baseline 1056
]


def _clip3_frames():
    """The 13 probe frames of clip 3's speech window, in probe order, as
    (subtitle polys, fragment polys) pairs -- the measured shapes, not
    hand-picked ones."""
    return [
        [[], [CLIP3_FRAGMENTS[0]]],
        [CLIP3_SUBTITLE[0:1], []],
        [[], []],
        [[], [CLIP3_FRAGMENTS[1]]],
        [[], [CLIP3_FRAGMENTS[2]]],
        [CLIP3_SUBTITLE[1:2], []],
        [[], [CLIP3_FRAGMENTS[3]]],
        [[], [CLIP3_FRAGMENTS[4]]],
        [[], [CLIP3_FRAGMENTS[8]]],
        [CLIP3_SUBTITLE[2:3], []],
        [[], [CLIP3_FRAGMENTS[5]]],
        [[], [CLIP3_FRAGMENTS[6]]],
        [[], [CLIP3_FRAGMENTS[7]]],
    ]


def test_the_most_hit_baseline_is_not_the_subtitle_on_clip_3():
    """Pins the failure itself: by member count the fragments win, which is
    exactly why count cannot be the ranking rule."""
    frames = _clip3_frames()
    polys_per_frame = [sub + frag for sub, frag in frames]

    extents = crop._per_frame_extents(polys_per_frame, FRAME[1], 0.55)
    accepted = [i for i, e in enumerate(extents) if e is not None]
    clusters = crop._cluster_by_baseline(
        [(i, extents[i][3]) for i in accepted], FRAME[1] * crop.BASELINE_CLUSTER_TOLERANCE_FRAC)
    clusters.sort(key=len, reverse=True)

    assert len(clusters[0]) > len(clusters[1]), (
        "the fragments' cluster must out-count the subtitle's for this test to mean anything")
    assert len(clusters[0]) == 6 and len(clusters[1]) == 3


def test_clip_3_gets_a_box_covering_its_subtitle():
    """The fix, end to end on the measured shapes: the box exists, covers the
    subtitle's own rows, and does not reach the fragments above it."""
    frames = _clip3_frames()
    polys_per_frame = [sub + frag for sub, frag in frames]
    times = [68.27, 86.21, 87.43, 88.39, 90.03, 90.81, 92.33, 93.47, 94.45,
             95.65, 96.73, 99.83, 83.39]

    box = crop.aggregate_box(polys_per_frame, FRAME, 0.55, None, sample_times=times)

    assert box is not None, "clip 3's subtitle is plainly visible; a None box is the bug"
    x, y, w, h = box
    assert w == int(FRAME[0] * crop.CROP_WIDTH_FRACTION)
    assert x == (FRAME[0] - w) // 2
    assert y <= 955, f"the box must reach the subtitle's top row (955px): {box}"
    assert y + h >= 1074, f"the box must reach the subtitle's baseline (1074px): {box}"
    # Nothing from the fragment band (baselines 656-858) may pull the top up.
    assert y > 858, f"the box must not be inflated up to the background art: {box}"


def test_clip_3_ranks_by_text_mass_not_member_count():
    """The rule itself, stated as a property: a cluster carrying more total
    text width outranks one with more members but less text."""
    frames = _clip3_frames()
    polys_per_frame = [sub + frag for sub, frag in frames]
    times = [float(i) for i in range(len(frames))]

    union, kept_idx, _watermark, position_flag = crop._union_extent_detailed(
        polys_per_frame, FRAME[1], 0.55, times)

    assert union is not None
    # The subtitle's three frames (indices 1, 5, 9) are the kept set.
    assert sorted(kept_idx) == [1, 5, 9], kept_idx
    assert union[1] <= 955 and union[3] >= 1074
    # The fragments were left out for a stated reason, not silently.
    assert position_flag is not None
    assert crop.FLAG_NARROW_EXCLUDED in position_flag


def test_narrow_excluded_is_informational_so_the_box_still_applies():
    """A measured exclusion is not a doubt: the user should not have to
    review a box the detector is sure about."""
    box = (288, 952, 1344, 125)
    result = crop.CropResult(box=box, flagged=crop.FLAG_NARROW_EXCLUDED)

    assert result.auto_applicable
    assert crop.FLAG_NARROW_EXCLUDED in crop.INFORMATIONAL_FLAGS
    assert crop.FLAG_NARROW_EXCLUDED not in crop.BLOCKING_FLAGS
    assert not crop.CropResult(box=box, flagged=crop.FLAG_OUTLIER_DISCARDED).auto_applicable


def test_a_line_shaped_second_position_is_still_folded_in():
    """The narrow test must not disable the repositioned-subtitle case: a
    cluster of full-width lines at a different baseline still counts."""
    normal = [_poly(400, 980, 1500, 1030)]      # 1100px wide, baseline 1030
    moved = [_poly(400, 850, 1500, 900)]        # 1100px wide, baseline 900
    polys_per_frame = [normal] * 8 + [moved] * 2
    times = [float(t) for t in range(10)]

    union, _agreed, _watermark, position_flag = crop._union_extent(
        polys_per_frame, FRAME[1], 0.55, times)

    assert union is not None
    assert union[1] <= 850, f"a full-width second position must be folded in: {union}"
    assert crop.FLAG_MULTIPLE_POSITIONS in (position_flag or "")
    assert crop.FLAG_NARROW_EXCLUDED not in (position_flag or "")


def test_the_line_height_population_is_the_line_shaped_polys_only():
    """_tall_poly_decision()'s estimate: with nine narrow fragments and three
    real lines in band, "one line" is the lines' 84px median, not the
    fragments' 35px one. That estimate is what decides which boxes get
    dropped as too tall, so it must not be taken from the fragments."""
    frames = _clip3_frames()
    polys_per_frame = [sub + frag for sub, frag in frames]

    decision = crop._tall_poly_decision(polys_per_frame, FRAME[1], 0.55)

    assert decision is not None
    _parsed, tall_limit, _baseline, _tolerance, line_height = decision
    # The three subtitle lines are 83-119px tall; their median is 84px.
    assert 80 <= line_height <= 90, f"line height came from the fragments: {line_height}"
    assert tall_limit == pytest.approx(line_height * crop.TALL_POLY_HEIGHT_RATIO)
    assert tall_limit > 119, "the real subtitle lines must not exceed the tall limit"


def test_a_tall_false_positive_is_still_dropped_with_the_new_population():
    """The filter must keep doing its original job on the same evidence."""
    frames = _clip3_frames()
    polys_per_frame = [sub + frag for sub, frag in frames]

    _filtered, dropped = crop._drop_tall_polys(polys_per_frame, FRAME[1], 0.55)

    assert dropped == 1, "the 114x172 background figure must still be dropped"
