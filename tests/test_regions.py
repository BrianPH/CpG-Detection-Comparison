import numpy as np

from cpg.regions import (
    clip_intervals,
    intervals_to_mask,
    mask_to_intervals,
    merge_intervals,
    segments,
)


def test_merge_intervals_joins_overlapping_and_touching():
    assert merge_intervals([(0, 5), (5, 10), (20, 30), (25, 28)]) == [(0, 10), (20, 30)]


def test_merge_intervals_keeps_disjoint_apart():
    assert merge_intervals([(0, 5), (10, 15)]) == [(0, 5), (10, 15)]


def test_clip_intervals_drops_fully_outside():
    assert clip_intervals([(0, 10), (50, 60)], 5, 55) == [(5, 10), (50, 55)]


def test_bed_interval_covers_exactly_the_expected_number_of_bases():
    # BED [10, 20) covers exactly 10 bases.
    mask = intervals_to_mask([(10, 20)], 30)
    assert mask.sum() == 10
    assert mask[10] and not mask[20]


def test_intervals_mask_roundtrip_is_identity():
    original = [(3, 8), (10, 11), (20, 25)]
    length = 40
    mask = intervals_to_mask(original, length)
    assert mask_to_intervals(mask) == original


def test_segments_excludes_runs_containing_excluded_base():
    codes = np.array([0, 1, 2, 4, 4, 3, 0, 1, 4, 2, 3, 0, 1], dtype=np.uint8)
    # valid runs: [0:3) len 3, [5:8) len 3, [9:13) len 4
    assert segments(codes, min_len=1) == [(0, 3), (5, 8), (9, 13)]


def test_segments_respects_min_len():
    codes = np.array([0, 1, 4, 2, 4, 1, 2, 3, 0], dtype=np.uint8)
    # valid runs: [0:2) len 2, [3:4) len 1, [5:9) len 4
    assert segments(codes, min_len=2) == [(0, 2), (5, 9)]
