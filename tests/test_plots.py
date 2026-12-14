from cpg.plots import _score_range_with_tau


def test_score_range_widens_to_include_tau_above_range():
    # Every window scores above tau (a strong CpG-island promoter): the
    # reference line must not fall outside the plotted range.
    lo, hi = _score_range_with_tau(2.0, 5.0, tau=0.0)
    assert lo <= 0.0 <= hi


def test_score_range_widens_to_include_tau_below_range():
    lo, hi = _score_range_with_tau(-5.0, -2.0, tau=0.0)
    assert lo <= 0.0 <= hi


def test_score_range_unchanged_when_tau_already_inside():
    assert _score_range_with_tau(-1.0, 1.0, tau=0.0) == (-1.0, 1.0)


def test_score_range_unchanged_when_tau_is_none():
    assert _score_range_with_tau(-1.0, 1.0, tau=None) == (-1.0, 1.0)
