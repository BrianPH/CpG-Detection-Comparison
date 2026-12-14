import numpy as np

from cpg.evaluate import add_confusions, call_lengths, confusion, metrics


def test_confusion_hand_built_example():
    # 10 positions, all valid. Truth island at [2,6), pred island at [4,8).
    truth = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    pred = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=bool)
    valid = np.ones(10, dtype=bool)

    c = confusion(pred, truth, valid)
    # TP: positions 4,5 (both true and pred) = 2
    # FP: positions 6,7 (pred but not truth) = 2
    # FN: positions 2,3 (truth but not pred) = 2
    # TN: positions 0,1,8,9 = 4
    assert c == {"TP": 2, "FP": 2, "TN": 4, "FN": 2}


def test_confusion_respects_valid_mask():
    truth = np.array([1, 1, 0, 0], dtype=bool)
    pred = np.array([1, 0, 0, 1], dtype=bool)
    valid = np.array([True, True, True, False])  # last position excluded

    c = confusion(pred, truth, valid)
    assert c == {"TP": 1, "FP": 0, "TN": 1, "FN": 1}


def test_metrics_from_hand_built_confusion():
    c = {"TP": 2, "FP": 2, "TN": 4, "FN": 2}
    m = metrics(c)
    assert m["sensitivity"] == 2 / 4
    assert m["specificity"] == 4 / 6
    assert m["precision"] == 2 / 4
    expected_f1 = 2 * (2 / 4) * (2 / 4) / ((2 / 4) + (2 / 4))
    assert abs(m["f1"] - expected_f1) < 1e-9


def test_metrics_nan_on_zero_denominator():
    c = {"TP": 0, "FP": 0, "TN": 10, "FN": 0}
    m = metrics(c)
    assert m["sensitivity"] != m["sensitivity"]  # NaN
    assert m["precision"] != m["precision"]  # NaN
    assert m["specificity"] == 1.0


def test_add_confusions_sums_fields():
    c1 = {"TP": 1, "FP": 2, "TN": 3, "FN": 4}
    c2 = {"TP": 5, "FP": 6, "TN": 7, "FN": 8}
    assert add_confusions(c1, c2) == {"TP": 6, "FP": 8, "TN": 10, "FN": 12}


def test_call_lengths():
    lengths = call_lengths([(0, 10), (20, 25), (30, 31)])
    assert list(lengths) == [10, 5, 1]
