"""Thresholds and their confusion counts, against small examples worked out by hand."""

import math

import numpy as np
import pytest

from inspection.thresholds import confusion, decide, threshold_from_good


def test_percentile_hand_examples() -> None:
    """Good scores 1, 2, 3, 4, 5. The 50th percentile is the middle value 3. The 95th lies 95% of
    the way from the first to the last of the 5 sorted values: position 0.95 * 4 = 3.8, so 80% of
    the way from 4 to 5 = 4.8. The 100th is the highest score, 5."""
    good = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
    assert threshold_from_good(good, 50) == pytest.approx(3.0)
    assert threshold_from_good(good, 95) == pytest.approx(4.8)
    assert threshold_from_good(good, 100) == pytest.approx(5.0)


def test_percentile_input_checks() -> None:
    with pytest.raises(ValueError, match="at least one"):
        threshold_from_good(np.array([]), 95)
    with pytest.raises(ValueError, match="finite"):
        threshold_from_good(np.array([1.0, np.nan]), 95)
    with pytest.raises(ValueError, match="between 0 and 100"):
        threshold_from_good(np.array([1.0, 2.0]), 101)


def test_score_at_the_threshold_counts_as_good() -> None:
    """With the highest good score as the threshold, that image itself is not rejected."""
    assert decide(np.array([1.0, 2.0, 2.5]), 2.0).tolist() == [False, False, True]


def test_confusion_hand_example() -> None:
    """Threshold 0.5. Good: 0.1 and 0.3 accepted, 0.7 rejected (1 of 3 = 1/3).
    Defects: 0.6 and 0.9 caught, 0.2 missed (2 of 3)."""
    scores = np.array([0.1, 0.3, 0.7, 0.6, 0.9, 0.2])
    labels = np.array([0, 0, 0, 1, 1, 1])
    result = confusion(scores, labels, 0.5)
    assert result["good accepted"] == 2 and result["good rejected"] == 1
    assert result["defects caught"] == 2 and result["defects missed"] == 1
    assert result["false reject rate"] == pytest.approx(1 / 3)
    assert result["detection rate"] == pytest.approx(2 / 3)


def test_confusion_without_defects_has_no_detection_rate() -> None:
    result = confusion(np.array([0.1, 0.9]), np.array([0, 0]), 0.5)
    assert result["false reject rate"] == pytest.approx(0.5)
    assert math.isnan(result["detection rate"])


def test_confusion_input_checks() -> None:
    with pytest.raises(ValueError, match="same length"):
        confusion(np.array([0.1, 0.2]), np.array([0]), 0.5)
    with pytest.raises(ValueError, match="0 \\(good\\) or 1"):
        confusion(np.array([0.1, 0.2]), np.array([0, 2]), 0.5)
