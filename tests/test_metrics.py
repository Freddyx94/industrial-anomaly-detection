"""Metrics against small examples calculated by hand (the working is in each docstring)."""

import numpy as np
import pytest

from inspection.metrics import auroc, image_auroc, pixel_auroc, pro_auc, pro_curve


def test_auroc_hand_example() -> None:
    """Positives 0.35 and 0.8, negatives 0.1 and 0.4. Of the 4 positive-negative pairs, the
    positive wins 3 (0.35 > 0.1, 0.8 > 0.1, 0.8 > 0.4) and loses 1 (0.35 < 0.4): 3/4."""
    assert auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)


def test_auroc_ties_count_half() -> None:
    """Positives 0.5 and 0.9, negatives 0.1 and 0.5. Wins: 0.5 > 0.1, 0.9 > 0.1, 0.9 > 0.5;
    the pair 0.5 vs 0.5 is a tie and counts half: (3 + 0.5) / 4."""
    assert auroc([0.1, 0.5, 0.5, 0.9], [0, 0, 1, 1]) == pytest.approx(0.875)


def test_auroc_perfect_reversed_and_constant() -> None:
    labels = [0, 0, 1, 1]
    assert auroc([1, 2, 3, 4], labels) == 1.0
    assert auroc([4, 3, 2, 1], labels) == 0.0
    assert auroc([7, 7, 7, 7], labels) == 0.5  # all ties: no information


def test_auroc_needs_both_classes() -> None:
    with pytest.raises(ValueError, match="positive and one negative"):
        auroc([0.2, 0.9], [1, 1])


def test_image_and_pixel_auroc_use_all_values() -> None:
    assert image_auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    maps = np.array([[[0.1, 0.4]], [[0.35, 0.8]]])  # 2 images of 1 x 2 pixels
    masks = np.array([[[0, 0]], [[1, 1]]], dtype=bool)
    assert pixel_auroc(maps, masks) == pytest.approx(0.75)


def _row(values: list[float]) -> np.ndarray:
    """One image of 1 x len(values) pixels, as an (N=1, H=1, W) array."""
    return np.array([[values]], dtype=float)


def test_pro_hand_example_small_region_counts_as_much_as_large() -> None:
    """One image, 1 x 6 pixels: mask [1, 0, 1, 1, 1, 0] has region A (1 pixel) and region B
    (3 pixels); the 2 zeros are good pixels.

    Scores from high to low: A 0.9 -> A fully found, PRO = (1 + 0) / 2 = 0.5;
    good 0.5 -> FPR 0.5; B 0.3 (all 3 tied) -> PRO 1.0; good 0.1 -> FPR 1.0.
    Curve: (0, 0) (0, 0.5) (0.5, 0.5) (0.5, 1) (1, 1).
    Area up to FPR 1.0: 0.5 * 0.5 + 0.5 * 1 = 0.75. Up to FPR 0.3: 0.3 * 0.5 / 0.3 = 0.5.
    Region A has 1 of the 4 defect pixels but counts for half of PRO.
    """
    maps = _row([0.9, 0.5, 0.3, 0.3, 0.3, 0.1])
    masks = _row([1, 0, 1, 1, 1, 0]).astype(bool)
    fpr, pro = pro_curve(maps, masks)
    np.testing.assert_allclose(fpr, [0, 0, 0.5, 0.5, 1])
    np.testing.assert_allclose(pro, [0, 0.5, 0.5, 1, 1])
    assert pro_auc(maps, masks, max_fpr=1.0) == pytest.approx(0.75)
    assert pro_auc(maps, masks, max_fpr=0.3) == pytest.approx(0.5)


def test_pro_regions_are_8_connected() -> None:
    """Mask [[1, 0, 0], [0, 1, 1]]: the corner-touching pixels form ONE region of 3 pixels.

    Scores: the top-left defect pixel 0.9, the 3 good pixels 0.5, 0.4, 0.3, the other two defect
    pixels 0.1. After 0.9: PRO = 1/3 at FPR 0; the good pixels take FPR to 1 at PRO 1/3; then PRO
    reaches 1. Area up to FPR 1 = 1/3. (With 4-connected regions it would be 1/2.)
    """
    maps = np.array([[[0.9, 0.5, 0.4], [0.3, 0.1, 0.1]]])
    masks = np.array([[[1, 0, 0], [0, 1, 1]]], dtype=bool)
    assert pro_auc(maps, masks, max_fpr=1.0) == pytest.approx(1 / 3)


def test_pro_counts_false_positives_in_good_images() -> None:
    """Image 1 as in the hand example; image 2 is a good image whose 6 pixels all score 0.95,
    above every defect pixel. FPR now has 8 good pixels; the first step is 6/8 = 0.75 at PRO 0,
    which is beyond FPR 0.3, so the area up to 0.3 is 0."""
    maps = np.concatenate([_row([0.9, 0.5, 0.3, 0.3, 0.3, 0.1]), _row([0.95] * 6)])
    masks = np.concatenate([_row([1, 0, 1, 1, 1, 0]), _row([0] * 6)]).astype(bool)
    assert pro_auc(maps, masks, max_fpr=0.3) == 0.0


def test_pro_perfect_map_is_one() -> None:
    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[0, 1:3, 1:3] = True
    assert pro_auc(masks.astype(float), masks) == pytest.approx(1.0)


def test_pro_needs_a_defect_region() -> None:
    with pytest.raises(ValueError, match="defect region"):
        pro_auc(np.zeros((1, 2, 2)), np.zeros((1, 2, 2), dtype=bool))
