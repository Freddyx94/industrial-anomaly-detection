"""Evaluation metrics for anomaly detection: image AUROC, pixel AUROC, PRO and the peak hit, plus
a paired bootstrap that shows whether a difference in image AUROC between two methods could be
chance.

Why our own code: these three numbers decide every comparison in this project, so we want to
understand exactly what they measure. Each function is tested on small hand-calculated examples
(tests/test_metrics.py) and was checked once against MVTec's official evaluation script
(Stage 2: same results to 10 decimals, see results/stage2_official_check.csv).

Conventions: a higher score means "more likely defective". Labels and masks are True (or 1) for
defective images / defect pixels.
"""

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

# 8-connected regions: pixels that touch only at a corner belong to the same defect region.
# MVTec's official evaluation script uses the same structure.
_REGION_STRUCTURE = np.ones((3, 3), dtype=int)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve.

    It equals the probability that a randomly chosen positive (defect) gets a higher score than
    a randomly chosen negative (good); a tie counts as half. 1.0 = every defect above every good
    one, 0.5 = no better than random, 0.0 = exactly the wrong order. It does not need a
    threshold, and it does not depend on how many positives and negatives there are.

    Computed from ranks (the Mann-Whitney U statistic): sort all scores, give each its rank
    (ties get the average rank), and count how far the positives' ranks are above the lowest
    possible.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs at least one positive and one negative example")
    ranks = rankdata(scores)  # 1 = lowest score; ties share their average rank
    pairs_won = ranks[labels].sum() - n_pos * (n_pos + 1) / 2
    return float(pairs_won / (n_pos * n_neg))


def image_auroc(image_scores: np.ndarray, image_labels: np.ndarray) -> float:
    """Does the model rank defective images above good ones? One score per image."""
    return auroc(image_scores, image_labels)


def paired_bootstrap_auroc_difference(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray,
                                      n_resamples: int = 1000, seed: int = 0) -> np.ndarray:
    """AUROC(scores_a) - AUROC(scores_b) on n_resamples bootstrap samples of the same images.

    Why: with about 100 test images, a few images ranked differently move the AUROC by a few
    hundredths, so a difference between two methods can be chance. A bootstrap sample draws
    images with replacement, as many as there are, from the good and from the defective images
    separately (so every sample keeps both classes, in the original numbers). Both methods are
    scored on the same sample ("paired"): how hard the drawn images happen to be affects both
    alike and mostly cancels in the difference. The middle 95% of the returned differences (2.5th
    to 97.5th percentile) is a rough 95% interval; if it includes 0, the difference could be chance.
    """
    scores_a = np.asarray(scores_a, dtype=np.float64).ravel()
    scores_b = np.asarray(scores_b, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    if not scores_a.shape == scores_b.shape == labels.shape:
        raise ValueError("scores_a, scores_b and labels need one value per image")
    good, defective = np.flatnonzero(~labels), np.flatnonzero(labels)
    if len(good) == 0 or len(defective) == 0:
        raise ValueError("AUROC needs at least one positive and one negative example")
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = np.concatenate([rng.choice(good, len(good)), rng.choice(defective, len(defective))])
        differences[i] = auroc(scores_a[sample], labels[sample]) - auroc(scores_b[sample], labels[sample])
    return differences


def pixel_auroc(anomaly_maps: np.ndarray, masks: np.ndarray) -> float:
    """Does the heatmap rank defect pixels above good pixels, over all pixels of all images?

    Large defects contain many pixels, so they dominate this number; PRO corrects for that.
    """
    return auroc(anomaly_maps, masks)


def pro_curve(anomaly_maps: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """False positive rates and PRO values for every threshold, from the highest score down.

    anomaly_maps: (N, H, W) scores; masks: (N, H, W) booleans, all False for good images.

    For a threshold t, every pixel with a score >= t is predicted "defect". Then
      - PRO(t) is the share of each defect region (a connected group of defect pixels) that is
        predicted defect, averaged over all regions of all images. A small region counts as
        much as a large one.
      - FPR(t) is the share of all good pixels (mask False, in all images, including the good
        images) predicted defect.
    Lowering t switches pixels to "defect" one score at a time. Each good pixel adds
    1 / (number of good pixels) to FPR; each pixel of region r adds 1 / (size of r) /
    (number of regions) to PRO. Sorting the pixels by score and adding these steps up gives the
    whole curve at once.
    """
    maps = np.asarray(anomaly_maps, dtype=np.float64)
    masks = np.asarray(masks, dtype=bool)
    if maps.shape != masks.shape or maps.ndim != 3:
        raise ValueError(f"expected equal (N, H, W) shapes, got {maps.shape} and {masks.shape}")

    pro_step = np.zeros(maps.shape)
    n_regions = 0
    for i, mask in enumerate(masks):
        regions, n = ndimage.label(mask, structure=_REGION_STRUCTURE)  # 0 = background, 1..n
        if n:
            sizes = np.bincount(regions.ravel())  # sizes[r] = pixels in region r
            pro_step[i] = np.where(regions > 0, 1.0 / sizes[regions], 0.0)
            n_regions += n
    n_good = int((~masks).sum())
    if n_regions == 0 or n_good == 0:
        raise ValueError("PRO needs at least one defect region and one good pixel")
    pro_step /= n_regions
    fpr_step = np.where(masks, 0.0, 1.0 / n_good)

    order = np.argsort(-maps.ravel(), kind="stable")  # highest score first
    sorted_scores = maps.ravel()[order]
    fpr = np.cumsum(fpr_step.ravel()[order])
    pro = np.cumsum(pro_step.ravel()[order])
    # Pixels with the same score switch together: keep only the last point of each tie group.
    last_of_group = np.append(np.diff(sorted_scores) != 0, True)
    fpr = np.concatenate([[0.0], np.clip(fpr[last_of_group], 0.0, 1.0)])
    pro = np.concatenate([[0.0], np.clip(pro[last_of_group], 0.0, 1.0)])
    return fpr, pro


def pro_auc(anomaly_maps: np.ndarray, masks: np.ndarray, max_fpr: float = 0.3) -> float:
    """Area under the PRO curve from FPR 0 to max_fpr, divided by max_fpr (1.0 = perfect).

    Only low false positive rates matter in practice: a heatmap that marks 30% of all good
    pixels as defect is useless, so MVTec integrates up to FPR 0.3 only.
    """
    if not 0 < max_fpr <= 1:
        raise ValueError("max_fpr must be in (0, 1]")
    fpr, pro = pro_curve(anomaly_maps, masks)
    keep = fpr <= max_fpr
    x, y = fpr[keep], pro[keep]
    if not keep.all():  # cut the curve exactly at max_fpr, interpolating linearly
        j = int(np.argmax(~keep))  # first point beyond max_fpr; j >= 1 because fpr[0] = 0
        x0, y0, x1, y1 = fpr[j - 1], pro[j - 1], fpr[j], pro[j]
        x = np.append(x, max_fpr)
        y = np.append(y, y0 + (y1 - y0) * (max_fpr - x0) / (x1 - x0))
    return float(np.trapezoid(y, x) / max_fpr)


def peak_in_mask(anomaly_maps: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """For each defect image: does the highest value of its map lie inside the true defect?

    A simple localisation measure (the "pointing game"): if an inspector looked only at the
    hottest spot of the map, would they look at the defect? A map with no peak at all (every
    value equal) points nowhere and counts as a miss. Several pixels sharing the highest value
    count as a hit if any of them is inside the defect.
    """
    maps, masks = np.asarray(anomaly_maps, dtype=float), np.asarray(masks, dtype=bool)
    if maps.shape != masks.shape or maps.ndim != 3:
        raise ValueError("maps and masks must both be (N, H, W)")
    if not masks.any(axis=(1, 2)).all():
        raise ValueError("every image needs a defect region: the measure is for defect images only")
    flat_maps, flat_masks = maps.reshape(len(maps), -1), masks.reshape(len(masks), -1)
    highest = flat_maps.max(axis=1, keepdims=True)
    has_peak = highest[:, 0] > flat_maps.min(axis=1)
    return has_peak & ((flat_maps == highest) & flat_masks).any(axis=1)
