"""Decision thresholds (Stage 4): from a score to a decision, "good" or "defect".

AUROC measures how well a method *ranks* images; a factory needs a *decision* for every item.
The threshold turns a score into one: above it, the item is rejected as defective.

Why it is chosen on good images only: a factory has many photos of good products and few of
defects, and the test images must not choose anything. So the threshold is a high percentile of
the scores of good validation images (never used for training or for scoring the models). The
95th percentile, for example, rejects about 5% of good items, if new good items score like the
validation images. Whether they do is exactly what the test images then show.
"""

import numpy as np


def threshold_from_good(good_scores: np.ndarray, percentile: float) -> float:
    """The given percentile (0 to 100) of the good scores, with linear interpolation between
    neighbouring values (numpy's default). percentile=100 is the highest good score."""
    scores = np.asarray(good_scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("need a 1-D array of at least one good score")
    if not np.isfinite(scores).all():
        raise ValueError("good scores must be finite numbers")
    if not 0 <= percentile <= 100:
        raise ValueError(f"percentile must be between 0 and 100, got {percentile}")
    return float(np.percentile(scores, percentile))


def decide(scores: np.ndarray, threshold: float) -> np.ndarray:
    """True (reject as defect) where the score is above the threshold. A score exactly at the
    threshold counts as good, so with percentile=100 no validation image is rejected."""
    return np.asarray(scores, dtype=float) > threshold


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    """The four outcomes of a threshold (labels: 1 = defect, 0 = good) and two rates.

    - good accepted / good rejected: good items passed / wrongly thrown away
    - defects caught / defects missed: defective items rejected / wrongly passed
    - false reject rate: good rejected / all good (the cost of false alarms)
    - detection rate: defects caught / all defects (what the inspection is for)
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    if scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError("scores and labels must be 1-D arrays of the same length")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be 0 (good) or 1 (defect)")
    rejected = decide(scores, threshold)
    good, defect = labels == 0, labels == 1
    counts = {"good accepted": int((good & ~rejected).sum()),
              "good rejected": int((good & rejected).sum()),
              "defects caught": int((defect & rejected).sum()),
              "defects missed": int((defect & ~rejected).sum())}
    counts["false reject rate"] = counts["good rejected"] / good.sum() if good.any() else float("nan")
    counts["detection rate"] = counts["defects caught"] / defect.sum() if defect.any() else float("nan")
    return counts
