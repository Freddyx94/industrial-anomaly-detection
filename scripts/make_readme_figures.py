"""Draw the heatmap figure of the README: docs/images/heatmap_examples.png.

The served model (PatchCore WideResNet-50-2, models/serving/) on 15 MVTec test photos: for each
of the 5 categories, a typical good photo, a typical defect and the hardest defect. The photos
are picked by a fixed rule from the saved Stage 3 scores (results/stage3_patchcore_test_scores.csv),
not by looking at the heatmaps, so the figure shows the model as it is, misses included:
  - typical good photo: the good test photo with the median score;
  - typical defect: the defective test photo with the median score;
  - hardest defect: the defective test photo with the lowest score.
"Median" of n photos sorted by score is position (n - 1) // 2, so the rule picks one photo.

The figure shows MVTec AD photos, so it is under MVTec's licence (CC BY-NC-SA 4.0), credited in
the README. Run after scripts/export_serving_models.py (needs the dataset, a few seconds):
    .venv/bin/python scripts/make_readme_figures.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

from inspection.config import load_config, project_path
from inspection.data import load_mask
from inspection.device import get_device
from inspection.plotting import INK, INK_SECONDARY, MASK, apply_style
from inspection.predict import heatmap_overlay, inspector_from_config

ROWS = {"typical good photo\n(median score)": (0, "median"),
        "typical defect\n(median score)": (1, "median"),
        "hardest defect\n(lowest score)": (1, "lowest")}


def pick(scores: pd.DataFrame, label: int, rule: str) -> pd.Series:
    """One photo of the category by the rule in the module docstring."""
    photos = scores[scores["label"] == label].sort_values(["score", "image"]).reset_index(drop=True)
    return photos.iloc[(len(photos) - 1) // 2 if rule == "median" else 0]


def main() -> None:
    config = load_config()
    paths, size, low = config["paths"], config["image"]["resize"], config["serving"]["heatmap_low"]
    data_dir = project_path(paths["data_dir"])
    inspector = inspector_from_config(config)
    saved = pd.read_csv(project_path(paths["results_dir"]) / "stage3_patchcore_test_scores.csv")
    saved = saved[saved["backbone"] == config["serving"]["backbone"]]

    apply_style()
    categories = config["categories"]
    fig, axes = plt.subplots(len(ROWS), len(categories), figsize=(10.5, 7.4), layout="constrained")
    for c, category in enumerate(categories):
        for r, (row_name, (label, rule)) in enumerate(ROWS.items()):
            photo = pick(saved[saved["category"] == category], label, rule)
            result = inspector.inspect(Image.open(data_dir / photo["image"]), category)
            ax = axes[r, c]
            ax.imshow(heatmap_overlay(result, low))
            if label == 1:
                mask_path = data_dir / photo["image"].replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
                ax.contour(load_mask(mask_path, size), levels=[0.5], colors=MASK, linewidths=1.0)
            verdict = "defect" if result.is_defect else "good"
            ax.set_title(f"{photo['defect_type']} {photo['image'][-7:-4]}\nscore {result.score:.2f} → {verdict}",
                         fontsize=8.5, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if c == 0:
                ax.set_ylabel(row_name, fontsize=9, color=INK_SECONDARY)
            if r == 0:
                ax.annotate(category, (0.5, 1.32), xycoords="axes fraction", ha="center", fontsize=10.5,
                            fontweight="bold", color=INK)
    fig.suptitle("PatchCore (WideResNet-50-2) on MVTec AD test photos: blue = unusual, darkest at the "
                 "threshold; red line = true defect; score above 0.5 = defect", x=0.01, ha="left",
                 fontsize=9.5, color=INK_SECONDARY)
    out = project_path(paths["figures_dir"]) / "heatmap_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=115)
    print(f"{out.relative_to(project_path('.'))}: {out.stat().st_size / 1e6:.2f} MB, device {get_device().type}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
