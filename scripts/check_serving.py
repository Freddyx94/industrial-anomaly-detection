"""Check the served models (Stage 5) against the saved results of Stages 3a and 4.

The serving path starts from a photo file, not from the cached tensors of the notebooks: it opens
the original MVTec PNG, prepares it (inspection.predict.prepare_image), scores it with the
exported model file, and applies the threshold. If it does all of this as the notebooks did,
every image gets the same score as before.

The rule, fixed before the run:
  - every good validation image and every test image scores within 1e-4 of its saved score
    (results/stage4_validation_scores.csv, results/stage3_patchcore_test_scores.csv);
  - every decision (score above the threshold) is the same as with the saved score.
Also measured: milliseconds per image, one image at a time (median), for each step.

Output: results/stage5_serving_check.csv, MLflow experiment "stage5" (run "serving_check"), and
example heatmaps in data/serving_check/ (git-ignored: they show MVTec images).

Run after scripts/export_serving_models.py (about 1 to 2 minutes):
    .venv/bin/python scripts/check_serving.py
Not part of the tests or CI: it needs the real dataset.
"""

import time

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from PIL import Image

from inspection.config import load_config, project_path
from inspection.data import load_mask
from inspection.device import get_device
from inspection.plotting import INK, MASK, apply_style
from inspection.predict import Inspector, heatmap_overlay, png_bytes
from inspection.tracking import delete_runs_named, start_experiment

TOLERANCE = 1e-4
METHOD_NAMES = {"wide_resnet50_2": "PatchCore WideResNet-50-2", "resnet18": "PatchCore ResNet-18"}


def main() -> None:
    config = load_config()
    paths, backbone = config["paths"], config["serving"]["backbone"]
    data_dir, results_dir = project_path(paths["data_dir"]), project_path(paths["results_dir"])
    size, low = config["image"]["resize"], config["serving"]["heatmap_low"]
    device = get_device()
    inspector = Inspector(project_path(paths["serving_dir"]), project_path(paths["pretrained_dir"]), device)
    inspector.load()

    validation = pd.read_csv(results_dir / "stage4_validation_scores.csv")
    validation = validation[validation["method"] == METHOD_NAMES[backbone]].assign(part="validation", label=0)
    test = pd.read_csv(results_dir / "stage3_patchcore_test_scores.csv")
    test = test[test["backbone"] == backbone].assign(part="test")
    saved = pd.concat([validation, test])[["category", "part", "image", "label", "defect_type", "score"]]

    rows, examples = [], {}
    for category in config["categories"]:
        images = saved[saved["category"] == category]
        threshold = inspector.threshold(category)
        inspector.inspect(Image.open(data_dir / images["image"].iloc[0]), category)  # warm-up, not timed
        differences, decisions_differ, open_ms, inspect_ms, heatmap_ms = [], 0, [], [], []
        for _, row in images.iterrows():
            start = time.perf_counter()
            with Image.open(data_dir / row["image"]) as photo:
                photo.load()
            opened = time.perf_counter()
            result = inspector.inspect(photo, category)
            inspected = time.perf_counter()
            png_bytes(heatmap_overlay(result, low))
            done = time.perf_counter()
            open_ms.append(1000 * (opened - start))
            inspect_ms.append(1000 * (inspected - opened))
            heatmap_ms.append(1000 * (done - inspected))
            differences.append(abs(result.distance - row["score"]))
            decisions_differ += int(result.is_defect != (row["score"] > threshold))
        rows.append({"category": category, "validation images": int((images["part"] == "validation").sum()),
                     "test images": int((images["part"] == "test").sum()), "threshold": threshold,
                     "largest score difference": max(differences), "decisions that differ": decisions_differ,
                     "ms open photo": np.median(open_ms), "ms inspect": np.median(inspect_ms),
                     "ms heatmap PNG": np.median(heatmap_ms)})
        print(f"{category:11s} {len(images)} images, largest difference {max(differences):.1e}, "
              f"{decisions_differ} decisions differ, inspect {np.median(inspect_ms):.0f} ms")
        # Examples: the first good test image and the first image of the first two defect types.
        tested = images[images["part"] == "test"]
        picks = [tested[tested["label"] == 0].iloc[0]]
        picks += [tested[tested["defect_type"] == kind].iloc[0] for kind in sorted(tested["defect_type"].unique())
                  if kind != "good"][:2]
        examples[category] = [(row, inspector.inspect(Image.open(data_dir / row["image"]), category)) for row in picks]

    check = pd.DataFrame(rows)
    check.to_csv(results_dir / "stage5_serving_check.csv", index=False)
    passed = bool((check["largest score difference"] <= TOLERANCE).all() and (check["decisions that differ"] == 0).all())
    print(check.round(6).to_string(index=False))
    print("rule passed" if passed else "RULE FAILED")

    apply_style()
    fig, axes = plt.subplots(len(examples), 3, figsize=(8.4, 2.9 * len(examples)), layout="constrained")
    for r, (category, picked) in enumerate(examples.items()):
        for c, (row, result) in enumerate(picked):
            ax = axes[r, c]
            ax.imshow(heatmap_overlay(result, low))
            if row["label"] == 1:
                mask_path = data_dir / row["image"].replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
                ax.contour(load_mask(mask_path, size), levels=[0.5], colors=MASK, linewidths=0.8)
            verdict = "defect" if result.is_defect else "good"
            ax.set_title(f"{category} {row['defect_type']}/{row['image'][-7:-4]}\nscore {result.score:.2f} → {verdict}",
                         fontsize=9, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Served model: heatmap over the photo (red outline = true defect)", x=0.01, ha="left",
                 fontsize=10.5, color=INK)
    out_dir = data_dir.parent / "serving_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "examples.png", dpi=110)
    print("examples:", (out_dir / "examples.png").relative_to(project_path(".")))

    experiment_id = start_experiment("stage5", project_path(paths["mlflow_dir"]))
    delete_runs_named(experiment_id, "serving_check")  # keep one record: this run's
    with mlflow.start_run(run_name="serving_check"):
        mlflow.log_params({"backbone": backbone, "percentile": config["thresholds"]["percentile"],
                           "heatmap_low": low, "device": device.type, "tolerance": TOLERANCE})
        for _, row in check.iterrows():
            for metric in ("largest score difference", "decisions that differ", "ms inspect", "ms heatmap PNG"):
                mlflow.log_metric(f"{metric.replace(' ', '_')}_{row['category']}", float(row[metric]))
        mlflow.log_metric("rule_passed", float(passed))
        mlflow.log_figure(fig, "examples.png")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
