"""Write the served model files (Stage 5): models/serving/<category>.pt, one per category.

Each file holds the memory bank built in notebooks/03 (the backbone named in config.yaml,
section serving), the settings it was built with, and the Stage 4 threshold: the
thresholds.percentile of the category's good validation scores, read from
results/stage4_validation_scores.csv (the saved Stage 4 run). Nothing is rebuilt or re-tuned.

Before saving, it checks that the cached bank was built with exactly the current settings and
training images, and that the threshold equals the one in results/stage4_thresholds.csv.

Run once (takes a few seconds; needs the dataset and the caches of notebooks/03):
    .venv/bin/python scripts/export_serving_models.py
Not part of the tests or CI.
"""

import pandas as pd
import torch

from inspection.config import load_config, project_path
from inspection.data import assign_subsets, index_dataset
from inspection.device import get_device
from inspection.features import BACKBONE_WEIGHTS, load_backbone
from inspection.patchcore import PatchCore, load_memory_bank
from inspection.predict import save_serving_model, weights_name

METHOD_NAMES = {"wide_resnet50_2": "PatchCore WideResNet-50-2", "resnet18": "PatchCore ResNet-18"}


def main() -> None:
    config = load_config()
    paths, pc, backbone = config["paths"], config["patchcore"], config["serving"]["backbone"]
    size, percentile = config["image"]["resize"], config["thresholds"]["percentile"]
    device = get_device()
    pretrained_dir = project_path(paths["pretrained_dir"])
    out_dir = project_path(paths["serving_dir"])
    index = assign_subsets(index_dataset(project_path(paths["data_dir"]), config["categories"]),
                           config["split"]["validation_fraction"], config["seed"])
    validation = pd.read_csv(project_path(paths["results_dir"]) / "stage4_validation_scores.csv")
    stage4 = pd.read_csv(project_path(paths["results_dir"]) / "stage4_thresholds.csv")
    network = load_backbone(backbone, pretrained_dir, device)

    for category in config["categories"]:
        rows = index[index["category"] == category]
        settings = {"backbone": backbone, "weights": BACKBONE_WEIGHTS[backbone].url.rsplit("/", 1)[-1],
                    "layers": pc["layers"], "neighbourhood": pc["neighbourhood"],
                    "coreset_fraction": pc["coreset_fraction"], "coreset_projection_dim": pc["coreset_projection_dim"],
                    "image_size": size, "seed": config["seed"],
                    "train_images": ["/".join(p.parts[-3:]) for p in rows.loc[rows["subset"] == "train", "image_path"]]}
        saved = load_memory_bank(project_path(paths["cache_dir"]) / "patchcore" / f"{backbone}_{category}.pt", settings)
        if saved is None:
            raise FileNotFoundError(f"no memory bank with the current settings for {backbone} / {category}: "
                                    "run notebooks/03_patchcore.ipynb first")
        model = PatchCore(network, pc["layers"], pc["neighbourhood"], pc["smoothing_sigma"], size, device,
                          memory_bank=saved["memory_bank"])
        scores = validation[(validation["category"] == category) & (validation["method"] == METHOD_NAMES[backbone])]
        expected_images = {f"{category}/" + name for name in
                           ["/".join(p.parts[-3:]) for p in rows.loc[rows["subset"] == "val", "image_path"]]}
        if set(scores["image"]) != expected_images:
            raise ValueError(f"{category}: the saved validation scores are not those of the current val images")
        threshold = save_serving_model(out_dir / f"{category}.pt", category, backbone, model,
                                       weights_name(backbone, pretrained_dir), scores["score"].to_numpy(), percentile)
        stage4_threshold = stage4[(stage4["category"] == category) & (stage4["method"] == METHOD_NAMES[backbone])
                                  & (stage4["rule"] == "95th percentile")]["threshold"].unique()
        if len(stage4_threshold) != 1 or abs(stage4_threshold[0] - threshold) > 1e-5:
            raise ValueError(f"{category}: threshold {threshold} differs from Stage 4 ({stage4_threshold})")
        size_mb = (out_dir / f"{category}.pt").stat().st_size / 1e6
        print(f"{category:11s} {len(scores)} validation images, threshold {threshold:.4f} "
              f"(Stage 4: {stage4_threshold[0]:.4f}), bank {tuple(saved['memory_bank'].shape)}, {size_mb:.0f} MB")
    print("written to", out_dir.relative_to(project_path(".")))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
