"""Check our PatchCore (src/inspection/patchcore.py) against the PatchCore of the anomalib library.

Why: our own code is the main result of Stage 3a. anomalib (Intel's open-source anomaly detection
library) has a widely used PatchCore; if both give the same numbers from the same inputs, a bug in
our code is unlikely. Where they differ, the differences should come only from known design
choices, listed below.

Same inputs on both sides: carpet, our cached 256 x 256 images (no crop), our 90% training images,
all test images, and the same torchvision WideResNet-50-2 with its ImageNet weights (anomalib
accepts a network object instead of a name; its default would be timm's own weights). anomalib's
model (PatchcoreModel) is called directly, without its Lightning training loop or its data
loading, so that both see exactly the same images.

Known differences in anomalib 2.7.1 (read in its source):
  - Border: its 3 x 3 neighbourhood average counts missing neighbours as zeros
    (AvgPool2d(3, 1, 1)); ours averages only the neighbours that exist. This changes the patch
    features in the 3 outermost rings of the 32 x 32 grid.
  - Map: it enlarges the patch grid with "nearest" interpolation (ours: bilinear) and blurs with a
    kernel of +-4 sigma (ours: +-3 sigma); sigma is 4 in both.
  - Coreset: its own greedy selection with a sparse random projection (ours: Gaussian projection to
    128 numbers), so the two keep different 10% of the patches.
  - Image score: with num_neighbors=1 the highest patch distance; its default (9) reweights it as
    in the PatchCore paper. Ours: the highest value of the blurred map.

The rule, fixed before the run:
  1. Features: identical (relative difference <= 1e-5) from ring 3 inwards with anomalib's own
     border handling, and everywhere with its averaging set to ours (count_include_pad=False).
  2. Full memory bank (no coreset, so no randomness), averaging set to ours: every patch distance
     of every test image within 0.1% of ours.
  3. 10% coreset (anomalib's coreset and map, averaging set to ours, num_neighbors=1): image AUROC
     (highest value of the map, as ours) and PRO within 0.02 of ours, pixel AUROC within 0.01.
  4. Reported, not judged: anomalib with its own border handling and num_neighbors=9.
Metrics are computed with our metric code (checked against MVTec's official script in Stage 2).

Results: results/stage3_anomalib_agreement.csv (rules 1 and 2), results/stage3_anomalib_metrics.csv
(rules 3 and 4), results/stage3_anomalib_scores.csv (image scores); read by notebooks/03, section 7.

Not part of the tests or CI: it needs the real dataset and a separate environment.

Setup (once), in a separate environment so that .venv and requirements.txt stay unchanged:
    python3.11 -m venv data/anomalib_venv
    data/anomalib_venv/bin/python -m pip install -r scripts/requirements-anomalib.txt
    data/anomalib_venv/bin/python -m pip install --no-deps -e .
(about 1.5 GB in data/, git-ignored). Run notebooks/03 section 4 first: it saves the memory bank
this script compares with.

Run:
    data/anomalib_venv/bin/python scripts/check_anomalib.py
About 20 minutes on an Apple M5, most of it in anomalib's coreset selection (8 to 9 minutes per
run, against well under a minute for ours); needs about 6 GB of memory for the two full memory banks.
"""

import time

import numpy as np
import pandas as pd
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from scipy.stats import spearmanr
from torchvision.transforms.v2.functional import normalize

from inspection.config import load_config, project_path
from inspection.data import assign_subsets, index_dataset, load_category
from inspection.device import get_device, set_seed, synchronize
from inspection.features import load_backbone
from inspection.metrics import image_auroc, pixel_auroc, pro_auc
from inspection.patchcore import PatchCore, nearest_neighbours, patch_features, to_patches

CATEGORY, BACKBONE = "carpet", "wide_resnet50_2"
BATCH = 16
BAND = 16  # outer band in pixels, as in the border check of notebooks/03

config = load_config()
SEED = config["seed"]
PC, SIZE = config["patchcore"], config["image"]["resize"]
DEVICE = get_device()
RESULTS_DIR = project_path(config["paths"]["results_dir"])


def to_anomalib_input(images: torch.Tensor) -> torch.Tensor:
    """uint8 images -> ImageNet-normalised floats, written with torchvision (not our code), with
    the mean and std of anomalib's own pre-processor."""
    return normalize(images.float().div(255), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).to(DEVICE)


def anomalib_model(num_neighbors: int, our_border: bool) -> PatchcoreModel:
    model = PatchcoreModel(layers=PC["layers"], backbone=backbone, pre_trained=False,
                           num_neighbors=num_neighbors).to(DEVICE)
    if our_border:  # average only the neighbours that exist, as in our combine_layers
        model.feature_pooler = torch.nn.AvgPool2d(3, 1, 1, count_include_pad=False)
    return model


@torch.no_grad()
def anomalib_embedding(model: PatchcoreModel, images: torch.Tensor) -> torch.Tensor:
    """Patch features (N, D, h, w), with anomalib's own methods in the order of its forward()."""
    features = model.feature_extractor(to_anomalib_input(images))
    features = {layer: model.feature_pooler(f) for layer, f in features.items()}
    return model.generate_embedding(features)


def anomalib_fit(model: PatchcoreModel, images: torch.Tensor) -> None:
    """Training pass: anomalib stores the patch features of every batch in model.embedding_store."""
    model.train()
    with torch.no_grad():
        for start in range(0, len(images), BATCH):
            model(to_anomalib_input(images[start:start + BATCH]))


@torch.no_grad()
def anomalib_predict(model: PatchcoreModel, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """anomalib's anomaly maps (N, H, W) and its own image scores (pred_score)."""
    model.eval()
    maps, scores = [], []
    for start in range(0, len(images), BATCH):
        out = model(to_anomalib_input(images[start:start + BATCH]))
        maps.append(out.anomaly_map[:, 0].cpu())
        scores.append(out.pred_score.cpu())
    return torch.cat(maps), torch.cat(scores)


def rings(n: int) -> torch.Tensor:
    """(n, n) grid: distance of each position from the nearest edge (0 = outermost)."""
    from_edge = torch.minimum(torch.arange(n), n - 1 - torch.arange(n))
    return torch.minimum(from_edge[:, None], from_edge[None, :])


def edge_peak_share(maps: torch.Tensor) -> float:
    """Share of maps whose highest value lies in the outer BAND pixels."""
    peak = maps.flatten(1).argmax(dim=1)
    y, x = peak // SIZE, peak % SIZE
    return ((y < BAND) | (y >= SIZE - BAND) | (x < BAND) | (x >= SIZE - BAND)).float().mean().item()


def metrics(maps: torch.Tensor, scores: torch.Tensor) -> dict:
    return {"image_auroc": image_auroc(scores.numpy(), labels), "pixel_auroc": pixel_auroc(maps.numpy(), masks),
            "pro": pro_auc(maps.numpy(), masks)}


# --- Data and the shared network -------------------------------------------------------------------
set_seed(SEED)
index = assign_subsets(index_dataset(project_path(config["paths"]["data_dir"]), [CATEGORY]),
                       config["split"]["validation_fraction"], SEED)
data = load_category(index, CATEGORY, SIZE, project_path(config["paths"]["cache_dir"]), config["image"]["mask_threshold"])
rows = data["rows"]
subset = {name: torch.tensor((rows["subset"] == name).to_numpy()) for name in ("train", "val", "test")}
train_images, val_images, test_images = (data["images"][subset[name]] for name in ("train", "val", "test"))
labels = rows.loc[subset["test"].numpy(), "label"].to_numpy()
masks = data["masks"][subset["test"], 0].numpy()
backbone = load_backbone(BACKBONE, project_path(config["paths"]["pretrained_dir"]), DEVICE)
print(f"{CATEGORY}: {len(train_images)} training, {len(val_images)} validation, {len(test_images)} test images | "
      f"device {DEVICE}")
agreement_rows, metric_rows = [], []

# --- Rule 1: features --------------------------------------------------------------------------------
ours_features = patch_features(backbone, test_images, PC["layers"], PC["neighbourhood"], DEVICE)
scale = ours_features.abs().max()
ring = rings(ours_features.shape[-1])
for our_border in (False, True):
    model = anomalib_model(1, our_border)
    theirs = torch.cat([anomalib_embedding(model, test_images[s:s + BATCH]).cpu()
                        for s in range(0, len(test_images), BATCH)])
    difference = (ours_features - theirs).abs().amax(dim=(0, 1)) / scale  # (h, w): largest over images and numbers
    parts = {"rings 3 and inwards": ring >= 3, "rings 0 to 2": ring < 3}
    for part, where in parts.items():
        judged = part == "rings 3 and inwards" or our_border
        agreement_rows.append({"check": "patch features", "border": "as ours" if our_border else "anomalib's own",
                               "positions": part, "max_relative_difference": difference[where].max().item(),
                               "rule": "<= 1e-5" if judged else "reported",
                               "passed": bool(difference[where].max() <= 1e-5) if judged else None})
del ours_features, theirs

# --- Rule 2: full memory bank, averaging as ours ------------------------------------------------------
start = time.perf_counter()
our_bank = to_patches(patch_features(backbone, train_images, PC["layers"], PC["neighbourhood"], DEVICE)).to(DEVICE)
test_patches = to_patches(patch_features(backbone, test_images, PC["layers"], PC["neighbourhood"], DEVICE))
our_distances, _ = nearest_neighbours(test_patches, our_bank, DEVICE)
del our_bank, test_patches
model = anomalib_model(1, our_border=True)
anomalib_fit(model, train_images)
model.memory_bank = torch.vstack(model.embedding_store)  # every training patch, no coreset
model.embedding_store.clear()
their_distances = []
with torch.no_grad():
    for s in range(0, len(test_images), BATCH):
        embedding = model.reshape_embedding(anomalib_embedding(model, test_images[s:s + BATCH]))
        distance, _ = model.nearest_neighbors(embedding, n_neighbors=1)
        their_distances.append(distance.cpu())
their_distances = torch.cat(their_distances)
relative = (their_distances - our_distances).abs() / our_distances.clamp_min(1e-6)  # test patches are never exactly in the bank
agreement_rows.append({"check": "patch distances, full memory bank", "border": "as ours",
                       "positions": f"all {len(relative):,}", "max_relative_difference": relative.max().item(),
                       "rule": "<= 1e-3", "passed": bool(relative.max() <= 1e-3)})
print(f"full memory bank of {len(model.memory_bank):,} patches: {len(relative):,} patch distances compared in "
      f"{time.perf_counter() - start:.0f} s")
del model, their_distances, our_distances

# --- Ours, recomputed from the bank saved by notebooks/03 section 4 -----------------------------------
saved = torch.load(project_path(config["paths"]["cache_dir"]) / "patchcore" / f"{BACKBONE}_{CATEGORY}.pt",
                   weights_only=True)
names = ["/".join(p.parts[-3:]) for p in rows.loc[subset["train"].numpy(), "image_path"]]
assert saved["settings"]["train_images"] == names and saved["settings"]["coreset_fraction"] == PC["coreset_fraction"]
ours = PatchCore(backbone, PC["layers"], PC["neighbourhood"], PC["smoothing_sigma"], SIZE, DEVICE)
ours.memory_bank = saved["memory_bank"].to(DEVICE)
our_maps, our_scores = ours.predict(test_images)
section4 = pd.read_csv(RESULTS_DIR / "stage3_patchcore.csv").set_index(["category", "backbone"]).loc[(CATEGORY, BACKBONE)]
our_metrics = metrics(our_maps, our_scores)
assert all(np.isclose(our_metrics[k], section4[k]) for k in our_metrics), "not the section 4 result"
metric_rows.append({"model": "ours (section 4)", **our_metrics, "image_auroc_own_score": our_metrics["image_auroc"],
                    "spearman_with_ours": 1.0, "val_edge_peak_share": edge_peak_share(ours.predict(val_images)[0]),
                    "bank_patches": len(ours.memory_bank), "coreset_seconds": saved["info"]["coreset_seconds"]})
score_table = rows.loc[subset["test"].numpy(), ["image_path", "label", "defect_type"]].reset_index(drop=True)
score_table["image"] = CATEGORY + "/" + score_table.pop("image_path").map(lambda p: "/".join(p.parts[-3:]))
score_table["ours"] = our_scores.numpy()
del ours

# --- Rules 3 and 4: anomalib's own pipeline with a 10% coreset -----------------------------------------
for name, num_neighbors, our_border in [("anomalib, border as ours, num_neighbors=1", 1, True),
                                        ("anomalib, its own border and num_neighbors=9", 9, False)]:
    set_seed(SEED)  # its coreset starts at a random patch and uses a random projection
    model = anomalib_model(num_neighbors, our_border)
    anomalib_fit(model, train_images)
    synchronize(DEVICE)
    start = time.perf_counter()
    model.subsample_embedding(PC["coreset_fraction"])
    synchronize(DEVICE)
    coreset_seconds = time.perf_counter() - start
    maps, own_scores = anomalib_predict(model, test_images)
    map_scores = maps.flatten(1).amax(dim=1)  # the same image score as ours: highest value of the map
    result = metrics(maps, map_scores)
    metric_rows.append({"model": name, **result, "image_auroc_own_score": image_auroc(own_scores.numpy(), labels),
                        "spearman_with_ours": spearmanr(map_scores.numpy(), our_scores.numpy()).statistic,
                        "val_edge_peak_share": edge_peak_share(anomalib_predict(model, val_images)[0]),
                        "bank_patches": len(model.memory_bank), "coreset_seconds": coreset_seconds})
    score_table[name] = map_scores.numpy()
    print(f"{name}: coreset of {len(model.memory_bank):,} patches chosen in {coreset_seconds:.0f} s", flush=True)
    del model

metric_table = pd.DataFrame(metric_rows)
matched = metric_table.set_index("model").loc["anomalib, border as ours, num_neighbors=1"]
tolerance = {"image_auroc": 0.02, "pixel_auroc": 0.01, "pro": 0.02}
metric_table["rule"] = np.where(metric_table["model"] == matched.name,
                                "image AUROC and PRO within 0.02, pixel AUROC within 0.01 of ours", "reported")
passed_3 = all(abs(matched[k] - our_metrics[k]) <= t for k, t in tolerance.items())
metric_table["passed"] = np.where(metric_table["model"] == matched.name, passed_3, None)

agreement = pd.DataFrame(agreement_rows)
agreement.to_csv(RESULTS_DIR / "stage3_anomalib_agreement.csv", index=False)
metric_table.to_csv(RESULTS_DIR / "stage3_anomalib_metrics.csv", index=False)
score_table.to_csv(RESULTS_DIR / "stage3_anomalib_scores.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print(agreement.to_string(index=False))
print(metric_table.drop(columns="rule").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
judged = agreement["passed"].dropna().tolist() + [passed_3]
print("rules 1 to 3:", "PASSED" if all(judged) else "NOT PASSED")
