"""Index the MVTec AD folder into one table.

Why: every stage needs the same answer to "which images, which split, which label, which mask".
Building it once as a DataFrame (one row per image) means the notebook, training code and
evaluation code all use the same list, and we can count and filter it like a SQL table.

Expected layout (official MVTec AD):
    <root>/<category>/train/good/*.png                      defect-free training images
    <root>/<category>/test/good/*.png                       defect-free test images
    <root>/<category>/test/<defect_type>/*.png              defective test images
    <root>/<category>/ground_truth/<defect_type>/*_mask.png pixel masks (white = defect)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

GOOD = "good"
SPLITS = ("train", "test")
VALIDATION = "val"


def list_categories(root: Path) -> list[str]:
    """Category folder names under root, sorted (ignores hidden files like .DS_Store)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}. Put MVTec AD there.")
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def mask_path_for(root: Path, category: str, defect_type: str, image_path: Path) -> Path:
    """Where MVTec stores the mask of a defective test image: <stem>_mask.png."""
    return Path(root) / category / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"


def index_dataset(root: Path, categories: list[str] | None = None) -> pd.DataFrame:
    """Return one row per image.

    Columns: category, split ("train"/"test"), defect_type ("good" or e.g. "scratch"),
    label (0 = good, 1 = defective), image_path, mask_path (None for good images, because
    MVTec only stores masks for defects; a good image's mask would be all black).
    """
    root = Path(root)
    categories = categories or list_categories(root)
    rows = []
    for category in categories:
        for split in SPLITS:
            split_dir = root / category / split
            if not split_dir.is_dir():
                raise FileNotFoundError(f"Missing folder: {split_dir}")
            for type_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                is_good = type_dir.name == GOOD
                for image_path in sorted(type_dir.glob("*.png")):
                    rows.append(
                        {
                            "category": category,
                            "split": split,
                            "defect_type": type_dir.name,
                            "label": 0 if is_good else 1,
                            "image_path": image_path,
                            "mask_path": None
                            if is_good
                            else mask_path_for(root, category, type_dir.name, image_path),
                        }
                    )
    return pd.DataFrame(rows)


def check_structure(index: pd.DataFrame, root: Path) -> list[str]:
    """List problems with the dataset; an empty list means the structure is as expected.

    Checks per category: training images exist and are all good; the test set has both good and
    defective images; every defective image has a mask; no mask is left without an image.
    """
    problems: list[str] = []
    for category, rows in index.groupby("category"):
        train = rows[rows["split"] == "train"]
        test = rows[rows["split"] == "test"]
        if train.empty:
            problems.append(f"{category}: no training images")
        if (train["label"] != 0).any():
            problems.append(f"{category}: training set contains non-good images")
        if (test["label"] == 0).sum() == 0:
            problems.append(f"{category}: no good test images")
        if (test["label"] == 1).sum() == 0:
            problems.append(f"{category}: no defective test images")

        expected_masks = set(rows["mask_path"].dropna())
        missing = [p for p in expected_masks if not p.exists()]
        if missing:
            problems.append(f"{category}: {len(missing)} defective images have no mask")
        on_disk = set((Path(root) / category / "ground_truth").rglob("*.png"))
        orphans = on_disk - expected_masks
        if orphans:
            problems.append(f"{category}: {len(orphans)} masks have no matching image")
    return problems


def assign_subsets(index: pd.DataFrame, validation_fraction: float, seed: int) -> pd.DataFrame:
    """Return a copy of the index with a "subset" column: "train", "val" or "test".

    Why: early stopping (Stage 2) and thresholds (Stage 4) need good images the model has not
    trained on, and they must never come from the test set. So a fixed share of each category's
    train/good images becomes "val". Each category draws with its own generator from the same
    seed, so one category's split does not change when other categories are added or removed.
    """
    index = index.copy()
    index["subset"] = index["split"]
    for _, rows in index[index["split"] == "train"].groupby("category"):
        n_val = round(validation_fraction * len(rows))
        positions = np.random.default_rng(seed).choice(len(rows), size=n_val, replace=False)
        index.loc[rows.index[positions], "subset"] = VALIDATION
    return index


def load_image(path: Path, size: int) -> np.ndarray:
    """One image as uint8 RGB, shape (size, size, 3).

    Grayscale categories (screw, grid, zipper) are copied into 3 channels, so every category has
    the same shape and pretrained RGB networks (Stage 3) can read them.
    """
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))


def load_mask(path: Path | None, size: int, threshold: float = 0.5) -> np.ndarray:
    """One defect mask as booleans, shape (size, size); all False for a good image.

    Shrinking a 1024 x 1024 mask to 256 x 256 merges 4 x 4 pixels into one. Area averaging (BOX)
    gives the share of each new pixel that is defect; it counts as defect if that share is at
    least `threshold`. This keeps defect areas within about 1% (checked in notebooks/02).
    """
    if not isinstance(path, (str, Path)):  # good images have no mask file
        return np.zeros((size, size), dtype=bool)
    with Image.open(path) as im:
        share = np.asarray(im.convert("L").resize((size, size), Image.Resampling.BOX)) / 255.0
    return share >= threshold


def _image_names(rows: pd.DataFrame) -> list[str]:
    """split/defect_type/file for each row: enough to check that a cache matches the folder."""
    return ["/".join(Path(p).parts[-3:]) for p in rows["image_path"]]


def load_category(index: pd.DataFrame, category: str, size: int, cache_dir: Path,
                  mask_threshold: float = 0.5) -> dict:
    """Images and masks of one category as tensors, cached on disk after the first call.

    Returns a dict with
        rows:   the category's index rows, in the same order as the tensors
        images: uint8 tensor (N, 3, size, size)
        masks:  bool tensor (N, 1, size, size), all False for good images

    Why a cache: decoding and resizing hundreds of 1024 x 1024 PNGs takes several seconds per
    category; the cached tensors load in well under a second. The cache is rebuilt when the list
    of images, the size or the mask threshold changes.
    """
    rows = index[index["category"] == category].reset_index(drop=True)
    names = _image_names(rows)
    cache_file = Path(cache_dir) / f"{category}_{size}.pt"
    if cache_file.exists():
        cached = torch.load(cache_file, weights_only=True)
        if cached["names"] == names and cached["mask_threshold"] == mask_threshold:
            return {"rows": rows, "images": cached["images"], "masks": cached["masks"]}
    images = torch.from_numpy(np.stack([load_image(p, size) for p in rows["image_path"]]))
    masks = torch.from_numpy(np.stack([load_mask(p, size, mask_threshold)
                                       for p in rows["mask_path"]]))
    images, masks = images.permute(0, 3, 1, 2).contiguous(), masks.unsqueeze(1)  # (N, C, H, W)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"names": names, "mask_threshold": mask_threshold, "images": images,
                "masks": masks}, cache_file)
    return {"rows": rows, "images": images, "masks": masks}
