from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from inspection.data import (
    assign_subsets,
    check_structure,
    index_dataset,
    list_categories,
    load_category,
    load_image,
    load_mask,
)


def test_list_categories_ignores_hidden_files(tiny_mvtec: Path) -> None:
    assert list_categories(tiny_mvtec) == ["widget"]


def test_missing_dataset_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Dataset folder not found"):
        list_categories(tmp_path / "nope")


def test_index_counts_and_labels(tiny_mvtec: Path) -> None:
    index = index_dataset(tiny_mvtec)
    assert len(index) == 5
    counts = index.groupby(["split", "defect_type"]).size().to_dict()
    assert counts == {("test", "good"): 1, ("test", "scratch"): 2, ("train", "good"): 2}
    assert (index[index["defect_type"] == "good"]["label"] == 0).all()
    assert (index[index["defect_type"] == "scratch"]["label"] == 1).all()


def test_masks_only_for_defects(tiny_mvtec: Path) -> None:
    index = index_dataset(tiny_mvtec)
    assert index[index["label"] == 0]["mask_path"].isna().all()
    defect_masks = index[index["label"] == 1]["mask_path"]
    assert all(p.name.endswith("_mask.png") and p.exists() for p in defect_masks)


def test_check_structure_passes_on_valid_tree(tiny_mvtec: Path) -> None:
    assert check_structure(index_dataset(tiny_mvtec), tiny_mvtec) == []


def test_check_structure_finds_missing_mask(tiny_mvtec: Path) -> None:
    (tiny_mvtec / "widget/ground_truth/scratch/001_mask.png").unlink()
    problems = check_structure(index_dataset(tiny_mvtec), tiny_mvtec)
    assert problems == ["widget: 1 defective images have no mask"]


def test_check_structure_finds_defect_in_train(tiny_mvtec: Path) -> None:
    bad = tiny_mvtec / "widget/train/scratch/000.png"
    bad.parent.mkdir()
    bad.write_bytes((tiny_mvtec / "widget/train/good/000.png").read_bytes())
    problems = check_structure(index_dataset(tiny_mvtec), tiny_mvtec)
    assert "widget: training set contains non-good images" in problems


# --- Stage 2: validation split, image/mask loading, cache ---


def _many_train_images(root: Path, category: str, n: int) -> None:
    for i in range(n):
        path = root / category / "train/good" / f"{i:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((8, 8, 3), i, dtype=np.uint8)).save(path)
    for split in ("test/good", "test/scratch"):
        path = root / category / split / "000.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(path)
    mask = root / category / "ground_truth/scratch/000_mask.png"
    mask.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(mask)


def test_assign_subsets_holds_out_a_fixed_share(tmp_path: Path) -> None:
    _many_train_images(tmp_path, "widget", 20)
    index = assign_subsets(index_dataset(tmp_path), validation_fraction=0.1, seed=42)
    train = index[index["split"] == "train"]
    assert (train["subset"] == "val").sum() == 2 and (train["subset"] == "train").sum() == 18
    assert (index.loc[index["split"] == "test", "subset"] == "test").all()  # test never moves
    again = assign_subsets(index_dataset(tmp_path), validation_fraction=0.1, seed=42)
    assert again["subset"].tolist() == index["subset"].tolist()  # same seed, same split


def test_assign_subsets_independent_of_other_categories(tmp_path: Path) -> None:
    _many_train_images(tmp_path, "widget", 20)
    alone = assign_subsets(index_dataset(tmp_path), 0.1, seed=42)
    _many_train_images(tmp_path, "gadget", 30)  # sorts before "widget"
    both = assign_subsets(index_dataset(tmp_path), 0.1, seed=42)
    widget = both[both["category"] == "widget"]
    assert widget["subset"].tolist() == alone["subset"].tolist()


def test_load_image_makes_grayscale_rgb(tmp_path: Path) -> None:
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((8, 8), 200, dtype=np.uint8)).save(path)  # mode "L"
    image = load_image(path, size=4)
    assert image.shape == (4, 4, 3) and image.dtype == np.uint8 and (image == 200).all()


def test_load_mask_area_rule(tmp_path: Path) -> None:
    """8 x 8 -> 4 x 4: each new pixel covers 2 x 2 old pixels. A 2 x 2 defect aligned with one
    new pixel fills it (share 1.0 -> True); a single old pixel fills a quarter (0.25 -> False)."""
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:4, 2:4] = 255  # fills new pixel (1, 1)
    mask[6, 6] = 255  # a quarter of new pixel (3, 3)
    path = tmp_path / "m.png"
    Image.fromarray(mask).save(path)
    small = load_mask(path, size=4)
    assert small[1, 1] and small.sum() == 1
    assert load_mask(None, size=4).sum() == 0  # good image: no mask file


def test_load_category_shapes_and_cache(tiny_mvtec: Path, tmp_path: Path) -> None:
    index = index_dataset(tiny_mvtec)
    cache = tmp_path / "cache"
    data = load_category(index, "widget", size=4, cache_dir=cache)
    assert data["images"].shape == (5, 3, 4, 4) and data["images"].dtype == torch.uint8
    assert data["masks"].shape == (5, 1, 4, 4) and data["masks"].dtype == torch.bool
    defect = torch.tensor((data["rows"]["label"] == 1).to_numpy())
    assert data["masks"][~defect].sum() == 0
    assert data["masks"][defect].flatten(1).sum(dim=1).tolist() == [1, 1]  # the 2x2 defect
    assert (cache / "widget_4.pt").exists()
    again = load_category(index, "widget", size=4, cache_dir=cache)  # read from the cache
    assert torch.equal(again["images"], data["images"]) and torch.equal(again["masks"], data["masks"])


def test_load_category_rebuilds_stale_cache(tiny_mvtec: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    load_category(index_dataset(tiny_mvtec), "widget", size=4, cache_dir=cache)
    extra = tiny_mvtec / "widget/train/good/002.png"
    extra.write_bytes((tiny_mvtec / "widget/train/good/000.png").read_bytes())
    data = load_category(index_dataset(tiny_mvtec), "widget", size=4, cache_dir=cache)
    assert len(data["images"]) == 6  # the new image is included, not the old cache
