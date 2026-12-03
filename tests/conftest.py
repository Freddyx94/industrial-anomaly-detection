"""Shared test fixtures.

Tests never use the real MVTec images (licence, and CI does not have them). Instead they build a
tiny dataset with the same folder layout from generated 8x8 images, and (Stage 5) a stand-in
served model from generated 64 x 64 images.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from helpers import SIZE
from inspection.features import load_backbone
from inspection.patchcore import PatchCore
from inspection.predict import save_serving_model

CPU = torch.device("cpu")


def _save_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


@pytest.fixture
def tiny_mvtec(tmp_path: Path) -> Path:
    """One category "widget": 2 train good, 1 test good, 2 test "scratch" with masks."""
    root = tmp_path / "mvtec_ad"
    gray = np.full((8, 8, 3), 128, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:4, 2:4] = 255  # a 2x2 "defect"
    for name in ("000", "001"):
        _save_png(root / "widget/train/good" / f"{name}.png", gray)
    _save_png(root / "widget/test/good/000.png", gray)
    for name in ("000", "001"):
        _save_png(root / "widget/test/scratch" / f"{name}.png", gray)
        _save_png(root / "widget/ground_truth/scratch" / f"{name}_mask.png", mask)
    (root / ".DS_Store").write_text("")  # hidden file that must be ignored
    return root


@pytest.fixture(scope="session")
def stand_in(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A folder with one served model, category "widget", built like the real ones: a memory
    bank of all patches of 3 random-texture training images, and a threshold from 4 other
    random-texture "validation" images."""
    g = torch.Generator().manual_seed(0)
    train = torch.randint(0, 256, (3, 3, SIZE, SIZE), dtype=torch.uint8, generator=g)
    validation = torch.randint(0, 256, (4, 3, SIZE, SIZE), dtype=torch.uint8, generator=g)
    model = PatchCore(load_backbone("resnet18", None, CPU), ["layer2", "layer3"], neighbourhood=3, sigma=1,
                      image_size=SIZE, device=CPU)
    model.fit(train, coreset_fraction=1.0, projection_dim=None, seed=0)
    validation_scores = model.predict(validation)[1].numpy()
    folder = tmp_path_factory.mktemp("serving")
    threshold = save_serving_model(folder / "widget.pt", "widget", "resnet18", model, None, validation_scores, 95)
    return {"folder": folder, "train": train, "threshold": threshold, "validation_scores": validation_scores}
