"""The serving path (Stage 5): score mapping, photo preparation, saving and loading a model,
inspecting a photo, and the heatmap.

No real model and no download: a stand-in model is built from a randomly initialised ResNet-18
(always the same weights, see load_backbone) and generated 64 x 64 images. It goes through
exactly the same functions as the real WideResNet-50-2 models.
"""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from inspection.data import load_image
from inspection.features import load_backbone
from inspection.patchcore import PatchCore
from inspection.predict import (
    Inspection,
    Inspector,
    defect_score,
    heatmap_overlay,
    png_bytes,
    prepare_image,
    save_serving_model,
)

CPU = torch.device("cpu")
SIZE = 64


def _to_pil(image: torch.Tensor) -> Image.Image:
    """(3, H, W) uint8 tensor -> PIL image, as a photo file would arrive."""
    return Image.fromarray(image.permute(1, 2, 0).numpy())


@pytest.fixture(scope="module")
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


def test_defect_score_is_one_half_at_the_threshold() -> None:
    assert defect_score(0.0, 2.0) == 0.0
    assert defect_score(2.0, 2.0) == 0.5
    assert defect_score(6.0, 2.0) == 0.75
    assert defect_score(1.0, 2.0) < defect_score(1.5, 2.0) < defect_score(2.5, 2.0) < 1  # keeps the order


@pytest.mark.parametrize(("distance", "threshold"), [(1.0, 0.0), (1.0, -1.0), (-0.1, 1.0)])
def test_defect_score_refuses_impossible_values(distance: float, threshold: float) -> None:
    with pytest.raises(ValueError):
        defect_score(distance, threshold)


def test_prepare_image_matches_the_training_images(tmp_path: Path) -> None:
    """For a square photo, the serving path gives exactly the pixels data.load_image gave the
    training images (here a grayscale photo, like screw and grid)."""
    pixels = np.random.default_rng(0).integers(0, 256, (40, 40), dtype=np.uint8)
    path = tmp_path / "photo.png"
    Image.fromarray(pixels, mode="L").save(path)
    with Image.open(path) as photo:
        prepared = prepare_image(photo, 16)
    assert prepared.dtype == torch.uint8 and prepared.shape == (3, 16, 16)
    assert torch.equal(prepared, torch.tensor(load_image(path, 16)).permute(2, 0, 1))


def test_prepare_image_keeps_the_centred_square_of_a_wide_photo() -> None:
    """30 x 20 photo: 5 red columns on each side, green in the middle. The centred 20 x 20
    square is all green, so nothing is squeezed."""
    pixels = np.zeros((20, 30, 3), dtype=np.uint8)
    pixels[:, :, 0] = 255
    pixels[:, 5:25] = (0, 255, 0)
    prepared = prepare_image(Image.fromarray(pixels), 20)
    assert (prepared[1] == 255).all() and (prepared[0] == 0).all()


def test_prepare_image_turns_the_photo_upright() -> None:
    """A phone stores 'rotate 90 degrees clockwise' as metadata (EXIF orientation 6) instead of
    turning the pixels. The stored photo is 32 x 16, left half white; shown upright it is 16 x 32
    with the white half on top."""
    pixels = np.zeros((16, 32), dtype=np.uint8)
    pixels[:, :16] = 255
    exif = Image.Exif()
    exif[0x0112] = 6  # the EXIF orientation tag
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG", exif=exif)
    buffer.seek(0)
    prepared = prepare_image(Image.open(buffer), 16)  # centred square of the upright photo
    assert (prepared[:, :8] == 255).all() and (prepared[:, 8:] == 0).all()


def test_saved_threshold_is_the_95th_percentile_of_the_validation_scores(stand_in: dict) -> None:
    inspector = Inspector(stand_in["folder"], None, CPU)
    assert inspector.categories == ["widget"]
    assert inspector.threshold("widget") == pytest.approx(np.percentile(stand_in["validation_scores"], 95))


def test_a_training_photo_is_good(stand_in: dict) -> None:
    """Every patch of a training photo is in the bank: distance 0, score 0, decision good."""
    result = Inspector(stand_in["folder"], None, CPU).inspect(_to_pil(stand_in["train"][0]), "widget")
    assert result.distance == pytest.approx(0.0, abs=1e-4)
    assert result.score == pytest.approx(0.0, abs=1e-4)
    assert not result.is_defect
    assert result.anomaly_map.shape == (SIZE, SIZE)


def test_a_painted_block_is_found_and_scored_consistently(stand_in: dict) -> None:
    """A training photo with a flat white 16 x 16 block: the map's hottest pixel lies in the
    block, and score and decision follow from the distance and the threshold."""
    photo = stand_in["train"][1].clone()
    photo[:, 24:40, 24:40] = 255
    result = Inspector(stand_in["folder"], None, CPU).inspect(_to_pil(photo), "widget")
    row, col = np.unravel_index(result.anomaly_map.argmax(), result.anomaly_map.shape)
    assert 20 <= row < 44 and 20 <= col < 44  # inside the block, give or take the blur
    assert result.distance > 0
    assert result.score == pytest.approx(result.distance / (result.distance + result.threshold))
    assert result.is_defect == (result.distance > result.threshold)


def test_unknown_category_is_refused(stand_in: dict) -> None:
    with pytest.raises(KeyError, match="widget"):  # the message names the available categories
        Inspector(stand_in["folder"], None, CPU).inspect(_to_pil(stand_in["train"][0]), "gearbox")


def test_a_bank_is_never_used_with_other_weights(stand_in: dict, tmp_path: Path) -> None:
    """A model file says which ImageNet weights its bank was built with; loading it with other
    weights (here: the random test weights) is refused instead of giving meaningless scores."""
    model = PatchCore(load_backbone("resnet18", None, CPU), ["layer2", "layer3"], 3, 1, SIZE, CPU,
                      memory_bank=torch.zeros(4, 384))
    save_serving_model(tmp_path / "widget.pt", "widget", "resnet18", model, "resnet18-f37072fd.pth",
                       np.array([1.0, 2.0]), 95)
    with pytest.raises(ValueError, match="weights"):
        Inspector(tmp_path, None, CPU).inspect(_to_pil(stand_in["train"][0]), "widget")


def _inspection(anomaly_map: np.ndarray, threshold: float = 2.0) -> Inspection:
    image = torch.full((3, *anomaly_map.shape), 100, dtype=torch.uint8)
    return Inspection("widget", 0.5, float(anomaly_map.max()), threshold, False, anomaly_map, image)


def test_heatmap_colours_only_high_values() -> None:
    """Fixed scale: below low x threshold the photo is unchanged; at the threshold the colour is
    strongest."""
    anomaly_map = np.zeros((8, 8), dtype=np.float32)
    anomaly_map[2:4, 2:4] = 2.0  # at the threshold
    anomaly_map[6, 6] = 1.5      # 0.75 x the threshold: below low = 0.8
    overlay = np.asarray(heatmap_overlay(_inspection(anomaly_map), low=0.8)).astype(int)
    photo = np.full((8, 8, 3), 100)
    coloured = (overlay != photo).any(axis=-1)
    assert coloured[2:4, 2:4].all()
    assert coloured.sum() == 4  # nothing else, the 0.75 pixel included


def test_png_bytes_round_trip() -> None:
    image = heatmap_overlay(_inspection(np.ones((8, 8), dtype=np.float32)), low=0.8)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(png_bytes(image)))), np.asarray(image))
