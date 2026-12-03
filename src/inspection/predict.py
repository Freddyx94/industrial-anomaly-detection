"""Inspect one photo with the served model (Stage 5): PatchCore, one memory bank per category.

Why one module for this: the API, the demo and the check script must do exactly the same steps
(prepare the photo as the training images were prepared, score it, apply the category's
threshold, draw the heatmap). One function per step keeps them identical, and the tests check
each step once.

The served model of a category is one file in models/serving/ (git-ignored): the memory bank,
the settings it was built with, and the threshold from Stage 4 (a percentile of the scores of
good validation images). scripts/export_serving_models.py writes these files.
"""

import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from inspection.config import project_path
from inspection.device import get_device
from inspection.features import BACKBONE_WEIGHTS, load_backbone
from inspection.patchcore import PatchCore
from inspection.thresholds import threshold_from_good

FORMAT_VERSION = 1  # raised whenever the file layout changes, so old files fail loudly

# Colours of the heatmap: light blue to dark blue, the same scale as the notebook figures.
HEATMAP_COLOURS = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def weights_name(backbone: str, weights_dir: Path | None) -> str | None:
    """File name of the ImageNet weights load_backbone uses (None: random test weights).

    Stored in each serving file, so a bank is never used with other weights than it was built
    with: its distances would be meaningless."""
    return None if weights_dir is None else BACKBONE_WEIGHTS[backbone].url.rsplit("/", 1)[-1]


def defect_score(distance: float, threshold: float) -> float:
    """PatchCore's image score (a distance, 0 or more) as a number between 0 and 1.

    score = distance / (distance + threshold). Why this form: it is 0 for a perfect match,
    exactly 0.5 at the category's threshold and close to 1 for very large distances, so
    "defect" means score > 0.5 in every category. It never changes the order of two images, so
    AUROC stays the same as with the raw distance. It is not a probability: 0.7 does not mean
    "70% sure".
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    if distance < 0:
        raise ValueError(f"distance must be 0 or more, got {distance}")
    return distance / (distance + threshold)


def prepare_image(image: Image.Image, size: int) -> torch.Tensor:
    """A photo as the models saw their training images: uint8 tensor (3, size, size).

    1. Turn the photo upright if the camera stored its rotation as metadata (EXIF, common in
       phone photos).
    2. Three colour channels: grayscale and transparent images are converted to RGB, as
       data.load_image did for the training images.
    3. Cut the largest centred square. Every MVTec image is square, and squeezing a wide photo
       into a square would distort the product. For a square photo this changes nothing.
    4. Resize to size x size with bilinear interpolation, exactly as data.load_image did.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    pixels = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1)


def save_serving_model(path: Path, category: str, backbone: str, model: PatchCore,
                       weights: str | None, validation_scores: np.ndarray, percentile: float) -> float:
    """Save everything needed to inspect photos of one category; returns the threshold.

    validation_scores: the image scores of the category's good validation images (never used to
    build the bank). The threshold is their `percentile`, as fixed in Stage 4. The scores are
    kept in the file, so the demo can show where a new photo lies among good ones.
    """
    if model.memory_bank is None:
        raise ValueError("the model has no memory bank: call fit() or set memory_bank first")
    threshold = threshold_from_good(validation_scores, percentile)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": FORMAT_VERSION, "category": category, "backbone": backbone, "weights": weights,
        "layers": list(model.layers), "neighbourhood": model.neighbourhood, "smoothing_sigma": model.sigma,
        "image_size": model.image_size, "pad": model.pad, "zero_border": model.zero_border,
        "memory_bank": model.memory_bank.cpu(), "percentile": percentile, "threshold": threshold,
        "validation_scores": torch.tensor(np.asarray(validation_scores), dtype=torch.float64),
    }, path)
    return threshold


@dataclass(frozen=True)
class Inspection:
    """The result for one photo.

    score: 0 to 1, above 0.5 means defect (see defect_score). distance: PatchCore's raw image
    score (the highest value of the anomaly map). anomaly_map: (size, size) float32, raw
    distances per pixel. image: the prepared photo the map belongs to (3, size, size) uint8.
    """
    category: str
    score: float
    distance: float
    threshold: float
    is_defect: bool
    anomaly_map: np.ndarray
    image: torch.Tensor


class Inspector:
    """Loads the served models from a folder and inspects one photo at a time.

    Each category's memory bank is loaded on its first use and then kept (100 to 200 MB each
    with WideResNet-50-2); backbones are shared between categories. A lock lets only one photo
    through the model at a time: a web server may call inspect() from several threads, and a
    category must not be loaded twice at once.
    """

    def __init__(self, models_dir: Path, weights_dir: Path | None, device: torch.device) -> None:
        self.files = {path.stem: path for path in sorted(Path(models_dir).glob("*.pt"))}
        self.weights_dir, self.device = weights_dir, device
        self._backbones: dict[str, torch.nn.Module] = {}
        self._models: dict[str, tuple[PatchCore, dict]] = {}
        self._lock = threading.Lock()

    @property
    def categories(self) -> list[str]:
        """The categories with a model file, in alphabetical order."""
        return list(self.files)

    def _model(self, category: str) -> tuple[PatchCore, dict]:
        """The PatchCore model of a category and its saved settings, loaded on first use."""
        if category not in self.files:
            raise KeyError(f"no model for category {category!r}; available: {', '.join(self.categories)}")
        if category not in self._models:
            saved = torch.load(self.files[category], weights_only=True)  # plain data, no code
            if saved.get("format_version") != FORMAT_VERSION or saved.get("category") != category:
                raise ValueError(f"{self.files[category]} is not a version-{FORMAT_VERSION} model of {category!r}")
            expected = weights_name(saved["backbone"], self.weights_dir)
            if saved["weights"] != expected:
                raise ValueError(f"{category}: bank built with weights {saved['weights']}, but {expected} would be loaded")
            if saved["backbone"] not in self._backbones:
                self._backbones[saved["backbone"]] = load_backbone(saved["backbone"], self.weights_dir, self.device)
            model = PatchCore(self._backbones[saved["backbone"]], saved["layers"], saved["neighbourhood"],
                              saved["smoothing_sigma"], saved["image_size"], self.device,
                              memory_bank=saved["memory_bank"].to(self.device), pad=saved["pad"],
                              zero_border=saved["zero_border"])
            self._models[category] = (model, saved)
        return self._models[category]

    def load(self, categories: list[str] | None = None) -> None:
        """Load the given categories (default: all) now instead of on their first photo, so the
        first request of a web server is not slower than the others."""
        with self._lock:
            for category in categories or self.categories:
                self._model(category)

    def threshold(self, category: str) -> float:
        """The category's decision threshold (raw distance units)."""
        return self.describe(category)["threshold"]

    def describe(self, category: str) -> dict:
        """What a category's model is: backbone, threshold and the rule it came from."""
        with self._lock:
            saved = self._model(category)[1]
        return {"backbone": saved["backbone"], "threshold": float(saved["threshold"]),
                "percentile": float(saved["percentile"]), "validation_images": len(saved["validation_scores"])}

    def validation_scores(self, category: str) -> np.ndarray:
        """The image scores of the good validation photos the threshold came from (the demo
        shows where a new photo lies among them)."""
        with self._lock:
            return self._model(category)[1]["validation_scores"].numpy()

    def inspect(self, image: Image.Image, category: str) -> Inspection:
        """Score one photo of the given category. Raises KeyError for an unknown category."""
        with self._lock:
            model, saved = self._model(category)
            prepared = prepare_image(image, model.image_size)
            maps, scores = model.predict(prepared[None])
        distance, threshold = float(scores[0]), float(saved["threshold"])
        return Inspection(category=category, score=defect_score(distance, threshold), distance=distance,
                          threshold=threshold, is_defect=distance > threshold,  # as thresholds.decide
                          anomaly_map=maps[0].numpy(), image=prepared)


ALLOWED_FORMATS = {"PNG", "JPEG"}  # what Pillow reports after reading the file's first bytes


def open_photo(data: bytes, min_side: int, max_pixels: int) -> Image.Image:
    """Uploaded file bytes as a decoded photo; ValueError with a readable message otherwise.
    Used by the API and the demo, so both accept and refuse the same files.

    The type is taken from the file's content, not from its name or the Content-Type header the
    client sends: both can be wrong. Size limits are checked from the file header, before the
    pixels are decoded, so a small file that claims huge dimensions is refused cheaply.
    """
    try:
        image = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise ValueError("not a readable image: upload a PNG or JPEG photo") from None
    if image.format not in ALLOWED_FORMATS:
        raise ValueError(f"{image.format} files are not accepted: upload a PNG or JPEG photo")
    width, height = image.size
    if min(width, height) < min_side:
        raise ValueError(f"photo is {width} x {height} pixels; both sides must be at least {min_side}")
    if width * height > max_pixels:
        raise ValueError(f"photo is {width} x {height} pixels; at most {max_pixels / 1e6:.0f} megapixels")
    try:
        image.load()
    except OSError:
        raise ValueError("the image file is damaged or incomplete") from None
    return image

def inspector_from_config(config: dict) -> Inspector:
    """The Inspector for the settings in config.yaml, on the fastest device.

    Two environment variables change where the models come from, without editing config.yaml
    (used by CI, the tests of the demo, and Docker):
      INSPECTION_SERVING_DIR=<folder>  model files from this folder (default: paths.serving_dir)
      INSPECTION_RANDOM_WEIGHTS=1      random backbone weights instead of ImageNet's. Only for the
                                       stand-in model of inspection.stand_in: real model files are
                                       refused with random weights (see weights_name).
    """
    paths = config["paths"]
    serving_dir = os.environ.get("INSPECTION_SERVING_DIR") or project_path(paths["serving_dir"])
    random_weights = os.environ.get("INSPECTION_RANDOM_WEIGHTS") == "1"
    return Inspector(Path(serving_dir), None if random_weights else project_path(paths["pretrained_dir"]),
                     get_device())


def _colour_ramp(values: np.ndarray) -> np.ndarray:
    """Values 0..1 -> RGB floats 0..1 along HEATMAP_COLOURS (linear between the anchors)."""
    anchors = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in HEATMAP_COLOURS])
    positions = np.linspace(0, 1, len(anchors))
    return np.stack([np.interp(values, positions, anchors[:, channel]) for channel in range(3)], axis=-1)


def heatmap_overlay(inspection: Inspection, low: float, opacity: float = 0.65) -> Image.Image:
    """The prepared photo with the anomaly map drawn over it, on a fixed scale per category.

    Each pixel's value is divided by the category's threshold. Below `low` (e.g. 0.6 x the
    threshold) the photo is shown unchanged; from there to the threshold the colour gets
    stronger and darker; at or above the threshold it is fully coloured. Why a fixed scale and
    not each map's own maximum: rescaling would paint the strongest normal spot of a good photo
    as hot as a real defect (the same reason Stage 4 kept Grad-CAM's raw values).
    """
    relative = inspection.anomaly_map / inspection.threshold
    strength = np.clip((relative - low) / (1 - low), 0, 1)  # 0 below low, 1 at the threshold
    photo = inspection.image.permute(1, 2, 0).numpy() / 255
    alpha = (opacity * strength)[..., None]
    blended = (1 - alpha) * photo + alpha * _colour_ramp(strength)
    return Image.fromarray(np.round(blended * 255).astype(np.uint8))


def png_bytes(image: Image.Image) -> bytes:
    """An image as PNG file bytes (for the API's base64 field and for downloads)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
