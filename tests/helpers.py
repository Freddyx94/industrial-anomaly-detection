"""Small helpers shared by the Stage 5 tests (conftest.py holds the fixtures)."""

import torch
from PIL import Image

from inspection.stand_in import SIZE  # noqa: F401  (image size of the stand-in model)


def to_pil(image: torch.Tensor) -> Image.Image:
    """(3, H, W) uint8 tensor -> PIL image, as a photo file would arrive."""
    return Image.fromarray(image.permute(1, 2, 0).numpy())
