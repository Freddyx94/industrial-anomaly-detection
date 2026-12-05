"""Write the example files of the Postman collection to postman/examples/ (committed).

They are generated, not MVTec photos: MVTec AD's photos may only be shared for non-commercial
use and under the same licence (CC BY-NC-SA 4.0), so the collection uses none and can be passed
on freely. The "part" is a drawn metal washer on a light
background: something photo-like for the API to score. Its score means nothing for any real
category; the Postman tests only check that the API answers correctly.

    .venv/bin/python scripts/make_postman_examples.py
"""

import numpy as np
from PIL import Image

from inspection.config import project_path

OUT = project_path("postman/examples")


def washer(size: int = 256) -> Image.Image:
    """A grey ring with a soft shading on a light, slightly uneven background (RGB)."""
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    radius = np.hypot(x - 0.5, y - 0.5)
    background = 225 + 15 * x - 10 * y  # light, with a gentle lighting gradient
    ring = (radius > 0.15) & (radius < 0.38)
    metal = 120 + 60 * np.cos(8 * radius) - 40 * (x - 0.5)  # shading across the ring
    grey = np.where(ring, metal, background)
    rgb = np.stack([grey, grey * 0.98, grey * 0.95], axis=-1)  # a slightly warm tint
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    part = washer()
    part.save(OUT / "generated_part.png")
    part.save(OUT / "generated_part.jpg", quality=90)
    part.save(OUT / "generated_part.gif")  # a real image, but a type the API does not accept
    washer(32).save(OUT / "too_small.png")  # below serving.min_side_px (64)
    (OUT / "not_a_photo.txt").write_text("This is a text file, not a photo. The API must refuse it (422).\n")
    for path in sorted(OUT.iterdir()):
        print(f"{path.relative_to(project_path('.'))}  {path.stat().st_size / 1000:.1f} kB")


if __name__ == "__main__":
    main()
