"""Web API for the served model (Stage 5): send a photo and its product category, get a score,
a decision and a heatmap.

Endpoints:
    GET  /health      is the service up (and does it have models)?
    GET  /categories  the categories it can inspect, with their thresholds
    POST /inspect     form data: category (text) and file (a PNG or JPEG photo)

Run locally (after scripts/export_serving_models.py):
    .venv/bin/uvicorn api.main:app --port 8000
then open http://127.0.0.1:8000/docs: FastAPI builds a page from this code where every endpoint
can be tried in the browser.

Bad input gets a clear status code and message, never a crash:
    404  unknown category
    413  file larger than serving.max_upload_mb
    422  missing field, not a PNG or JPEG, damaged file, photo too small or too large
    503  /health when no model files were found
"""

import base64
import io
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from api.schemas import Categories, CategoryInfo, ErrorMessage, Health, InspectResult
from inspection.config import load_config, project_path
from inspection.device import get_device
from inspection.predict import Inspector, heatmap_overlay, png_bytes

ALLOWED_FORMATS = {"PNG", "JPEG"}  # what Pillow reports after reading the file's first bytes


def read_photo(data: bytes, min_side: int, max_pixels: int) -> Image.Image:
    """The uploaded bytes as a decoded photo; ValueError with a readable message otherwise.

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


def create_app(inspector: Inspector, heatmap_low: float, max_upload_bytes: int, min_side: int,
               max_pixels: int) -> FastAPI:
    """The FastAPI app around an Inspector. Built by a function so the tests can make one with a
    tiny stand-in model and small limits."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Before the first request, not during it: load every memory bank, then score one plain
        # grey photo per category. A GPU prepares its programs on the first real run (about half
        # a second on the Apple GPU, measured 2026-12-03); the warm-up pays that once, at startup.
        inspector.load()
        for category in inspector.categories:
            inspector.inspect(Image.new("RGB", (min_side, min_side), (128, 128, 128)), category)
        yield

    app = FastAPI(title="Visual quality inspection", version="0.1.0", lifespan=lifespan,
                  description="Finds defects in product photos with a PatchCore model trained only on "
                              "photos of good products (MVTec AD categories). Non-commercial: the "
                              "models are built from MVTec AD (CC BY-NC-SA 4.0).")
    errors = {code: {"model": ErrorMessage} for code in (404, 413, 422)}

    @app.get("/health", responses={503: {"model": ErrorMessage}})
    def health() -> Health:
        if not inspector.categories:
            raise HTTPException(503, "no model files found: run scripts/export_serving_models.py")
        return Health(status="ok", device=inspector.device.type, categories=len(inspector.categories))

    @app.get("/categories")
    def categories() -> Categories:
        return Categories(categories=[CategoryInfo(name=name, **inspector.describe(name))
                                      for name in inspector.categories])

    @app.post("/inspect", responses=errors)
    def inspect(category: Annotated[str, Form(description="product category, e.g. bottle")],
                file: Annotated[UploadFile, File(description="photo of one product, PNG or JPEG")]
                ) -> InspectResult:
        # A plain `def` (not `async def`): FastAPI then runs it in a worker thread, so a slow
        # inspection does not block other requests such as /health.
        if category not in inspector.categories:
            raise HTTPException(404, f"unknown category {category!r}; available: {', '.join(inspector.categories)}")
        data = file.file.read(max_upload_bytes + 1)  # one byte more than allowed tells us it is too large
        if len(data) > max_upload_bytes:
            raise HTTPException(413, f"file is larger than {max_upload_bytes / 1e6:g} MB")
        try:
            photo = read_photo(data, min_side, max_pixels)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        start = time.perf_counter()
        result = inspector.inspect(photo, category)
        heatmap = png_bytes(heatmap_overlay(result, heatmap_low))
        return InspectResult(category=category, score=result.score,
                             decision="defect" if result.is_defect else "good", distance=result.distance,
                             threshold=result.threshold, heatmap_png_base64=base64.b64encode(heatmap).decode("ascii"),
                             inference_ms=1000 * (time.perf_counter() - start))

    return app


def app_from_config() -> FastAPI:
    """The app with the settings in config.yaml (section serving).

    Two environment variables change where the models come from, without editing config.yaml:
      INSPECTION_SERVING_DIR=<folder>  model files from this folder (default: paths.serving_dir)
      INSPECTION_RANDOM_WEIGHTS=1      random backbone weights instead of ImageNet's. Only for the
                                       stand-in model of inspection.stand_in (CI): the Inspector
                                       refuses real model files with random weights.
    """
    config = load_config()
    paths, serving = config["paths"], config["serving"]
    serving_dir = os.environ.get("INSPECTION_SERVING_DIR") or project_path(paths["serving_dir"])
    weights_dir = None if os.environ.get("INSPECTION_RANDOM_WEIGHTS") == "1" else project_path(paths["pretrained_dir"])
    inspector = Inspector(Path(serving_dir), weights_dir, get_device())
    return create_app(inspector, serving["heatmap_low"], int(serving["max_upload_mb"] * 1e6),
                      serving["min_side_px"], int(serving["max_megapixels"] * 1e6))


app = app_from_config()  # what `uvicorn api.main:app` runs; models are loaded at startup, not here
