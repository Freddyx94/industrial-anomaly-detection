"""The web API (Stage 5), called through FastAPI's TestClient: real HTTP requests to the app,
without starting a server. The app runs the stand-in model of conftest.py, so no real model,
dataset or download is needed.
"""

import base64
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from helpers import SIZE, to_pil
from inspection.predict import Inspector

CPU = torch.device("cpu")
MAX_UPLOAD_BYTES = 30_000  # small, so the "too large" case needs only a small test file
NOISE = Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8))


def _client(folder: Path) -> TestClient:
    app = create_app(Inspector(folder, None, CPU), heatmap_low=0.8, max_upload_bytes=MAX_UPLOAD_BYTES,
                     min_side=32, max_pixels=1_000_000)
    return TestClient(app)


@pytest.fixture(scope="module")
def client(stand_in: dict) -> TestClient:
    with _client(stand_in["folder"]) as client:  # `with` runs the startup step (loading the models)
        yield client


def _file(image: Image.Image, format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


def _inspect(client: TestClient, data: bytes, category: str = "widget", name: str = "photo.png"):
    return client.post("/inspect", data={"category": category}, files={"file": (name, data, "image/png")})


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "device": "cpu", "categories": 1}


def test_health_without_models_is_503(tmp_path: Path) -> None:
    """An empty model folder (e.g. a Docker container started without its models) must show up
    as unhealthy, not as a service that fails on every photo."""
    with _client(tmp_path) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert "export_serving_models" in response.json()["detail"]


def test_categories(client: TestClient, stand_in: dict) -> None:
    response = client.get("/categories")
    assert response.status_code == 200
    [widget] = response.json()["categories"]
    assert widget["name"] == "widget" and widget["backbone"] == "resnet18"
    assert widget["threshold"] == pytest.approx(stand_in["threshold"])
    assert widget["percentile"] == 95 and widget["validation_images"] == 4


def test_inspect_a_good_photo(client: TestClient, stand_in: dict) -> None:
    response = _inspect(client, _file(to_pil(stand_in["train"][0])))
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "widget" and body["decision"] == "good"
    assert body["score"] == pytest.approx(0.0, abs=1e-4)
    heatmap = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png_base64"])))
    assert heatmap.format == "PNG" and heatmap.size == (SIZE, SIZE)


def test_inspect_a_jpeg_with_a_block(client: TestClient, stand_in: dict) -> None:
    """JPEG is accepted, and score and decision agree with distance and threshold."""
    photo = stand_in["train"][1].clone()
    photo[:, 24:40, 24:40] = 255
    response = _inspect(client, _file(to_pil(photo), "JPEG"), name="photo.jpg")
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["score"] <= 1
    assert body["score"] == pytest.approx(body["distance"] / (body["distance"] + body["threshold"]))
    assert body["decision"] == ("defect" if body["distance"] > body["threshold"] else "good")


def test_unknown_category_is_404(client: TestClient, stand_in: dict) -> None:
    response = _inspect(client, _file(to_pil(stand_in["train"][0])), category="gearbox")
    assert response.status_code == 404
    assert "widget" in response.json()["detail"]  # names what is available


@pytest.mark.parametrize(("data", "message"), [
    (b"this is a text file, not a photo", "not a readable image"),
    (_file(Image.new("RGB", (64, 64)), "GIF"), "GIF files are not accepted"),
    (_file(NOISE)[:6000], "damaged"),  # a PNG of about 12 kB, cut off after 6 kB
    (_file(Image.new("RGB", (16, 64))), "at least 32"),
    (_file(Image.new("L", (1200, 1000))), "megapixels"),
])
def test_bad_files_are_422(client: TestClient, data: bytes, message: str) -> None:
    response = _inspect(client, data)
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_a_file_named_png_is_judged_by_its_content(client: TestClient) -> None:
    """The name and the declared type are the client's claim; the bytes decide."""
    response = client.post("/inspect", data={"category": "widget"},
                           files={"file": ("photo.png", b"GIF89a not really", "image/png")})
    assert response.status_code == 422


def test_too_large_file_is_413(client: TestClient) -> None:
    noise = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    data = _file(Image.fromarray(noise))  # noise does not compress: about 49 kB
    assert len(data) > MAX_UPLOAD_BYTES
    assert _inspect(client, data).status_code == 413


def test_missing_fields_are_422(client: TestClient, stand_in: dict) -> None:
    """FastAPI's own check of the form: without category or without file, nothing runs."""
    data = _file(to_pil(stand_in["train"][0]))
    assert client.post("/inspect", files={"file": ("photo.png", data, "image/png")}).status_code == 422
    assert client.post("/inspect", data={"category": "widget"}).status_code == 422
