"""The Streamlit demo (app/demo.py), run headless with Streamlit's AppTest: the real script, with
widgets set and files uploaded from the test instead of a browser. It runs on the stand-in model
of conftest.py, so no dataset and no download are needed.
"""

import io

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from helpers import to_pil
from inspection.config import project_path

DEMO = str(project_path("app/demo.py"))


@pytest.fixture
def demo(stand_in: dict, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("INSPECTION_SERVING_DIR", str(stand_in["folder"]))
    monkeypatch.setenv("INSPECTION_RANDOM_WEIGHTS", "1")
    return AppTest.from_file(DEMO, default_timeout=60).run()


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_demo_starts_and_asks_for_a_photo(demo: AppTest) -> None:
    """Without the dataset for the category (there is no MVTec "widget"), the choices are an
    upload or the generated sample, and nothing is scored before a photo is chosen."""
    assert not demo.exception
    assert demo.sidebar.selectbox[0].options == ["widget"]
    assert demo.sidebar.radio[0].options == ["Upload a photo", "Generated sample"]
    assert "Choose a photo" in demo.info[0].value
    assert not demo.metric


def test_demo_scores_the_generated_sample(demo: AppTest) -> None:
    demo.sidebar.radio[0].set_value("Generated sample").run()
    assert not demo.exception
    score = float(demo.metric[0].value)
    assert demo.metric[0].label == "Score" and 0 <= score <= 1
    assert len(demo.success) + len(demo.error) == 1  # exactly one verdict
    assert ("Defect" in demo.error[0].value) if score > 0.5 else ("Good" in demo.success[0].value)


def test_demo_inspects_an_uploaded_photo(demo: AppTest, stand_in: dict) -> None:
    """A training photo of the stand-in model: distance 0, so the verdict is good."""
    demo.sidebar.file_uploader[0].upload("photo.png", _png(to_pil(stand_in["train"][0])), "image/png").run()
    assert not demo.exception
    assert demo.metric[0].value == "0.00"
    assert "Good" in demo.success[0].value


def test_demo_refuses_a_file_that_is_not_a_photo(demo: AppTest) -> None:
    demo.sidebar.file_uploader[0].upload("photo.png", b"not a photo at all", "image/png").run()
    assert not demo.exception
    assert "not a readable image" in demo.sidebar.error[0].value
    assert not demo.metric
