"""The request and response formats of the API, as Pydantic classes.

Why classes instead of plain dicts: FastAPI checks every response against them (a score outside
0 to 1 would be an error on our side, not a silent wrong answer), and it draws the API's
documentation page (/docs) and its OpenAPI description from the same classes, so the
documentation cannot drift away from the code.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    """GET /health: is the service up, and does it have models to work with?"""
    status: Literal["ok"]
    device: str = Field(description="where the model runs: cuda, mps (Apple GPU) or cpu")
    categories: int = Field(ge=1, description="number of product categories with a model")


class CategoryInfo(BaseModel):
    """One product category the service can inspect."""
    name: str
    backbone: str = Field(description="the pretrained network that describes the photo's patches")
    threshold: float = Field(gt=0, description="decision threshold, in PatchCore distance units")
    percentile: float = Field(description="the threshold is this percentile of the good validation scores")
    validation_images: int = Field(description="number of good validation photos the threshold came from")


class Categories(BaseModel):
    """GET /categories."""
    categories: list[CategoryInfo]


class InspectResult(BaseModel):
    """POST /inspect: the verdict for one photo."""
    category: str
    score: float = Field(ge=0, le=1, description="0 to 1; above 0.5 means defect. Not a probability: "
                                                 "distance / (distance + threshold)")
    decision: Literal["good", "defect"]
    distance: float = Field(ge=0, description="PatchCore's raw score: the highest value of the anomaly map")
    threshold: float = Field(gt=0, description="the category's threshold, in the same units as distance")
    heatmap_png_base64: str = Field(description="the prepared 256 x 256 photo with the anomaly map drawn "
                                                "over it, as a base64-encoded PNG")
    inference_ms: float = Field(description="time for scoring and drawing the heatmap, in milliseconds")


class ErrorMessage(BaseModel):
    """Every error this API raises itself (404, 413, 422 for a bad photo, 503)."""
    detail: str
