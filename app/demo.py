"""Streamlit demo (Stage 5): choose a product category and a photo, see the verdict and where
the model finds something unusual.

Run:
    .venv/bin/streamlit run app/demo.py
It opens in the browser at http://localhost:8501. It uses the same inspection code as the API
(inspection.predict) directly, so the API does not need to be running.

Photos to try:
  - your own photo (PNG or JPEG);
  - a generated sample (postman/examples/generated_part.png): a drawn washer, not a real product;
  - MVTec test photos, only if the dataset is in data/mvtec_ad on this machine. They are not in
    the repository and not in the Docker image (licence).
"""

import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy import ndimage

from inspection.config import load_config, project_path
from inspection.data import load_mask
from inspection.plotting import INK, INK_MUTED, INK_SECONDARY, MASK, SERIES, apply_style
from inspection.predict import Inspection, Inspector, heatmap_overlay, inspector_from_config, open_photo

CONFIG = load_config()
SERVING = CONFIG["serving"]
DATA_DIR = project_path(CONFIG["paths"]["data_dir"])
RESULTS_DIR = project_path(CONFIG["paths"]["results_dir"])
SAMPLE = project_path("postman/examples/generated_part.png")
METHOD_NAMES = {"wide_resnet50_2": "PatchCore WideResNet-50-2", "resnet18": "PatchCore ResNet-18"}
FROM_MVTEC, FROM_UPLOAD, FROM_SAMPLE = "MVTec test photo (local dataset)", "Upload a photo", "Generated sample"


@st.cache_resource(show_spinner="Loading the model …")
def get_inspector(serving_dir: str | None, random_weights: str | None) -> Inspector:
    """One Inspector for every visitor of this server: it holds the memory banks (100 to 200 MB
    each), which must not be loaded again for every click. The two arguments are the environment
    settings read by inspector_from_config; passing them makes a change start a new Inspector."""
    return inspector_from_config(CONFIG)


@st.cache_data
def stage4_expectation(category: str, backbone: str, percentile: float) -> dict | None:
    """How this category's threshold did on MVTec's test photos in Stage 4 (mean of the five
    splits), or None if Stage 4 has no result for it (e.g. the stand-in model in CI)."""
    path = RESULTS_DIR / "stage4_thresholds.csv"
    if percentile != 95 or not path.exists():
        return None
    table = pd.read_csv(path)
    rows = table[(table["category"] == category) & (table["method"] == METHOD_NAMES.get(backbone))
                 & (table["rule"] == "95th percentile")]
    if rows.empty:
        return None
    return {"caught": rows["detection rate"].mean(), "good rejected": rows["false reject rate"].mean()}


def mvtec_photos(category: str) -> dict[str, list[Path]]:
    """The category's test photos in the local dataset, by folder ("good" first); empty if the
    dataset is not on this machine."""
    test_dir = DATA_DIR / category / "test"
    if not test_dir.is_dir():
        return {}
    folders = sorted((d for d in test_dir.iterdir() if d.is_dir()), key=lambda d: (d.name != "good", d.name))
    return {d.name: sorted(d.glob("*.png")) for d in folders}


def with_outline(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """The image with the border of the true defect drawn in red (2 pixels wide)."""
    border = mask & ~ndimage.binary_erosion(mask, iterations=2)
    pixels = np.asarray(image).copy()
    pixels[border] = [int(MASK[i:i + 2], 16) for i in (1, 3, 5)]
    return Image.fromarray(pixels)


def score_chart(result: Inspection, validation_scores: np.ndarray) -> plt.Figure:
    """Where this photo's distance lies among the good validation photos the threshold came
    from: right of the dashed line means defect."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 1.9), layout="constrained")
    jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(validation_scores))  # only to separate dots
    ax.scatter(validation_scores, 1 + jitter, s=18, color=INK_MUTED, alpha=0.85, linewidths=0)
    ax.scatter([result.distance], [0], s=90, color=SERIES[1], edgecolors="white", linewidths=1.5, zorder=3)
    ax.axvline(result.threshold, color=INK_SECONDARY, linestyle="--", linewidth=1)
    ax.text(result.threshold, 1.45, " threshold", color=INK_SECONDARY, fontsize=8.5, va="center")
    # Positions on a line, not lengths from zero: the axis shows only the range of the values.
    values = np.append(validation_scores, [result.distance, result.threshold])
    span = values.max() - values.min()
    ax.set_xlim(values.min() - 0.08 * span, values.max() + 0.08 * span)
    ax.set_ylim(-0.5, 1.6)
    ax.set_yticks([0, 1], ["this photo", "good validation\nphotos"], fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_xlabel("distance to the nearest good patch (higher = less like the good photos)", fontsize=8.5)
    return fig


st.set_page_config(page_title="Visual quality inspection", page_icon=":material/search:", layout="wide")
st.title("Visual quality inspection")
st.caption("A model that has only seen photos of good products marks what looks unusual. "
           "PatchCore with a pretrained WideResNet-50-2, one memory bank per product category. "
           "Learning project; models built from MVTec AD (Bergmann et al., CVPR 2019), CC BY-NC-SA 4.0, "
           "non-commercial.")

inspector = get_inspector(os.environ.get("INSPECTION_SERVING_DIR"), os.environ.get("INSPECTION_RANDOM_WEIGHTS"))
if not inspector.categories:
    st.error("No model files found. Run `scripts/export_serving_models.py` first.", icon=":material/error:")
    st.stop()

# --- Sidebar: category and photo -----------------------------------------------------------------
with st.sidebar:
    category = st.selectbox("Product category", inspector.categories)
    info = inspector.describe(category)
    photos = mvtec_photos(category)
    sources = ([FROM_MVTEC] if photos else []) + [FROM_UPLOAD, FROM_SAMPLE]
    source = st.radio("Photo", sources)
    photo, true_mask, photo_name = None, None, None
    if source == FROM_MVTEC:
        folder = st.selectbox("Folder (good, or the defect type)", list(photos))
        path = st.selectbox("Photo", photos[folder], format_func=lambda p: p.name)
        photo, photo_name = Image.open(path), f"{category}/test/{folder}/{path.name}"
        if folder != "good":
            mask_path = DATA_DIR / category / "ground_truth" / folder / f"{path.stem}_mask.png"
            true_mask = load_mask(mask_path, CONFIG["image"]["resize"]) if mask_path.exists() else None
        st.caption("From your local copy of MVTec AD (not part of the repository).")
    elif source == FROM_UPLOAD:
        uploaded = st.file_uploader("PNG or JPEG", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            try:
                photo = open_photo(uploaded.getvalue(), SERVING["min_side_px"], int(SERVING["max_megapixels"] * 1e6))
                photo_name = uploaded.name
            except ValueError as error:
                st.error(str(error), icon=":material/error:")
        st.caption("A photo of one product of the chosen category, taken from above on a plain "
                   "background like MVTec's. The model only knows MVTec's camera setup.")
    else:
        photo, photo_name = Image.open(SAMPLE), "generated_part.png"
        st.caption("A drawn washer, not a real product of any category: its score means nothing. "
                   "It is here to show how the demo works without the dataset.")

    st.divider()
    st.markdown(f"**Model for {category}:** PatchCore, `{info['backbone']}` backbone. Threshold "
                f"{info['threshold']:.3f}: the {info['percentile']:.0f}th percentile of the scores of "
                f"{info['validation_images']} good validation photos.")
    expected = stage4_expectation(category, info["backbone"], info["percentile"])
    if expected is not None:
        st.markdown(f"**On MVTec's test photos** (Stage 4) this threshold caught "
                    f"{expected['caught']:.1%} of the defects and rejected {expected['good rejected']:.1%} "
                    "of the good photos (about 5% was expected).")

# --- Main area: the verdict --------------------------------------------------------------------
if photo is None:
    st.info("Choose a photo in the sidebar.", icon=":material/arrow_back:")
    st.stop()

start = time.perf_counter()
result = inspector.inspect(photo, category)
heatmap = heatmap_overlay(result, SERVING["heatmap_low"])
elapsed_ms = 1000 * (time.perf_counter() - start)

if result.is_defect:
    st.error(f"**Defect.** Score {result.score:.2f}, above 0.5: this photo looks less like the good "
             f"{category} photos than the threshold allows.", icon=":material/cancel:")
else:
    st.success(f"**Good.** Score {result.score:.2f}, at most 0.5: nothing looks more unusual than in "
               f"the good {category} photos the threshold came from.", icon=":material/check_circle:")

score_col, distance_col, time_col = st.columns(3)
score_col.metric("Score", f"{result.score:.2f}", help="0 to 1; above 0.5 means defect. Not a probability: "
                 "distance / (distance + threshold).")
distance_col.metric("Distance / threshold", f"{result.distance:.3f} / {result.threshold:.3f}",
                    help="The distance of the most unusual spot to the nearest patch of a good photo.")
time_col.metric("Time", f"{elapsed_ms:.0f} ms", help="Scoring and drawing the heatmap, on this machine.")

photo_col, heatmap_col = st.columns(2)
photo_col.image(result.image.permute(1, 2, 0).numpy(), width="stretch",
                caption=f"{photo_name}, as the model sees it (256 × 256)")
heatmap_caption = "Heatmap: coloured where a spot looks unusual, darkest at the threshold"
if true_mask is not None:
    heatmap = with_outline(heatmap, true_mask)
    heatmap_caption += "; red line: the true defect (MVTec's mask)"
heatmap_col.image(heatmap, width="stretch", caption=heatmap_caption)

st.subheader("This photo among the good validation photos")
st.pyplot(score_chart(result, inspector.validation_scores(category)), width="stretch")

with st.expander("How to read this"):
    st.markdown(f"""
- **How it works:** a network pretrained on ImageNet describes every small patch of the photo. The
  model stores the patches of good {category} photos (its *memory bank*). A patch far from all
  stored patches looks like nothing a good product had: its distance is its anomaly score.
- **Score:** distance / (distance + threshold). It is exactly 0.5 at the threshold, so above 0.5
  means defect. It is not a probability: 0.7 does not mean "70% sure".
- **Heatmap:** a fixed scale for every photo of a category. Places below {SERVING['heatmap_low']:.0%} of the
  threshold stay uncoloured; at the threshold the colour is strongest. A good photo usually shows
  little or no colour.
- **Limits:** only the five MVTec categories, photographed like MVTec's (fixed camera, lighting
  and position). A photo of another product or from another camera usually scores high, because
  the model only knows what *normal* looks like in MVTec's photos. Small or low-contrast defects
  can be missed (grid is the weakest category).
""")
