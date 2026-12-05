# Visual quality inspection with neural networks

[![CI](https://github.com/Freddyx94/industrial-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Freddyx94/industrial-anomaly-detection/actions/workflows/ci.yml)

Can a model that has only seen photos of **good** products find the defective ones, and show
where the defect is? This project tests that on five product types of the MVTec AD dataset,
compares it with a model that has seen a few labelled defects, and serves the chosen model as a
web API and a demo app.

It is my first deep learning project. The methods are written by hand in PyTorch. Every number
below comes from a saved run in [`results/`](results/), and [FINDINGS.md](FINDINGS.md) explains
each of them.

## Result

- **Mostly, yes.** PatchCore, a pretrained network plus a memory of normal image patches (no
  training), ranks defective photos above good ones with a mean image AUROC of **0.893**, and its
  heatmaps find the defect pixels (pixel AUROC **0.980**, PRO **0.923**).
- **A few labelled defects do not beat it.** A ResNet-18 fine-tuned on 6 to 10 defect photos per
  category reaches 0.896 on the same photos, but it cannot show where the defect is (PRO of its
  Grad-CAM maps: 0.528). Its result also depends on which defects it was given: on screw it
  ranges from 0.705 to 0.876 over five random picks.
- **Ranking is easier than deciding.** With a threshold set on good photos only (aiming at 5% of
  good items rejected), PatchCore catches **72.2%** of the defects and rejects **14.3%** of the
  good items. On grid it catches only 20.0%.
- **No method wins everywhere.** A small autoencoder written from scratch is the best on grid
  (0.997), and the smaller ResNet-18 backbone beats WideResNet-50-2 on screw (0.958 against 0.888).

![Heatmaps of the served model on 15 MVTec AD test photos](docs/images/heatmap_examples.png)

*The served model (PatchCore, WideResNet-50-2) on MVTec AD test photos. They were picked by a
fixed rule, not by hand: per category, the good photo with the median score, the defect with the
median score and the defect with the lowest score (bottom row: mostly misses). Blue marks what
looks unusual; the red line is the true defect. Photos: MVTec AD, CC BY-NC-SA 4.0.*

## Results

**All four methods on the same test photos.** The classifier needs labelled defects for training.
They come from the test set: 2 per defect type, picked 5 times with different seeds. Every
method is scored on the remaining photos of each pick (170 good, 324 defective).

| method | trained on | image AUROC | pixel AUROC | PRO | defects caught | good items rejected | ms per photo |
|---|---|---|---|---|---|---|---|
| autoencoder, from scratch | good photos | 0.803 | 0.905 | 0.778 | 49.2% | 9.9% | 3.8–5.3 |
| PatchCore, ResNet-18 | good photos | 0.860 | 0.973 | 0.913 | 56.5% | 11.3% | 11–14 |
| **PatchCore, WideResNet-50-2 (served)** | good photos | **0.893** | **0.980** | **0.923** | **72.2%** | **14.3%** | 37–47 |
| ResNet-18 classifier, fine-tuned | good + 6–10 defect photos | 0.896 | 0.816 ¹ | 0.528 ¹ | 76.4% | 29.2% | 4.2–4.3 |

- **Image AUROC:** does the model score defective photos above good ones? 1.0 is perfect, 0.5 is
  chance. Mean over the 5 categories and the 5 picks.
- **Pixel AUROC and PRO:** does the heatmap mark the defect pixels? PRO gives small and large
  defects the same weight. Measured on the first pick. ¹ Grad-CAM maps of the classifier.
- **Caught / rejected:** at a threshold per category, the 95th percentile of the scores of good
  validation photos (never the test photos). Mean of the 5 picks.
- **Time:** one photo at a time on an Apple GPU (MacBook Air M5).

**Image AUROC per category** (same photos, mean of the 5 picks):

| category | kind | autoencoder | PatchCore ResNet-18 | PatchCore WideResNet-50-2 | classifier |
|---|---|---|---|---|---|
| bottle | object | 0.929 | 1.000 | 1.000 | 1.000 |
| screw | object | 0.850 | 0.958 | 0.888 | 0.824 |
| transistor | object | 0.612 | 0.899 | 0.919 | 0.904 |
| carpet | texture | 0.625 | 0.795 | 0.920 | 0.955 |
| grid | texture | 0.997 | 0.650 | 0.737 | 0.798 |
| **mean** | | **0.803** | **0.860** | **0.893** | **0.896** |

**The served model per category.** Decisions at its threshold (as above), and its speed in the
API:

| category | defects caught | good items rejected | ms per photo, Apple GPU ² | ms per photo, CPU in Docker ³ |
|---|---|---|---|---|
| bottle | 100.0% | 20.0% | 39 | 307 |
| screw | 68.4% | 17.1% | 50 | 382 |
| transistor | 85.0% | 11.7% | 39 | 326 |
| carpet | 87.6% | 17.9% | 46 | 369 |
| grid | 20.0% | 4.8% | 44 | 361 |

² Scoring only (median). ³ Scoring and heatmap (median); a container on a Mac cannot use the
Apple GPU. In Docker on the CPU, the served model gives the same scores as the notebooks (largest
difference 6.0e-6 over 666 photos) and the same decision on every test photo.

## Where it fails, and why

- **Grid, and the image edge.** On every good validation photo of carpet and grid, PatchCore's
  highest value lies at the image edge (the outer 16 px). So the threshold sits high, and a
  defect in the middle has to beat it. Two fixes were tried and judged on validation photos only;
  neither passed the rule fixed in advance.
- **Small marks.** The defects every method misses most are small: grid glue spots, screw tips,
  tiny metal specks in carpet (bottom row of the figure).
- **Thresholds do not travel.** On the validation photos, the 95th percentile rejects 1 or 2 good
  photos per category, as intended. On the good test photos, the served model rejects 4.8% to
  20.0%. For carpet and transistor, MVTec's good test photos differ slightly from its training
  photos; for bottle and screw, the runs do not show why. A factory would have to check its
  threshold on recent good items and set it again when the share of rejected items drifts.
- **A shortcut in the data.** MVTec's good test screws and grids are darker than all other
  photos. Brightness alone, with no model, ranks the screw test photos perfectly (image AUROC
  1.000). The autoencoder profits from this (screw: 0.849, or 0.721 with the brightness
  levelled); PatchCore hardly reacts (at most 0.015).
- **Heatmaps of a classifier can mislead.** On screw, Grad-CAM shows nothing useful (pixel AUROC
  0.519, against 0.487 for an untrained network). The classifier finds screw defects through
  missing "good" evidence, which Grad-CAM does not show. Yet erasing the screw from the photo
  drops the classifier's image AUROC from 0.824 to 0.577, so it does look at the screw.

The limits of the served model are in the [model card](MODEL_CARD.md).

## What is in the repository

![The Streamlit demo on a carpet photo with a colour defect](docs/images/demo.png)

*The demo ([`app/demo.py`](app/demo.py)) on `carpet/test/color/000.png`: the verdict, the score,
and the heatmap with the true defect outlined in red. Photo: MVTec AD, CC BY-NC-SA 4.0.*

| part | what it does |
|---|---|
| [`src/inspection/`](src/inspection/) | the methods, by hand: autoencoder, PatchCore (patch features, greedy coreset, nearest neighbours), fine-tuned classifier, Grad-CAM, metrics (image AUROC, pixel AUROC, PRO), thresholds, and `predict.py` for serving |
| [`notebooks/`](notebooks/) | one notebook per stage, each runs top to bottom (stages below) |
| [`api/`](api/) | FastAPI service: `GET /health`, `GET /categories`, `POST /inspect` (photo + category → score, decision, heatmap) |
| [`app/demo.py`](app/demo.py) | Streamlit demo: pick or upload a photo, see the verdict and the heatmap |
| [`postman/`](postman/) | Postman collection with tests for every endpoint, run with Newman in CI |
| [`Dockerfile`](Dockerfile), [`compose.yaml`](compose.yaml) | API and demo in containers (CPU-only PyTorch, non-root user, health check) |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | pytest, Postman tests and the Docker image on every push, with a stand-in model (no dataset needed) |
| [`tests/`](tests/) | pytest: metrics against hand-calculated examples, models on tiny generated images, API, demo |
| [`scripts/`](scripts/) | checks that need the real dataset, e.g. our metrics against MVTec's official evaluation script |
| [`results/`](results/) | every result table as CSV |

**How it was built, stage by stage:**

| stage | what | notebook |
|---|---|---|
| 0 | check the data, choose the 5 categories | [00_data](notebooks/00_data.ipynb) |
| 1 | neural network basics on Fashion-MNIST: training loop, overfitting, CNN, augmentation | [01_fundamentals](notebooks/01_fundamentals.ipynb) |
| 2 | convolutional autoencoder, the baseline | [02_autoencoder](notebooks/02_autoencoder.ipynb) |
| 3a | PatchCore with two pretrained backbones, ablation, check against the anomalib library | [03_patchcore](notebooks/03_patchcore.ipynb) |
| 3b | fine-tuned classifier with a few labelled defects | [04_classifier](notebooks/04_classifier.ipynb) |
| 4 | Grad-CAM, decision thresholds | [05_explain_and_thresholds](notebooks/05_explain_and_thresholds.ipynb) |
| 5 | serving: API, demo, Postman, Docker, CI | `api/`, `app/`, `postman/` |

**Evaluation rules:**
- MVTec's official train/test split. The test set is never used for training, tuning or
  thresholds, except for the labelled defects of stage 3b, which are kept out of every comparison.
- All settings are fixed in [`config.yaml`](config.yaml) before the results they affect.
- The metric code matches MVTec's official evaluation script to about the third decimal.
- Every run is logged to MLflow.

## Run it

### Without the dataset: tests and a demo with a stand-in model

Python 3.11. On Linux without an NVIDIA GPU, install the CPU-only PyTorch first, as CI does
([ci.yml](.github/workflows/ci.yml)).

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m pytest
```

The demo with a stand-in model (random weights, a made-up category "widget"). The app works;
the scores mean nothing:

```
.venv/bin/python -m inspection.stand_in /tmp/stand_in widget
INSPECTION_SERVING_DIR=/tmp/stand_in INSPECTION_RANDOM_WEIGHTS=1 .venv/bin/streamlit run app/demo.py
```

### With the dataset: the real models

The trained models are not in this repository, because they are built from MVTec AD (see
"Licence and credits"). To build them:

1. Download MVTec AD from [mvtec.com](https://www.mvtec.com/company/research/datasets/mvtec-ad)
   (non-commercial use only) and unpack it to `data/mvtec_ad/`.
2. Run [`notebooks/03_patchcore.ipynb`](notebooks/03_patchcore.ipynb). It builds the memory banks;
   the ImageNet weights are downloaded by torchvision on first use.
3. Write one model file per category, with the Stage 4 thresholds from `results/`:
   `.venv/bin/python scripts/export_serving_models.py`
4. Start the API and the demo, with Docker:
   ```
   docker compose up --build -d
   ```
   or without Docker:
   ```
   .venv/bin/uvicorn api.main:app --port 8000
   .venv/bin/streamlit run app/demo.py
   ```
   The API documentation is at http://localhost:8000/docs, the demo at http://localhost:8501.
5. Inspect a photo:
   ```
   curl -F category=bottle -F file=@photo.png http://127.0.0.1:8000/inspect
   ```
   The answer holds `score` (0 to 1; above 0.5 means defect), `decision`, `distance`,
   `threshold`, `heatmap_png_base64` and `inference_ms`.

Checks with the real models: `scripts/run_postman_tests.sh` (Postman collection against the
API), `scripts/check_docker.sh` (the same against the container), `scripts/check_serving.py` and
`scripts/check_docker_scores.py` (served scores against the saved results).

## Licence and credits

- **Code:** MIT licence ([LICENSE](LICENSE)). This covers the code in this repository: `src/`,
  `api/`, `app/`, `scripts/`, `tests/`, the notebooks' code, and the Docker, CI and Postman
  files.
- **Content made from MVTec AD:** the figures in `docs/images/` and the notebook outputs that show
  MVTec AD photos stay under the dataset's licence,
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only,
  under the same licence, with the credit below. The MIT licence does not cover them. This
  project is non-commercial. It contains no dataset files and no trained models.
- **MVTec AD:** Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger, "MVTec AD — A
  Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019; and Paul
  Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger, Carsten Steger, "The MVTec Anomaly
  Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection",
  IJCV 2021.
- **Methods:** PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection",
  CVPR 2022) and Grad-CAM (Selvaraju et al., ICCV 2017), both reimplemented here. Pretrained
  ImageNet weights from torchvision. Stage 1 uses Fashion-MNIST (Xiao, Rasul and Vollgraf,
  Zalando Research, 2017; MIT licence).
