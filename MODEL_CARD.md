# Model card: PatchCore defect detector (WideResNet-50-2)

The model served by the API (`api/`) and the demo (`app/`). Version 0.1.0, December 2026. Every
number comes from a file in [`results/`](results/); [FINDINGS.md](FINDINGS.md) explains them.

## What it is

- **Task:** given a photo and its product category, say how unusual the photo looks compared with
  photos of good products, decide "good" or "defect", and show where it looks unusual.
- **Method:** PatchCore (Roth et al., CVPR 2022), reimplemented in `src/inspection/patchcore.py`.
  A WideResNet-50-2 with ImageNet weights (torchvision, not fine-tuned) describes every 8 × 8
  pixel patch of the photo with features of `layer2` and `layer3`. The model stores 10% of the
  patches of good training photos (its *memory bank*, chosen by greedy coreset selection). A
  patch's anomaly value is its distance to the nearest stored patch; the photo's distance is the
  highest value of the blurred map.
- **Output:** `distance`, the category's `threshold`, `score` = distance / (distance + threshold),
  which is 0.5 exactly at the threshold, and `decision` = defect if the score is above 0.5. The
  score is not a probability. The heatmap uses a fixed scale per category: uncoloured below 0.8
  of the threshold, strongest at the threshold.
- **One model file per category**, 118 to 181 MB (the memory bank, its settings and the threshold).
  Photos are resized to 256 × 256 (after a centre square crop for non-square photos).

## Intended use

- Learning and demonstration: show what a model trained only on good photos can and cannot find.
- Photos of the five MVTec AD categories it was built for (**bottle, screw, transistor, carpet,
  grid**), taken like MVTec's: the same kind of camera, lighting, background and position, one
  item per photo.
- A person looks at the score and the heatmap and makes the decision.

## Not intended for

- **Commercial use.** The model is built from MVTec AD, licensed CC BY-NC-SA 4.0 (non-commercial).
- **Other products, or the same products photographed differently.** The model knows only what
  *normal* looks like in MVTec's photos. Anything else, such as another camera, light, angle or
  background, is unusual to it and will tend to score high.
- **Decisions without a person**, especially where a missed defect is costly: at its threshold it
  misses 27.8% of the defects on average (100% − 72.2%, below).
- Telling the defect type or measuring its size: the model only says how unusual a place looks.

## Data

- **Memory bank:** good training photos of MVTec AD (`train/good`), a fixed 90% of them:
  bottle 188, screw 288, transistor 192, carpet 252, grid 238. No defect photo was used.
- **Threshold:** the 95th percentile of the scores of the other 10% (good validation photos:
  bottle 21, screw 32, transistor 21, carpet 28, grid 26). The aim: about 5% of good items
  rejected. Values: bottle 1.427, screw 1.694, transistor 2.392, carpet 2.130, grid 2.683.
- **Evaluation:** MVTec AD's test photos (538 in total: 170 good, 368 defective), never used to
  build or tune the model.

## Results

**Ranking and localisation** on all test photos (Stage 3a):

| category | test photos | image AUROC | pixel AUROC | PRO |
|---|---|---|---|---|
| bottle | 83 | 1.000 | 0.987 | 0.946 |
| screw | 160 | 0.889 | 0.987 | 0.928 |
| transistor | 100 | 0.921 | 0.972 | 0.934 |
| carpet | 117 | 0.917 | 0.988 | 0.928 |
| grid | 78 | 0.745 | 0.962 | 0.840 |
| **mean** | | **0.894** | **0.979** | **0.915** |

**Decisions at the threshold** (Stage 4; test photos without the 44 used to train the comparison
classifier, mean of 5 picks):

| category | defects caught | good items rejected (aim: about 5%) |
|---|---|---|
| bottle | 100.0% | 20.0% |
| screw | 68.4% | 17.1% |
| transistor | 85.0% | 11.7% |
| carpet | 87.6% | 17.9% |
| grid | 20.0% | 4.8% |
| **mean** | **72.2%** | **14.3%** |

**Speed** (Stage 5, one photo at a time, median per category): 39 to 50 ms for scoring on an
Apple GPU (MacBook Air M5); 307 to 382 ms for scoring and heatmap on the CPU in Docker.

## Known limitations

- **Grid:** only 20.0% of the defects are caught at the threshold. On good grid and carpet photos
  the highest value lies at the image edge, so the threshold is high, and a defect in the middle
  of the photo must beat it.
- **More good items rejected than intended** on bottle (20.0%), carpet (17.9%) and screw (17.1%).
  The threshold was set on validation photos, and the good test photos score higher. A
  threshold has to be checked on recent good items and set again when this share drifts.
- **Small marks are missed most:** grid glue spots, the tips of screws, tiny metal specks in
  carpet.
- **Whole-object defects:** each patch can look normal although the object as a whole is wrong.
  Transistor `misplaced` still reaches an image AUROC of 0.918, but the worst transistor miss is
  a misplaced part.
- **Borderline photos can flip.** A photo whose distance is (almost) equal to the threshold can
  get a different decision on another machine: in Docker on a CPU, one validation photo exactly
  on the threshold changed from "good" to "defect", through a difference in the 7th digit.
  A score near 0.50 means "borderline".
- Only 5 of MVTec AD's 15 categories have a model.

## Licence and credit

Built from MVTec AD (Bergmann et al., CVPR 2019 and IJCV 2021), CC BY-NC-SA 4.0. The model files
are not published. To build them, see "Run it" in the [README](README.md).
