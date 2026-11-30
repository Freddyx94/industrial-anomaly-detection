# Findings

Every number here comes from a file in `results/`. Dataset: MVTec AD (Bergmann et al.,
"A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019),
licence CC BY-NC-SA 4.0.

## Stage 0: the data

Source: `notebooks/00_data.ipynb` (run on 2026-11-23). Result files: `results/stage0_counts.csv`,
`stage0_image_sizes.csv`, `stage0_defect_types.csv`, `stage0_defect_sizes.csv`,
`stage0_defect_size_summary.csv`.

### The dataset is complete

- **5,354 images** in 15 categories (10 objects, 5 textures), the same as MVTec's published
  total: 3,629 good training images, 467 good test images, 1,258 defective test images.
- Every defective image has a mask, and every mask has an image. The training folders contain only
  good images. Masks have the same size as their images and contain only the values 0 and 255.
- 73 defect types in total. Toothbrush has 1 type, cable has 8.

| category | kind | train (good) | test good | test defect | defect types | defect share of test | size (px) | colour | median defect area % | defects < 64 px | cut by a 224 crop (part) | (fully) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bottle | object | 209 | 20 | 63 | 3 | 0.76 | 900×900 | RGB | 5.72 | 0 | 4 | 0 |
| cable | object | 224 | 58 | 92 | 8 | 0.61 | 1024×1024 | RGB | 3.68 | 0 | 1 | 0 |
| capsule | object | 219 | 23 | 109 | 5 | 0.83 | 1000×1000 | RGB | 0.43 | 5 | 3 | 0 |
| hazelnut | object | 391 | 40 | 70 | 4 | 0.64 | 1024×1024 | RGB | 1.62 | 0 | 0 | 0 |
| metal_nut | object | 220 | 22 | 93 | 4 | 0.81 | 700×700 | RGB | 3.67 | 0 | 35 | 0 |
| pill | object | 267 | 26 | 141 | 7 | 0.84 | 800×800 | RGB | 1.03 | 7 | 5 | 0 |
| screw | object | 320 | 41 | 119 | 5 | 0.74 | 1024×1024 | L | 0.29 | 0 | 12 | 0 |
| toothbrush | object | 60 | 12 | 30 | 1 | 0.71 | 1024×1024 | RGB | 1.08 | 0 | 5 | 0 |
| transistor | object | 213 | 60 | 40 | 4 | 0.40 | 1024×1024 | RGB | 2.03 | 0 | 9 | 0 |
| zipper | object | 240 | 32 | 119 | 7 | 0.79 | 1024×1024 | L | 2.35 | 0 | 40 | 0 |
| carpet | texture | 280 | 28 | 89 | 5 | 0.76 | 1024×1024 | RGB | 1.48 | 0 | 11 | 0 |
| grid | texture | 264 | 21 | 57 | 5 | 0.73 | 1024×1024 | L | 0.60 | 0 | 22 | 1 |
| leather | texture | 245 | 32 | 92 | 5 | 0.74 | 1024×1024 | RGB | 0.46 | 1 | 8 | 0 |
| tile | texture | 230 | 33 | 84 | 5 | 0.72 | 840×840 | RGB | 7.93 | 0 | 51 | 0 |
| wood | texture | 247 | 19 | 60 | 5 | 0.76 | 1024×1024 | RGB | 2.90 | 0 | 26 | 0 |

"Colour" L means grayscale. "Defects < 64 px" counts defects that cover fewer than 64 pixels
(an 8 × 8 square) of the 256 × 256 model input. "Cut by a 224 crop" counts defects that a
224 × 224 centre crop of that input would cut partly or fully; we decided not to crop (below).

### What the data tells us

1. **Image format.** All images are square, 700 to 1024 px per side. Screw, zipper and grid are
   grayscale; they must be copied into 3 channels for pretrained networks.
2. **Defects are small.** The median defect covers 1.54% of the image. The smallest one
   (capsule/test/crack/021.png) covers 0.037%, about 24 pixels of the 256 × 256 model input. 13
   of 1,258 defects cover fewer than 64 pixels (pill `color` 7, capsule `crack` 4, capsule `poke`
   1, leather `color` 1). Screw has the smallest median (0.29%), tile the largest (7.93%).
3. **Some defects are logical, not local.** metal_nut `flip` (23 images, 47.8–48.7% of the image),
   transistor `misplaced` (10 images, 37.7–49.3%) and pill `pill_type` (9 images, 40.5–41.0%)
   have masks that cover the whole object. Each small part looks normal; only the object as a
   whole is wrong. We expect patch-based methods to have more trouble with these.
4. **A centre crop would remove defect pixels.** Keeping only the centre 224 × 224 of the
   256 × 256 image (as the PatchCore paper does) drops a 6.25% band on each edge. 232 of 1,258
   defects lie partly in that band, 7 would lose more than half their area, and 1
   (grid/test/glue/008.png) would be removed completely. Most affected: tile 51, zipper 40,
   metal_nut 35, wood 26, grid 22.
5. **Test sets are mostly defective** (defect share 0.40 for transistor to 0.84 for pill), the
   opposite of a real production line. Image AUROC does not depend on this ratio; thresholds
   (Stage 4) will be set on good training images only.

### Decisions (2026-11-23)

- **Starting categories: bottle, screw, transistor, carpet, grid** (3 objects, 2 textures).
  - bottle: easy object, the largest median defect among objects (5.72%).
  - screw: hard object, the smallest median defect of all categories (0.29%), grayscale.
  - transistor: `misplaced` defects cover the whole object (finding 3); the only test set where
    good images outnumber defective ones (defect share 0.40).
  - carpet: irregular colour texture (median defect 1.48%).
  - grid: regular grayscale texture; 22 defects lie partly in the border a crop would remove.
- **Preprocessing: resize to 256 × 256, no centre crop** (finding 4). Every labelled defect stays
  visible to the model and every mask pixel counts in the pixel metrics. The cost is about 30%
  more compute than 224 × 224 (256² / 224² ≈ 1.31), and our numbers cannot be compared
  one-to-one with papers that crop. Set in `config.yaml` (`image.crop: null`).

## Stage 1: neural network fundamentals (Fashion-MNIST)

Source: `notebooks/01_fundamentals.ipynb` (run on 2026-11-26). A learning stage on Fashion-MNIST
(Xiao, Rasul and Vollgraf, Zalando Research, 2017; MIT licence), not on MVTec AD. Result files:
`results/stage1_fashion_split.csv`, `stage1_fc_history.csv`, `stage1_fc_confusion.csv`,
`stage1_regularisation.csv`, `stage1_fc_full_data.csv`, `stage1_fc_vs_cnn.csv`,
`stage1_per_class_accuracy.csv`, `stage1_augmentation.csv`, `stage1_augmentation_robustness.csv`,
`stage1_augmentation_full_data.csv`, `stage1_test.csv`.

### Setup

- The 60,000 training images were split once, with a fixed seed, into 50,000 for training and
  10,000 for validation (957 to 1,061 per class). Every choice was made on the validation set.
  The 10,000 official test images (1,000 per class) were used once, at the end.
- Device: Apple GPU (`mps`). Every run is repeatable: rerunning the notebook gives the same
  accuracies and losses; only the training times change a little.

### Final results

| model | weights | validation accuracy | test accuracy | validation loss | test loss |
|---|---|---|---|---|---|
| fully connected (dropout 0.3, weight decay 0.1, early stopping) | 269,322 | 89.24% | 88.62% | 0.298 | 0.321 |
| small CNN (same settings) | 50,186 | 92.69% | 92.25% | 0.208 | 0.219 |

Both models score a little lower on the test set, as expected after choosing them on
validation. The CNN's lead holds: 3.6 points on test, 3.5 on validation.

### What we found

1. **Overfitting makes a model overconfident before it makes it less accurate.** Trained on
   1,000 images for 100 epochs, the fully connected network reached 100% training accuracy and
   81.2% validation accuracy. Its validation loss was lowest at epoch 13 (0.551) and doubled to
   1.079 by epoch 100.
2. **The fixes cured overconfidence, not accuracy.** Over 3 seeds, the validation loss was
   1.027–1.105 without regularisation, 0.547–0.551 with early stopping, and 0.525–0.530 with
   early stopping + dropout 0.5 + weight decay 1.0. Validation accuracy stayed between 80.2% and
   81.4% in all 9 runs. Early stopping did most of the work.
3. **Too much regularisation underfits, and the right amount depends on the data size.** Weight
   decay 10 on 1,000 images: 92.0% training and 78.8% validation accuracy. On 50,000 images,
   dropout 0.5 + weight decay 1.0 (the best setting on 1,000) gave 86.7%; the lighter dropout 0.3
   + weight decay 0.1 gave 89.24% and the lowest validation loss (0.298).
4. **The CNN beats the fully connected network with about 5 times fewer weights:** 92.69%
   against 89.24% validation accuracy. It is better in every class; the largest gains are shirt
   (67.7% → 77.8%), coat (85.9% → 91.5%) and pullover (81.1% → 86.3%). Shirt remains the hardest
   class. The price is compute: about 3.0 s per epoch against 0.7 s.
5. **Data augmentation buys robustness, not accuracy, on tidy data.** On 1,000 images (small
   CNN, 3 seeds), validation accuracy was 83.5–84.2% without augmentation, 82.9–83.5% with a
   left-right flip, 82.8–83.4% with flip + rotation up to 10°, and 69.3–71.3% with upside-down
   flips + rotation up to 180°. On all 50,000 images: 92.69% without and 91.51% with flip +
   rotation. But on mirrored validation images, the CNN without augmentation fell to 59.5%
   (1,000 images) and 69.6% (50,000 images), while the augmented ones kept 83.1% and 91.7%.
   Fashion-MNIST photos are all centred and upright, with almost every shoe pointing left, so
   that robustness was never needed. Filling the corners of rotated images with the wrong colour
   made no measurable difference to classification (82.8–83.4%).

### What this means for MVTec AD

- **Early stopping needs a validation set.** The autoencoder in Stage 2 will need one, made
  only from good training images, never from the test set. How to split it is part of the
  evaluation design, so we agree on it at the start of Stage 2.
- **A difference smaller than the spread between seeds is not a finding.** Compare methods over
  several seeds where training is random.
- **Augment only with variation the good training images already show.** A mirrored good
  metal nut has the shape of the `flip` defect, and a rotated good transistor looks like the
  `misplaced` defect: augmenting them would teach the model that these defects are normal.
  Screws already lie at every angle, so rotating them adds nothing new. Rotation by angles other
  than multiples of 90° uncovers corners, which no good image has.
- **Padding and empty corners create edges that are not in the image.** Both matter for
  defects near the border: 232 of the 1,258 MVTec defects lie at least partly in the outer 6.25%
  band of the image (Stage 0).

## Stage 2: baseline anomaly detector, a convolutional autoencoder

Source: `notebooks/02_autoencoder.ipynb` (run on 2026-11-27). Result files: `results/stage2_split.csv`,
`stage2_mask_check.csv`, `stage2_metric_baselines.csv`, `stage2_autoencoder_history.csv`,
`stage2_autoencoder_bottle.csv`, `stage2_autoencoder_bottle_by_type.csv`, `stage2_autoencoder.csv`,
`stage2_autoencoder_test_scores.csv`, `stage2_autoencoder_by_type.csv`,
`stage2_darkness_reference.csv`, `stage2_official_check.csv`.

### Setup

- **Validation split** (decided at the start of Stage 2): a fixed, seeded 10% of each category's
  good training images is held out for early stopping (and for thresholds in Stage 4). The test
  set is used only to measure.

  | category | train good | val good | test good | test defective |
  |---|---|---|---|---|
  | bottle | 188 | 21 | 20 | 63 |
  | screw | 288 | 32 | 41 | 119 |
  | transistor | 192 | 21 | 60 | 40 |
  | carpet | 252 | 28 | 28 | 89 |
  | grid | 238 | 26 | 21 | 57 |
  | total | 1,158 | 128 | 170 | 368 |

- **Images and masks at 256 × 256.** Masks are shrunk by area averaging; a pixel is defect if at
  least half of its area was defect. No mask became empty, the smallest defect still covers 65
  pixels (screw), and the median defect area changes by 0.3% to 1.3% per category (extremes
  −2.1% and +6.4%).
- **Model:** a convolutional autoencoder written from scratch. Encoder: 5 strided convolutions
  (256 → 8 px), then a bottleneck of 8 × 8 × 32 numbers (1% of the input). Decoder: 5
  transposed convolutions, sigmoid output. Loss: mean squared error. Adam, learning rate 0.001,
  batch 16, at most 400 epochs, early stopping after 30 epochs without improvement on the
  validation loss. One model per category, one seed.
- **Anomaly map:** squared error between photo and rebuild, averaged over the colour channels,
  blurred with a Gaussian (σ = 4 px). **Image score:** the highest value of the map.
- All settings are in `config.yaml` and were fixed before any test result was seen.

### Results

| category | image AUROC | pixel AUROC | PRO | random image AUROC | epochs (best) | training time |
|---|---|---|---|---|---|---|
| bottle | 0.926 | 0.889 | 0.737 | 0.544 | 400 (391) | 588 s |
| screw | 0.849 | 0.981 | 0.926 | 0.531 | 223 (193) | 524 s |
| transistor | 0.612 | 0.785 | 0.648 | 0.533 | 230 (200) | 370 s |
| carpet | 0.620 | 0.872 | 0.600 | 0.455 | 133 (103) | 284 s |
| grid | 0.997 | 0.991 | 0.978 | 0.567 | 244 (214) | 495 s |
| **mean** | **0.801** | **0.904** | **0.778** | 0.526 | | 2,260 s in total |

- Random maps score a pixel AUROC of 0.499–0.502 and a PRO of 0.148–0.154. For PRO, "no better
  than random" means about 0.15, not 0.5.
- Random image AUROC ranges from 0.455 to 0.567: with 78 to 160 test images per category, chance
  alone moves image AUROC by a few hundredths.
- Inference (one image at a time on the Apple GPU: rebuild, map and score): 3.8 to 5.3 ms per
  image in the saved run. The time changes from run to run; the same bottle model took 3.9 ms in
  section 3 and 5.3 ms in section 4 of the same run.

**Model-free reference.** The darkness of each pixel (1 − brightness, blurred with the same
σ = 4), with no model and no training. This reference was added after we looked at the screw
heatmaps. No setting was changed because of it.

| category | image AUROC | pixel AUROC | PRO |
|---|---|---|---|
| bottle | 0.411 | 0.717 | 0.169 |
| screw | 0.242 | 0.904 | 0.682 |
| transistor | 0.358 | 0.597 | 0.206 |
| carpet | 0.722 | 0.695 | 0.517 |
| grid | 0.280 | 0.679 | 0.403 |

### What we found

1. **The category decides more than anything else.** Grid, a regular texture, is almost
   perfect (image AUROC 0.997, PRO 0.978). Transistor (0.612) and carpet (0.620) are not far
   above random. The mean (0.801) hides this, so every category is reported.
2. **Squared error sees brightness differences.** On bottle, small bright splinters are found
   (broken_small: image AUROC 0.991 against the good images, 21 of 22 images above every good
   image). Large breaks are mostly found too (broken_large: 0.972, 17 of 20). Dark dirt on the
   dark bottle bottom is not (contamination: 0.814, 10 of 21).
3. **Worst defect types:** carpet metal_contamination (0.435), transistor damaged_case (0.467)
   and carpet color (0.523). Not one damaged_case or color image scores above every good image.
   All five grid types reach 0.987 to 1.000.
4. **Defect size is not the main reason for misses.** Screw defects are the smallest (median 165
   to 345 px of 65,536) and reach 0.754 to 0.923. Carpet color, cut and hole defects (median
   1,037 to 2,854 px) reach only 0.523 to 0.786. A likely reason is how well the good images can
   be rebuilt: carpet's best validation loss (0.00384) is 10 times bottle's (0.00038), so even
   good carpets have noisy maps (screw 0.00030, transistor 0.00082, grid 0.00093).
5. **It cannot see what is missing.** transistor misplaced has the largest defects (median 26,582
   px) and reaches only 0.717. The worst miss is a missing transistor, with an image score of 0.0069.
   That is lower than every good transistor (0.0150 to 0.0704): an empty board is rebuilt as an
   empty board.
6. **The pixel metrics of screw are easier than they look.** The darkness reference alone
   reaches a pixel AUROC of 0.904 and a PRO of 0.682 on screw. The screw is dark on a bright
   background and every defect lies on it, so marking the whole screw also marks the defects.
   On carpet the darkness reference ranks images better than the autoencoder (image AUROC 0.722
   vs 0.620). In the other four categories its image AUROC is below random (0.242 to 0.411).
7. **Training.** Early stopping ended four of the five trainings. Bottle reached the 400-epoch
   limit with its best epoch at 391. Carpet overfits after epoch 103: its training loss keeps
   falling (0.00278 → 0.00228 at epoch 133) while the validation loss rises (0.00384 → 0.00406).

### Our metric code against MVTec's official evaluation script

The official script (version 1.0, BSD licence, downloaded on 2026-11-27 from the MVTec AD website)
computes image AUROC and PRO up to FPR 0.3; it does not compute pixel AUROC. It is run outside
the notebook with `scripts/check_official_metrics.py` (setup steps at the top of that file). Its
two extra packages (`tifffile`, `tqdm`) sit in a separate folder under `data/`, not in the
project environment. The official script runs unchanged except for its file lookup:
macOS ignores upper and lower case in file names, so it found each map twice and stopped, and it
was told to look for `.tiff` only.

- **Same 256 × 256 maps and masks in both codes:** the largest difference is 2e-16 for image
  AUROC and 5e-11 for PRO. The PRO difference comes from rounding (the official script stores
  false positive rates as 32-bit numbers).
- **Maps scaled up to the original size (bilinear), against the original masks:** PRO changes by
  at most 0.0009 (carpet 0.6000 → 0.6009). Image AUROC is unchanged for bottle, transistor and
  grid, and slightly lower for screw (0.8487 → 0.8481) and carpet (0.6196 → 0.6188).
- Our 256 × 256 numbers therefore match the official protocol to about the third decimal. They
  still cannot be compared one-to-one with papers that crop to 224 × 224 (Stage 0).

### What this means for Stage 3

- **The baseline to beat**, per category: the table above.
- **Decision (2026-11-27): every Stage 3 results table also reports the darkness reference**,
  next to random. It shows where a method has learned little.
- **Where we expect pretrained features to help** (to be tested): irregular textures (carpet),
  colour defects and damaged_case, where pixel-by-pixel squared error is too weak. Missing or
  misplaced parts may stay hard for patch-based methods too (Stage 0, finding 3).
- **One run per category is one sample.** Differences of a few hundredths in image AUROC can be
  chance, so Stage 3 comparisons should look at categories and defect types, not only at the
  mean.

## Stage 3a: pretrained features, a PatchCore-style detector

Source: `notebooks/03_patchcore.ipynb` (last run on 2026-11-30) and `scripts/check_anomalib.py`
(run on 2026-11-30). Result files: `results/stage3_bottle_full_bank.csv`,
`stage3_bottle_coreset.csv`, `stage3_patchcore.csv`, `stage3_patchcore_test_scores.csv`,
`stage3_comparison.csv`, `stage3_patchcore_by_type.csv`, `stage3_patchcore_border.csv`,
`stage3_patchcore_mirror_validation.csv`, `stage3_patchcore_mirror_rings.csv`,
`stage3_patchcore_ablation.csv`, `stage3_patchcore_ablation_test_scores.csv`,
`stage3_patchcore_ablation_bootstrap.csv`, `stage3_patchcore_ablation_by_type.csv`,
`stage3_anomalib_agreement.csv`, `stage3_anomalib_metrics.csv`, `stage3_anomalib_scores.csv`,
`stage3_patchcore_zero_border_validation.csv`.

### Setup

- **Method:** PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection",
  CVPR 2022), written by hand in `src/inspection/patchcore.py`. Nothing is trained:
  1. A network pretrained on ImageNet (torchvision weights) describes every 8 × 8 pixel patch
     with the features of `layer2` and `layer3`. Each position is averaged with its 3 × 3
     neighbours, and `layer3` is enlarged to the 32 × 32 grid of `layer2`.
  2. The **memory bank** holds the patch features of the good training images (the 90% "train"
     subset; the validation images stay out for Stage 4). It is reduced to 10% by greedy
     farthest-point selection (the **coreset**; distances measured after a random projection to
     128 numbers).
  3. **Patch score:** the Euclidean distance to the nearest patch in the bank. **Anomaly map:** the
     patch scores enlarged to 256 × 256 (bilinear) and blurred with σ = 4 px. **Image score:** the
     highest value of the map, as in Stage 2.
- **Two backbones:** WideResNet-50-2 (1,536 numbers per patch, the paper's backbone) and ResNet-18
  (384 numbers per patch).
- All settings were fixed in `config.yaml` on 2026-11-27, from the paper, before any Stage 3
  result was seen. Unlike the paper, images are not cropped to 224 × 224 (Stage 0 decision).
- Every table below also reports the darkness reference and random scores (Stage 2 decision).

### Results

**Image AUROC** (test images):

| category | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder (Stage 2) | darkness | random |
|---|---|---|---|---|---|
| bottle | 1.000 | 1.000 | 0.926 | 0.411 | 0.544 |
| screw | 0.889 | 0.959 | 0.849 | 0.242 | 0.531 |
| transistor | 0.921 | 0.901 | 0.612 | 0.358 | 0.533 |
| carpet | 0.917 | 0.792 | 0.620 | 0.722 | 0.455 |
| grid | 0.745 | 0.658 | 0.997 | 0.280 | 0.567 |
| **mean** | **0.894** | **0.862** | **0.801** | 0.403 | 0.526 |

**PRO** (test images):

| category | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder (Stage 2) | darkness | random |
|---|---|---|---|---|---|
| bottle | 0.946 | 0.934 | 0.737 | 0.169 | 0.148 |
| screw | 0.928 | 0.966 | 0.926 | 0.682 | 0.153 |
| transistor | 0.934 | 0.907 | 0.648 | 0.206 | 0.150 |
| carpet | 0.928 | 0.907 | 0.600 | 0.517 | 0.150 |
| grid | 0.840 | 0.824 | 0.978 | 0.403 | 0.154 |
| **mean** | **0.915** | **0.908** | **0.778** | 0.395 | 0.151 |

**Pixel AUROC**, mean over the five categories: 0.979 (WideResNet-50-2), 0.973 (ResNet-18), 0.904
(autoencoder), 0.719 (darkness), 0.500 (random). Per category it is between 0.950 and 0.993 for
PatchCore; only grid is lower than with the autoencoder (0.962 and 0.950 against 0.991).

**Cost** (saved run, one image at a time on the Apple GPU):

- **Scoring:** 37 to 47 ms per image with WideResNet-50-2 (mean 41 ms) and 11 to 14 ms with
  ResNet-18 (mean 12 ms), against 3.8 to 5.3 ms for the autoencoder. The times change from run to
  run.
- **Memory bank:** 118 to 181 MB (WideResNet-50-2) and 30 to 45 MB (ResNet-18).
- **Building the bank:** 26 to 54 s per category (WideResNet-50-2) and 24 to 49 s (ResNet-18),
  most of it for choosing the coreset, against 284 to 588 s of autoencoder training.
- **The coreset loses nothing on bottle:** the full bank (192,512 patches, 1.18 GB, 247 ms per
  image) and the 10% coreset (19,251 patches, 0.12 GB, 36 ms) both reach image AUROC 1.000,
  pixel AUROC 0.987 and PRO 0.946 to 0.947 (the random 10% too). The highest good score rises a
  little with the coreset (1.48 against 1.42) and more with the random 10% (1.65).

### What we found

1. **PatchCore is the better method on average, with both backbones**, and its maps are better
   in every category except grid (on screw, the PRO of WideResNet-50-2 only matches the
   autoencoder: 0.928 against 0.926). The largest gains are where the autoencoder failed:
   transistor (image AUROC 0.612 → 0.921) and carpet (0.620 → 0.917), with PRO rising from about
   0.6 to above 0.9. As expected in Stage 2, colour defects and damaged cases now work: carpet
   color 0.523 → 0.961, transistor damaged_case 0.467 → 0.938, carpet metal_contamination
   0.435 → 0.786 (image AUROC of each type against the good images, WideResNet-50-2).
2. **Missing or misplaced parts went better than expected:** transistor misplaced reaches 0.918
   (autoencoder 0.717), although PatchCore does not know *where* in the image a patch lies.
   The worst transistor miss is still a misplaced part.
3. **Grid is the exception: the autoencoder wins clearly** (image AUROC 0.997 against 0.745 and
   0.658; PRO 0.978 against 0.840 and 0.824). All five grid types are PatchCore's hardest (0.694
   to 0.827 with WideResNet-50-2), while the autoencoder reaches 0.987 to 1.000 on them.
4. **The bigger backbone is not always better.** ResNet-18 wins on screw (0.959 against 0.889),
   WideResNet-50-2 on transistor, carpet and grid. ResNet-18 misses carpet's colour defects
   (0.633 against 0.961).
5. **Good images get their highest value at the image edge.** On the good validation images,
   the highest value lies in the outer 16 px (23% of the image) for 100% of carpet and grid
   images with both backbones, 71% to 76% for transistor, 69% (WideResNet-50-2) and 25%
   (ResNet-18) for screw, and 0% for bottle. This raises the bar every defect has to beat: on
   grid (WideResNet-50-2) the median validation score is 2.32, but its highest value away from
   the edge only 1.62. This is the most likely reason for the weak image AUROC on grid and carpet.
6. **Two fixes for the edge were tried, judged on validation images only, and neither passed.**
   Both were chosen after the test results above, so each had to pass a rule on good validation
   images before any test score: carpet and grid at most 50% edge peaks with both backbones, and
   no other category more than one image above the original.
   - **Mirror padding** (the photo extended by mirroring its own edge, 32 or 64 px): the extra
     distance of the outermost ring over the middle of the image is about halved (grid,
     WideResNet-50-2: 0.338 → 0.187 and 0.160), but carpet and grid keep 96% to 100% edge peaks.
     Not passed (2026-11-29).
   - **Border averaging as in anomalib** (missing neighbours counted as zeros, see finding 8):
     close, but not passed (2026-11-30). Carpet with WideResNet-50-2 falls to 1 of 28 edge peaks,
     carpet with ResNet-18 to 43%, grid with WideResNet-50-2 to 46%, but grid with ResNet-18 keeps
     65%. The objects lose their edge peaks almost completely (screw with WideResNet-50-2 22 → 0
     of 32, transistor 15 → 1 and 16 → 0 of 21), and good grid images score much lower (median
     2.32 → 1.38). The price: a defect at the image edge is damped too.
   - The test images were scored with neither, so the tables above stay the result. The edge
     effect comes from how the border is handled, in two places: the zero padding inside the
     network, and our 3 × 3 average at the border.
7. **Ablation** (WideResNet-50-2, one setting changed at a time, reported only, never used to
   change the settings; 95% intervals from a paired bootstrap over the test images, 1,000
   samples):
   - **The feature layers matter most, in opposite directions.** With `layer2` only, screw
     rises from 0.889 to 0.957 (difference +0.067, interval +0.018 to +0.123) and improves on all
     five defect types, while carpet falls from 0.917 to 0.750 (−0.167, interval −0.233 to
     −0.111) and gets worse on all five (color 0.961 → 0.684). `layer3` only does the opposite
     (screw 0.816, carpet 0.964) and gives coarser maps. Both layers together give the best mean
     PRO (0.915, against 0.901 and 0.849).
   - **How the coreset is chosen matters more than its size.** A random 10% lowers the mean image
     AUROC by 0.034 (interval −0.059 to −0.007), most on screw and grid. A 1% or 25% greedy
     coreset changes the mean by +0.011 and +0.007, with intervals that include 0. The 25% bank
     needs 2.5 times the memory (364 against 146 MB on average) and more than twice the time per
     image; the 1% bank (15 MB) about half the time, with worse maps on screw (PRO 0.887 against
     0.928) and grid (0.802 against 0.840).
   - **No setting changes the edge effect** on carpet and grid (100% edge peaks with every one).
   - 10 of the 30 intervals do not include 0. Grid's are the widest (78 test images): there,
     even a difference of 0.1 could be chance.

### Our PatchCore against the anomalib library

anomalib 2.7.1 runs in its own environment (`data/anomalib_venv/`, pinned in
`scripts/requirements-anomalib.txt`; `.venv` and `requirements.txt` unchanged), from
`scripts/check_anomalib.py`. Carpet, with exactly our images, training images and torchvision
WideResNet-50-2 on both sides. The rule was fixed before the run, after reading anomalib's source
for known differences (border averaging, nearest instead of bilinear enlarging of the map, its own
coreset, an optional reweighting of the image score).

- **The patch features are identical** (difference 0) away from the border, and everywhere once
  anomalib averages at the border as we do.
- **With every training patch in the bank**, all 119,808 patch distances of the 117 test images
  agree to within a relative difference of 4.0e-5 (rounding).
- **With each code's own 10% coreset**, the metrics differ by at most 0.006: image AUROC 0.923
  against our 0.917, pixel AUROC 0.988 against 0.988, PRO 0.931 against 0.928. Both rank the test
  images almost the same (Spearman correlation 0.996). All three parts of the rule passed.
- **With anomalib's own border averaging**, carpet reaches image AUROC 0.987 (PRO 0.946), and only
  1 of 28 good validation images peaks at the edge. This led to the second edge fix in finding 6.
  Seen on test images after our results, so it changes nothing in our result.
- anomalib needed 492 and 551 s to choose its coresets, ours 38 s.

### What this means for Stage 3b and Stage 4

- **The unsupervised result to compare with:** PatchCore with WideResNet-50-2, as in the tables
  above. Stage 3b uses part of the test set for training, so the comparison must use exactly the
  remaining images; the per-image scores are saved (`results/stage3_patchcore_test_scores.csv`),
  so PatchCore does not have to be run again.
- **Where a few labelled defects could help most:** grid (all types), screw's small defects with
  WideResNet-50-2, and carpet metal_contamination: the weakest spots of PatchCore.
- **Thresholds (Stage 4):** on carpet and grid, the highest values of good validation images lie
  at the image edge, so thresholds chosen on them will be set by the edge. A defect in the middle
  of the image has to beat that.
- **For new categories** (if all 15 are added at the end), the border handling should be fixed on
  validation images before any test result: sections 5 and 8 of notebook 03 show it matters.
