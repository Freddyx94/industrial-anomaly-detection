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
- **Later check (Stage 3b):** part of the screw and grid results comes from the photos, not from
  the defects. MVTec's good test screws and grids are darker than the other photos, and the
  autoencoder scores darker photos lower. With every test image scaled to the training
  brightness, screw falls from 0.849 to 0.721 and grid from 0.997 to 0.964, while carpet rises
  from 0.620 to 0.671. See "The brightness of MVTec's test photos" in Stage 3b.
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
   0.658; PRO 0.978 against 0.840 and 0.824). Stage 3b found that the autoencoder's 0.997 is a
   little flattered by darker good test photos: 0.964 with the brightness levelled, still far
   ahead. All five grid types are PatchCore's hardest (0.694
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

## Stage 3b: a few labelled defects, a fine-tuned classifier

Source: `notebooks/04_classifier.ipynb` (last run on 2026-12-01). Result files:
`results/stage3b_split.csv`, `stage3b_classifier.csv`, `stage3b_classifier_scores.csv`,
`stage3b_summary.csv`, `stage3b_bootstrap.csv`, `stage3b_classifier_by_type.csv`,
`stage3b_shortcut_check.csv`, `stage3b_patchcore_folder_check.csv`, `stage3b_brightness.csv`,
`stage3b_brightness_levelled.csv`, `stage3b_frozen.csv`, `stage3b_frozen_scores.csv`,
`stage3b_frozen_summary.csv`, `stage3b_frozen_bootstrap.csv`, `stage3b_frozen_by_type.csv`,
`stage3b_frozen_shortcut_check.csv`, `stage3b_training.csv`, `stage3b_errors_summary.csv`,
`stage3b_errors_by_defect.csv`, `stage3b_errors_by_size.csv`, `stage3b_errors_by_contrast.csv`.

### Setup

All settings were agreed and fixed in `config.yaml` (section `classifier`) on 2026-11-30, before
any Stage 3b result. Nothing was tuned afterwards.

- **Model:** ResNet-18 with ImageNet weights (torchvision). Its last layer is replaced by a new
  one that gives one number per image (the defect logit; the sigmoid of it is the probability).
  Loss: binary cross-entropy. Code in `src/inspection/classifier.py`.
- **Two versions:**
  - **main:** `layer4` (8.4 of ResNet-18's 11.2 million weights) and the new last layer learn;
  - **frozen:** only the new last layer learns (513 weights).
  Batch norm keeps its ImageNet averages (evaluation mode) in both.
- **Training:** AdamW, learning rate 0.001 for the new layer and 0.0001 for `layer4`, weight decay
  0.01, 20 epochs, batches of 32: half good, half defect (the few defect photos are drawn again
  and again). One epoch shows every good training image once. Augmentation per category: bottle
  flips and quarter turns, screw quarter turns, carpet and grid flips, transistor none (a turned
  transistor looks like the defect type "misplaced").
- **The split (the only use of the test set for training):** 2 defect images of every defect type,
  drawn from the test set, 5 times with seeds 0 to 4. Each split has 44 training defects (bottle
  6, transistor 8, screw, carpet and grid 10). The good training images are the same "train"
  images that PatchCore used. Evaluation: the other 324 defects and all 170 good test images
  (494 images per split).
- **Comparison:** PatchCore (Stage 3a) and the autoencoder (Stage 2) are scored from their saved
  per-image scores on exactly the same evaluation images, split by split. Differences are tested
  with the paired bootstrap of Stage 3a (95% intervals, 1,000 samples).
- **References without a model** (Stage 2 decision): the darkness reference, random scores, and,
  new in Stage 3b, the mean **brightness** of the photo, added after the brightness finding below.
- Every training is logged to MLflow (experiment `stage3b_classifier`, 50 runs).

### Results

**Image AUROC** on the evaluation images, mean of the five splits (for the classifier also the
lowest and highest split):

| category | classifier | classifier, frozen | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder | darkness | brightness | random |
|---|---|---|---|---|---|---|---|---|
| bottle | 1.000 (1.000–1.000) | 0.985 | 1.000 | 1.000 | 0.929 | 0.412 | 0.454 | 0.532 |
| screw | 0.824 (0.705–0.876) | 0.827 | 0.888 | 0.958 | 0.850 | 0.241 | 1.000 | 0.488 |
| transistor | 0.904 (0.852–0.949) | 0.815 | 0.919 | 0.899 | 0.612 | 0.361 | 0.673 | 0.545 |
| carpet | 0.955 (0.900–0.991) | 0.815 | 0.920 | 0.795 | 0.625 | 0.725 | 0.169 | 0.542 |
| grid | 0.798 (0.666–0.865) | 0.656 | 0.737 | 0.650 | 0.997 | 0.278 | 0.941 | 0.522 |
| **mean** | **0.896** | **0.820** | **0.893** | **0.860** | **0.803** | 0.403 | 0.647 | 0.526 |

PatchCore and the autoencoder differ slightly from Stages 2 and 3a because the training defects
are left out.

**Classifier (main version) minus each method:** mean difference over the five splits, and in
how many splits the 95% interval lies fully above 0 (better) or below 0 (worse):

| category | vs PatchCore WideResNet-50-2 | vs PatchCore ResNet-18 | vs autoencoder |
|---|---|---|---|
| bottle | 0.000 | 0.000 | +0.073, better in 5 |
| screw | −0.062, worse in 1 | −0.133, worse in 5 | −0.023, worse in 1 |
| transistor | −0.014 | +0.007 | +0.293, better in 5 |
| carpet | +0.036, better in 3 | +0.161, better in 5 | +0.331, better in 5 |
| grid | +0.061 | +0.147, better in 4 | −0.198, worse in 5 |

**Cost** (saved run, Apple GPU):

- **Training:** 20 to 36 s per classifier, 681 s for all 25 (frozen version: 15 to 29 s, 506 s).
- **Scoring:** 4.2 to 4.3 ms per image (mean per category), one image at a time. That is the
  fastest method of the project (PatchCore 11 to 47 ms, autoencoder 3.8 to 5.3 ms), but it gives
  no map of where the defect is.

**Decisions at probability 0.5** (mean of the five splits): the share of evaluation defects passed
as good is 88.8% on screw, 68.1% on transistor, 58.7% on grid, 13.3% on bottle and 12.2% on carpet.
The share of good test images rejected is 17.9% on carpet, 2.9% on grid and at most 0.3% elsewhere.

### What we found

1. **A few labelled defects are not a clear win on average.** With 6 to 10 defect photos per
   category, the classifier is level with PatchCore WideResNet-50-2 (0.896 against 0.893), which
   never sees a defect. Both are ahead of PatchCore ResNet-18 (0.860) and the autoencoder (0.803).
2. **The labels help on textures and hurt on screw.** Against PatchCore with the same network
   (ResNet-18), the classifier is clearly better on carpet (5 of 5 splits) and grid (4 of 5), and
   clearly worse on screw (5 of 5). Per defect type, against PatchCore WideResNet-50-2, the
   largest gains are carpet metal_contamination (+0.152, better in every split, +0.114 to
   +0.179) and grid broken (+0.207, +0.019 to +0.305). It is worse in every split on screw
   manipulated_front (−0.084), scratch_neck (−0.112) and thread_top (−0.103), and transistor
   bent_lead (−0.120).
3. **Which defects a factory happens to have matters as much as the method.** Over the five
   splits, the classifier's screw result ranges from 0.705 to 0.876, grid from 0.666 to 0.865
   and carpet from 0.900 to 0.991. Its worst screw split is below every other method's mean on
   screw. Its best is close to PatchCore WideResNet-50-2 (0.888).
4. **Training `layer4` is what makes the labels useful.** With only the last layer trained, the
   classifier falls to 0.820, below PatchCore ResNet-18 (0.860), which uses the same network and
   no labels. Frozen minus main is clearly negative on carpet and grid in 5 of 5 splits (−0.141
   each) and on transistor in 4 of 5 (−0.088); on screw both are level (+0.003). The frozen version
   loses most where the main version gained most: grid broken (−0.224) and carpet
   metal_contamination (−0.217). On these two types it is close to PatchCore ResNet-18 (0.665
   against 0.600, and 0.727 against 0.720).
5. **The frozen version underfits, and may be undertrained.** Its training loss in the last epoch
   (median of the five splits) is 0.134 (bottle) to 0.407 (screw), and it gets only 87.4% (screw)
   and 88.1% (grid) of its own training batches right. Its loss is still falling between epochs 10
   and 20 (bottle 0.270 → 0.134, grid 0.451 → 0.376). These runs cannot tell whether 513 weights
   are too few or 20 epochs too short for them. A longer training would be a new experiment, and
   choosing its length would need defect photos outside the evaluation images.
6. **The main version's training is unstable on screw.** In 4 of the 5 screw splits, the loss in
   the last epoch is more than 10 times its lowest value. In split 1 it climbs from 0.00019
   (epoch 16) to 0.383 in epoch 20, with 85.1% of the training batches right; in split 4 from
   0.00019 (epoch 15) to 0.189. Split 1 is also the main version's worst screw split (0.705), but
   split 4 is its best (0.876). Early stopping is not possible here: it would need defect images
   that are not evaluation images.
7. **Size: larger defects are easier for every method, but small defects do not hurt the
   classifier more than PatchCore.** Measure: the share of good evaluation images a defect scores
   above (its mean over all defects is the image AUROC). Within each category, the defects are
   split at the median size. On average over the categories, the larger half beats more good
   images: classifier 0.873 → 0.921, PatchCore WideResNet-50-2 0.862 → 0.927, autoencoder 0.773 →
   0.829. On the smaller half of
   the carpet and grid defects, the classifier is ahead of PatchCore WideResNet-50-2 (0.923
   against 0.851, and 0.762 against 0.700). On screw it trails PatchCore ResNet-18 by the same
   amount in both halves (0.812 against 0.947, and 0.837 against 0.972). So defect size within
   screw does not explain the screw result. Every screw defect is tiny, though (median 165 to 345
   pixels per type, of 65,536).
8. **Colour contrast helps only the autoencoder.** Contrast here is the colour difference between
   the defect and an 8-pixel ring around it. The autoencoder does better on the higher-contrast
   half (0.782 → 0.820); the classifier and PatchCore do slightly worse (classifier 0.910 →
   0.883). The halves mostly compare defect types, though: in carpet, holes and cuts have the
   lowest contrast and color and thread the highest.
9. **The hardest defects are small marks, and the methods miss different ones.** The 12
   evaluation defects the classifier misses most are all in grid (7) and screw (5), between 94
   and 749 pixels. PatchCore WideResNet-50-2 ranks every one of them higher. The other way round,
   two small carpet metal_contamination specks are ranked above only 11% of the good carpets by
   PatchCore, but above 79% and 86% by the classifier. Few defects are ranked below the median
   good image by the classifier: 12.3% on grid, 3.4% on screw, none elsewhere. PatchCore misses
   22.8% on grid this way, the autoencoder 40.0% on transistor.
10. **Textures or objects: it depends on the method.** PatchCore is much better on objects than
    on textures (WideResNet-50-2: 0.936 against 0.829). The classifier is the most even (0.909
    against 0.876).
11. **A probability of 0.5 is no usable threshold.** The ranking is much better than the
    decisions at 0.5 (see the results above). A likely reason: the classifier is trained to give
    its training photos extreme scores, and an unseen defect often looks more like the good
    photos than like its few defect photos. Stage 4 sets thresholds on validation images instead.

### The brightness of MVTec's test photos

Found through a shortcut check. A classifier trained on good photos from `train/` and defect
photos from `test/` could learn to tell the two folders apart instead of finding defects.

- **The check:** AUROC of the good test images against the good validation images (both unseen;
  0.5 = scored alike). The classifier's interval excludes 0.5 in all five splits on carpet (0.948
  to 0.987) and transistor (0.733 to 0.824), and in no split on bottle, screw and grid.
  PatchCore, which never saw a test photo, shows the same on carpet (0.774 WideResNet-50-2, 0.844
  ResNet-18) and transistor (0.671 and 0.737), with intervals that exclude 0.5. So these good
  test photos really differ from the training photos.
- **Brightness** (mean of all pixels, 0 to 255; median per group: train / validation / good test
  / defective test):
  - **screw:** 182.7 / 183.3 / **170.0** / 186.7. 61% of the good test screws are darker than
    every training screw.
  - **grid:** 115.9 / 115.3 / **103.0** / 117.0.
  - **carpet:** 90.7 / 91.3 / **94.8** / 91.6.
  - bottle and transistor: the four groups differ by less than 2 grey levels.
- **Brightness alone, with no model, ranks the test images** of screw perfectly (image AUROC
  1.000) and grid at 0.941; on carpet the darker photos are the defective ones (0.168). On
  screw, that beats every method of the project.
- **Who reacts to it.** Every test image was scaled to the median brightness of its category's
  training images and scored again (the labels are not used):
  - **The autoencoder reacts:** screw 0.849 → 0.721, grid 0.997 → 0.964, carpet 0.620 → 0.671.
    On the validation images, its score rises with brightness in four categories (rank
    correlation 0.317 to 0.538; transistor −0.103).
  - **PatchCore hardly reacts:** it changes by at most 0.015.
  - **The classifier was not scaled** (50 models), but its folder check showed no reaction to the
    darker screws and grids (0.402 to 0.503 and 0.390 to 0.595). The frozen version leans the
    helpful way on screw: it scores the darker good test screws lower than the validation screws
    (mean 0.390; 2 of 5 splits exclude 0.5), so its screw result may be slightly flattered.
- **What it means:**
  - Much of the autoencoder's screw result (Stage 2) comes from the darker good test screws.
  - Its grid result is real but a little flattered: 0.964 after levelling is still far above
    PatchCore (0.730 and 0.654 after levelling).
  - On carpet, brightness made the autoencoder look worse than it is.
  - Scaling also changes contrast, so the levelled numbers show the size of the effect, not
    "true" results. The tables keep the original numbers, with this caveat.

### What this means for Stage 4

- **The classifier for Grad-CAM:** the main version. It has five versions (one per split), so
  which split(s) to explain is to be decided before Stage 4 starts.
- **Thresholds from good validation images:** on carpet and transistor, every method scores the
  good test photos higher than the validation photos, so more good test images will be rejected
  than the validation images suggest. On screw and grid the good test photos are darker, which
  makes the autoencoder look better at any threshold.
- **Grad-CAM can check two open points:** whether the classifier looks at the defect or at
  something else (the shortcut check found no sign of the folder shortcut on bottle, screw and
  grid, but cannot see *where* it looks), and why it misses small screw defects that PatchCore
  finds.

## Stage 4: where the classifier looks, and where to draw the line

Source: `notebooks/05_explain_and_thresholds.ipynb` (last run on 2026-12-01). Result files:
`results/stage4_localisation.csv`, `stage4_evidence.csv`, `stage4_screw_erase.csv`,
`stage4_validation_scores.csv`, `stage4_thresholds.csv`, `stage4_expected_vs_test.csv`.

### Setup

All settings were agreed and fixed in `config.yaml` (sections `gradcam` and `thresholds`) on
2026-12-01, before any Stage 4 result. Nothing is trained in this stage: every model is reloaded
from Stages 2 to 3b.

- **Grad-CAM** (Selvaraju et al., ICCV 2017), written by hand in `src/inspection/gradcam.py`, on
  `layer4` of the main-version classifier of split 0. In ResNet-18, `layer4` is followed only by
  global average pooling and the last layer. So the Grad-CAM value of each of the 8 × 8 positions
  is exactly that position's share of the logit (minus the bias), with negative shares set to
  zero. The values stay in logit units (not rescaled per image). `tests/test_gradcam.py` checks
  this, and section 1a of the notebook checks it on a real image.
- **Localisation**, on the 494 evaluation images of split 0:
  - pixel AUROC and PRO (Stage 2);
  - new: the **peak hit rate** (`peak_in_mask` in `src/inspection/metrics.py`), the share of
    defect images whose hottest pixel lies inside the true defect.

  Compared with PatchCore (both backbones), the autoencoder, the darkness reference, and the
  Grad-CAM of an **untrained** classifier. The untrained classifier is the same network with the
  same seed, before training. It is a sanity check after Adebayo et al., "Sanity Checks for
  Saliency Maps", NeurIPS 2018: if the trained classifier's maps are no better, Grad-CAM shows
  nothing it learned.
- **Positive and negative evidence:** each evaluation image's logit (split 0) is split into the
  sum of its positive shares and the sum of its negative shares.
- **Screw erase test** (all five splits). Two edited versions of each photo:
  - "screw erased": the screw (pixels darker than grey 128, widened by 8 pixels) is painted with
    the photo's median background grey;
  - "only the screw": everything else is painted that way.
- **Thresholds:** per category and method, from the scores of the **good validation images only**
  (the `val` images, 21 to 32 per category):
  - main rule: the 95th percentile, so about 5% of good items are expected to be rejected;
  - stricter rule: the highest validation score.

  The thresholds are applied to the evaluation images of all five Stage 3b splits (each split:
  the 170 good test images and 324 defects). The classifier's threshold comes from its own
  validation scores in each split. Two numbers are reported, as the mean over the five splits:
  - the **false reject rate**: the share of good test images rejected;
  - the **detection rate**: the share of defects caught.

  Caveat: the autoencoder chose its training length on these validation images (early stopping,
  Stage 2), so they are not completely unseen for it.
- Logged to MLflow: experiment `stage4`, runs `localisation_split0` and `thresholds`.

### Results

**Localisation** (494 evaluation images of split 0).

Pixel AUROC:

| category | Grad-CAM, classifier | Grad-CAM, untrained | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder | darkness |
|---|---|---|---|---|---|---|
| bottle | 0.927 | 0.500 | 0.986 | 0.982 | 0.893 | 0.715 |
| screw | 0.519 | 0.487 | 0.986 | 0.993 | 0.982 | 0.904 |
| transistor | 0.876 | 0.528 | 0.975 | 0.956 | 0.783 | 0.588 |
| carpet | 0.963 | 0.415 | 0.989 | 0.982 | 0.874 | 0.697 |
| grid | 0.792 | 0.464 | 0.965 | 0.950 | 0.991 | 0.685 |
| **mean** | **0.816** | **0.479** | **0.980** | **0.973** | **0.905** | 0.718 |

PRO:

| category | Grad-CAM, classifier | Grad-CAM, untrained | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder | darkness |
|---|---|---|---|---|---|---|
| bottle | 0.709 | 0.150 | 0.944 | 0.932 | 0.747 | 0.163 |
| screw | 0.184 | 0.134 | 0.927 | 0.967 | 0.927 | 0.682 |
| transistor | 0.401 | 0.159 | 0.945 | 0.916 | 0.640 | 0.205 |
| carpet | 0.780 | 0.092 | 0.927 | 0.907 | 0.596 | 0.505 |
| grid | 0.565 | 0.166 | 0.870 | 0.845 | 0.978 | 0.384 |
| **mean** | **0.528** | **0.140** | **0.923** | **0.913** | **0.778** | 0.388 |

Peak hit rate:

| category | Grad-CAM, classifier | Grad-CAM, untrained | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder | darkness |
|---|---|---|---|---|---|---|
| bottle | 0.351 | 0.000 | 0.965 | 0.965 | 0.807 | 0.088 |
| screw | 0.009 | 0.000 | 0.514 | 0.624 | 0.413 | 0.009 |
| transistor | 0.344 | 0.031 | 0.531 | 0.656 | 0.312 | 0.219 |
| carpet | 0.506 | 0.013 | 0.810 | 0.810 | 0.734 | 0.329 |
| grid | 0.128 | 0.000 | 0.191 | 0.085 | 0.915 | 0.191 |
| **mean** | **0.268** | **0.009** | **0.602** | **0.628** | **0.636** | 0.167 |

**Positive and negative evidence** (split 0): the median sum of the positive and of the negative
shares, for good and defective evaluation images, and the image AUROC of each part alone:

| category | positive: good | positive: defects | negative: good | negative: defects | AUROC, logit | AUROC, positive only | AUROC, negative only |
|---|---|---|---|---|---|---|---|
| bottle | 0.00 | 23.97 | −15.24 | −2.34 | 1.000 | 1.000 | 1.000 |
| screw | 0.09 | 0.29 | −14.37 | −9.08 | 0.858 | 0.775 | 0.855 |
| transistor | 0.97 | 4.23 | −13.45 | −7.24 | 0.928 | 0.832 | 0.930 |
| carpet | 0.81 | 37.22 | −8.55 | −6.45 | 0.900 | 0.939 | 0.568 |
| grid | 0.00 | 6.54 | −15.59 | −8.02 | 0.836 | 0.897 | 0.768 |

**Screw erase test** (image AUROC of the main-version classifier on its own evaluation images):

| split | original | screw erased | only the screw |
|---|---|---|---|
| 0 | 0.858 | 0.414 | 0.839 |
| 1 | 0.705 | 0.580 | 0.607 |
| 2 | 0.861 | 0.684 | 0.750 |
| 3 | 0.822 | 0.558 | 0.715 |
| 4 | 0.876 | 0.650 | 0.844 |
| **mean** | **0.824** | **0.577** | **0.751** |

**Thresholds, 95th percentile** (false reject rate / detection rate, mean of the five splits). The
second column shows how many good validation images the rule rejects, as a check:

| category | validation rejected | classifier | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder |
|---|---|---|---|---|---|
| bottle | 1 of 21 | 13.0% / 100.0% | 20.0% / 100.0% | 5.0% / 100.0% | 0.0% / 60.0% |
| screw | 2 of 32 | 1.0% / 28.1% | 17.1% / 68.4% | 2.4% / 70.8% | 0.0% / 14.9% |
| transistor | 1 of 21 | 44.3% / 96.2% | 11.7% / 85.0% | 5.0% / 19.4% | 6.7% / 28.7% |
| carpet | 2 of 28 | 77.1% / 100.0% | 17.9% / 87.6% | 39.3% / 80.5% | 42.9% / 60.3% |
| grid | 2 of 26 | 10.5% / 57.4% | 4.8% / 20.0% | 4.8% / 11.9% | 0.0% / 82.1% |
| **mean** | | **29.2% / 76.4%** | **14.3% / 72.2%** | **11.3% / 56.5%** | **9.9% / 49.2%** |

**Thresholds, highest validation score** (no validation image rejected):

| category | classifier | PatchCore WideResNet-50-2 | PatchCore ResNet-18 | autoencoder |
|---|---|---|---|---|
| bottle | 4.0% / 100.0% | 0.0% / 100.0% | 0.0% / 100.0% | 0.0% / 58.2% |
| screw | 0.5% / 14.3% | 4.9% / 46.1% | 0.0% / 27.7% | 0.0% / 6.1% |
| transistor | 27.3% / 83.1% | 6.7% / 42.5% | 1.7% / 9.4% | 5.0% / 26.2% |
| carpet | 51.4% / 99.2% | 17.9% / 83.3% | 35.7% / 80.5% | 35.7% / 46.1% |
| grid | 4.8% / 50.6% | 4.8% / 20.0% | 4.8% / 11.9% | 0.0% / 71.5% |
| **mean** | **17.6% / 69.5%** | **6.8% / 58.4%** | **8.4% / 45.9%** | **8.1% / 41.6%** |

### What we found

1. **Grad-CAM gives an exact account of the classifier's logit, but a coarse one.** On bottle,
   transistor, carpet and grid, its maps are far better than the untrained sanity check (pixel
   AUROC 0.792 to 0.963, against 0.415 to 0.528 untrained over all five categories). So there the
   maps show something the classifier learned. But PatchCore WideResNet-50-2 localises much
   better: mean pixel AUROC 0.980 against 0.816, PRO 0.923 against 0.528, peak hit rate 0.602
   against 0.268. The classifier was never told where the defects are, and its map has 8 × 8
   cells, against PatchCore's 32 × 32.
2. **On screw, Grad-CAM shows nothing useful.** Its pixel AUROC is 0.519, against 0.487 for the
   untrained classifier, and its peak lies inside the defect for 1 of the 109 screw defects of
   split 0. The darkness reference, with no model, does better (pixel AUROC 0.904, PRO 0.682).
3. **The classifier finds screw defects through missing "good" evidence.** A good screw collects
   strong negative shares (median −14.37); a defective one fewer (−9.08). Positive evidence hardly
   changes (0.09 against 0.29).
   - **Screw and transistor:** the negative shares alone rank the images almost as well as the
     whole logit: 0.855 against 0.858 on screw, 0.930 against 0.928 on transistor. The positive
     shares alone reach only 0.775 and 0.832.
   - **Carpet and grid:** the other way round. The positive shares alone reach 0.939 and 0.897,
     the negative ones 0.568 and 0.768.

   Grad-CAM shows only the positive shares, so on screw it cannot see what the classifier uses.
   On transistor the positive shares still lie on the defect often enough for a usable map (pixel
   AUROC 0.876).
4. **The classifier does look at the screw.** Erasing the screw lowers the image AUROC from 0.824
   to 0.577 (mean of the five splits), and it is lower in every split. Keeping only the screw on
   a flat background keeps 0.751, above "screw erased" in every split. Both edited photos look
   unnatural, so part of a drop could come from that. But only erasing the screw loses most of
   the ranking. Grad-CAM's positive evidence on screw lies mostly away from the screw, near the
   image edge (notebook 05, section 3b). **Lesson:** a map of positive evidence can make it look
   as if a classifier ignores the object, when it actually measures how normal the object looks.
   For such a classifier, signed shares or tests that change parts of the image say more than
   Grad-CAM.
5. **The defects the classifier misses most are small marks it finds completely normal.** In
   split 0 these are small grid glue spots and screw tips (manipulated_front), the same kind of
   defects as in Stage 3b (finding 9). Their maps are almost empty, so an inspector would get no
   hint from Grad-CAM (notebook 05, section 3c).
6. **Thresholds from good validation images did not keep their promise on the test photos.** On
   the validation images the 95th percentile rejects 1 or 2 images per category, as intended. On
   the good test images, the false reject rate over the categories is:
   - classifier 29.2%;
   - PatchCore WideResNet-50-2 14.3%;
   - PatchCore ResNet-18 11.3%;
   - autoencoder 9.9%.

   Per category and method it ranges from 0.0% to 77.1%.
7. **Carpet and transistor: the photo difference of Stage 3b, now as thrown-away products.**
   Carpet is the worst category for every method: 17.9% to 77.1% of the good carpets are
   rejected. The classifier also rejects 44.3% of the good transistors. These are the two
   categories where Stage 3b found that good test photos score higher than validation photos,
   the classifier most of all. In split 0 the classifier rejects 26 of the 28 good carpets and
   21 of the 60 good transistors.
8. **On screw and grid, some methods reject fewer good items than promised.**
   - Fewer: the classifier on screw (1.0%), PatchCore ResNet-18 on screw (2.4%), and the
     autoencoder on screw and grid (0.0%). There, the good test photos are darker (Stage 3b),
     and the autoencoder's scores fall with darkness. So its 0.0% is partly for the wrong reason.
   - More: PatchCore WideResNet-50-2 rejects 17.1% of the good screws, although PatchCore hardly
     reacts to brightness (Stage 3b). These runs do not explain why.
9. **The decision can be much worse than the ranking.** At the 95th percentile, detection rates
   are: classifier 76.4%, PatchCore WideResNet-50-2 72.2%, PatchCore ResNet-18 56.5%,
   autoencoder 49.2%. The classifier's lead costs twice the false rejects of PatchCore
   WideResNet-50-2 (29.2% against 14.3%). Some thresholds sit far too high:
   - PatchCore ResNet-18 catches 19.4% of the transistor defects, although its image AUROC there
     is 0.899 (Stage 3b);
   - PatchCore WideResNet-50-2 catches 20.0% of the grid defects (image AUROC 0.737). On grid its
     highest values on good images lie at the image edge (Stage 3a), so the validation images set
     a high threshold that a defect in the middle must beat. In split 0 it passes 39 of the 47
     grid defects.
10. **The stricter rule trades detection for fewer false rejects.**
    - False rejects: classifier 17.6%, PatchCore WideResNet-50-2 6.8%.
    - Detection: 69.5% and 58.4%.
    - Even with this rule, the classifier rejects 51.4% of the good carpets.
11. **No method is good everywhere.** At the 95th percentile, the best balance per category is:

    | category | method | caught | good rejected |
    |---|---|---|---|
    | bottle | PatchCore ResNet-18 | 100.0% | 5.0% |
    | screw | PatchCore ResNet-18 | 70.8% | 2.4% |
    | transistor | PatchCore WideResNet-50-2 | 85.0% | 11.7% |
    | carpet | PatchCore WideResNet-50-2 | 87.6% | 17.9% |
    | grid | autoencoder | 82.1% | 0.0% |

    "Best" is our reading of the trade-off. On grid, the autoencoder is helped by the darker good
    test grids. In split 0, the cleanest result is bottle with PatchCore ResNet-18: 1 good bottle
    rejected, all 57 defects caught.

### What this means for Stage 5

- **Decision (Saheed, 2026-12-02): Stage 5 serves PatchCore with WideResNet-50-2.** The reasons,
  from the tables above:
  - it catches almost as many defects as the classifier at the 95th percentile (72.2% against
    76.4%), with half the false rejects (14.3% against 29.2%);
  - it needs no defect photos;
  - its maps find the defect (pixel AUROC 0.980, PRO 0.923), which the demo's heatmap needs.

  The cost (Stage 3a): 37 to 47 ms per image and a memory bank of 118 to 181 MB per category.
- **Its weak spots, which the README and the model card must state:**
  - On grid, the 95th-percentile threshold catches only 20.0% of the defects.
  - Good bottles, screws and carpets: 20.0%, 17.1% and 17.9% were rejected on the test photos,
    against about 5% expected.
  - Thresholds set on one set of photos may not hold on photos taken under slightly different
    conditions. A factory would need to check them on recent good items and set them again when
    the share of rejected good items drifts.
- **The threshold to serve:** the 95th-percentile rule above (`thresholds.percentile` in
  `config.yaml`), from good validation images only, never tuned on the test images.

## Stage 5: serving the model

Source: `scripts/export_serving_models.py`, `scripts/check_serving.py` (run on 2026-12-03 on the
Apple GPU) and `scripts/check_docker_scores.py` (run on 2026-12-05 against the API in Docker).
Result files: `results/stage5_serving_check.csv`, `stage5_docker_check.csv`,
`stage5_docker_scores.csv`. README figure: `docs/images/heatmap_examples.png`, drawn by
`scripts/make_readme_figures.py`.

### Setup

- **The served model:** PatchCore with WideResNet-50-2 (the Stage 4 decision). One file per
  category in `models/serving/` (git-ignored, not published). Each file holds:
  - the memory bank of notebook 03 and the settings it was built with;
  - the name of the ImageNet weights file (a model file is refused with other weights);
  - the threshold and the validation scores it came from.

  The threshold is the Stage 4 value (95th percentile of the good validation scores). The export
  checks it against `results/stage4_thresholds.csv`; nothing was re-tuned.
- **From a photo file to a score:** EXIF orientation, RGB, a centre square crop, resizing to
  256 × 256. For MVTec's square photos this is the same as in the notebooks.
- **Score for users:** distance / (distance + threshold). It is exactly 0.5 at the threshold, so
  "defect" means a score above 0.5. It is not a probability.
- **Heatmap:** a fixed scale per category (map value divided by the threshold). Values below 0.8
  of the threshold stay uncoloured (`serving.heatmap_low`, chosen on good validation photos so
  that most of a good photo stays uncoloured); the colour is strongest at the threshold. Scaling
  each map to its own maximum would paint the strongest normal spot of a good photo as hot as a
  defect.
- **Interfaces:**
  - **FastAPI** (`api/`): `/health`, `/categories`, `POST /inspect`. Uploads are checked by their
    content, not their name: PNG or JPEG, at most 10 MB, 64 px to 50 megapixels. Bad input gets
    404, 413 or 422 with a message. The models are loaded and run once at startup, so the first
    request is not slow.
  - **Streamlit demo** (`app/`), on the same code path.
  - **Postman collection** (`postman/`): every endpoint and the error cases, each request with
    tests, run with Newman.
  - **Docker** (`Dockerfile`, `compose.yaml`): CPU-only PyTorch, a user without admin rights, a
    health check. Models and dataset are mounted read-only from the machine, never part of the
    image. The ports are open to this machine only.
  - **GitHub Actions** (`.github/workflows/ci.yml`): pytest, Newman against the API, and the
    Docker image with Newman against a container. Everything runs on a stand-in model (random
    weights, generated images), without the dataset and without downloading weights.
- **Rule for the checks**, fixed in `check_serving.py` before its run and reused for Docker: every
  good validation image and every test image scores within 1e-4 of its saved score (Stages 3a
  and 4) and gets the same decision.

### Results

**Agreement with the saved scores** (all 128 validation and 538 test photos):

| category | photos (validation + test) | threshold | largest difference, Apple GPU | largest difference, Docker CPU | decisions that differ, Apple GPU | decisions that differ, Docker CPU |
|---|---|---|---|---|---|---|
| bottle | 21 + 83 | 1.427 | 5.0e-7 | 3.4e-6 | 0 | 0 |
| screw | 32 + 160 | 1.694 | 2.7e-7 | 2.4e-6 | 0 | 0 |
| transistor | 21 + 100 | 2.392 | 5.2e-7 | 3.8e-6 | 0 | 1 (a validation photo) |
| carpet | 28 + 117 | 2.130 | 6.9e-7 | 4.3e-6 | 0 | 0 |
| grid | 26 + 78 | 2.683 | 4.1e-7 | 6.0e-6 | 0 | 0 |

**Time per photo** (one at a time, median per category, in ms):

| category | Apple GPU: open the photo | Apple GPU: scoring | Apple GPU: heatmap PNG | Docker CPU: scoring and heatmap | Docker CPU: round trip over HTTP |
|---|---|---|---|---|---|
| bottle | 7.2 | 38.7 | 2.9 | 306.8 | 328.6 |
| screw | 6.4 | 49.6 | 3.6 | 382.3 | 401.1 |
| transistor | 13.0 | 39.5 | 4.4 | 325.8 | 372.5 |
| carpet | 17.3 | 46.1 | 3.3 | 368.7 | 418.0 |
| grid | 6.7 | 44.3 | 3.1 | 360.7 | 380.1 |

### What we found

1. **The served model is the model of the notebooks.** It starts from the PNG file instead of the
   cached tensors. On the Apple GPU, every one of the 666 photos gets its saved score to within
   7e-7 and the same decision. So the Stage 3a and Stage 4 numbers hold for the API and the demo.
2. **Another machine changes the scores only in the 6th decimal, and one decision on the line.**
   In Docker (Linux, CPU) the largest difference is 6.0e-6, and every test photo gets the same
   decision. The strict rule still failed by one validation photo, `transistor/train/good/156.png`:
   - its saved score, 2.391557217, *is* the threshold. With 21 validation photos, the 95th
     percentile falls exactly on the 20th of the 21 sorted scores (position 0.95 × 20 = 19);
   - on the Mac it is therefore not above the threshold ("good"); in Docker its distance is
     2.391557455 ("defect");
   - bottle also has 21 validation photos; its photo on the threshold (`bottle/train/good/039.png`)
     kept its decision.

   The rule was not loosened after the run. There is nothing to fix, but a decision this close
   to the line is not stable from one machine to another. A score near 0.50 means "borderline".
3. **The CPU in Docker is about 7 times slower than the Apple GPU:** 307 to 382 ms per photo for
   scoring and heatmap, against 39 to 50 ms for scoring plus 3 to 4 ms for the heatmap. A
   container on a Mac cannot use the Apple GPU.
4. **Running the tests on Linux found a difference between machines in PyTorch itself.** On
   Linux, PyTorch's CPU library (oneDNN) rounds a batch of images slightly differently from a
   single image. So a training image scored slightly above 0 instead of exactly 0, and two
   PatchCore tests (5 cases) that demanded exactly 0 failed on Linux but passed on the Mac. The
   code was right; the tests now allow 1e-4, as `test_predict.py` already did. This was found in
   the Linux image before the first CI run.
5. **Indirect dependencies are not pinned.** `requirements.txt` pins every package we install,
   but not the packages they pull in. A fresh install on Linux got OpenTelemetry 1.46.1 (pulled in
   by MLflow), the Mac has 1.45.2, and the newer version printed a deprecation warning in the
   tests. Harmless here; a lock file of all versions would make installs fully repeatable.

### What this means

- The numbers of Stages 3a and 4 describe the served model; `MODEL_CARD.md` lists them with its
  limits.
- Serving does not solve the Stage 4 problem: more good items are rejected than the 5% aimed
  for. A real line would set the threshold on recent good items and check it regularly.
- Possible next steps (not done): all 15 categories, with the border handling fixed on
  validation photos first (Stage 3a); a lock file for all package versions.
