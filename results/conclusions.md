# SignBench – Conclusions

Test set, 8 classes. Relative accuracy = accuracy / clean accuracy, mean over severities 1–5.
Groups: texture = Gaussian noise, salt & pepper, blur, motion blur, JPEG · photometric = contrast, night · shape = sticker.
Sources: `benchmark.csv`, `aug.csv`, `filters.csv`.

## Overview

| Model | Clean | Mean acc. sev 1–5 | Rel. texture | Rel. photometric | Rel. shape |
|---|---|---|---|---|---|
| BoVW (SIFT + SVM) | 64.4 % | 55.9 % | 0.85 | 0.95 | 0.79 |
| CNN (scratch, 64 px) | 98.5 % | 79.8 % | 0.81 | 0.84 | 0.75 |
| ResNet18 (pretrained, 224 px) | 98.2 % | 68.2 % | **0.59** | 0.88 | 0.83 |
| ViT (pretrained, 224 px) | 98.8 % | 79.7 % | 0.75 | 0.95 | 0.81 |
| ViT (scratch) | 86.0 % | 64.9 % | 0.79 | 0.72 | 0.66 |

## Hypotheses

**H1 · CNNs rely on texture: noise and blur hurt them more than shape damage (sticker).**
Confirmed for ResNet18, rejected for the small CNN.
ResNet18 keeps 0.59 of its accuracy under texture damage but 0.83 under stickers. Gaussian noise (0.42) and salt & pepper (0.39) hit it hardest.
The small CNN keeps 0.81 under texture damage and only 0.75 under stickers, so it does not show the texture bias.

**H2 · Texture damage hurts the CNN more than the ViT.**
Confirmed in the fair comparison, ResNet18 vs. ViT (both pretrained, both 224 px): texture 0.59 vs. 0.75.

| Corruption | ResNet18 | ViT |
|---|---|---|
| Gaussian noise | 0.42 | 0.60 |
| Salt & pepper | 0.39 | 0.64 |
| JPEG | 0.66 | 0.86 |
| Blur | 0.68 | 0.79 |

Under stickers both are equal (0.83 vs. 0.81), so the ViT's advantage is specific to texture, as Geirhos et al. predict.
The small CNN (0.81) is even more texture-robust than the ViT, but it differs in pretraining and input size (64 px instead of 224 px). It does not test the architecture.

**H3 · A ViT from scratch fails: no inductive bias, too little data.**
Partly confirmed. It doesn't collapse, but it is clearly worse: 86.0 % clean vs. 98.8 % pretrained (−12.8 points), and it has the worst relative accuracy for photometric (0.72) and shape damage (0.66).

**Which classifier survives bad images best?**
In absolute accuracy, the small CNN (79.8 %) and the pretrained ViT (79.7 %) are tied.
BoVW is the most stable relative to its own start (photometric 0.95), but it already starts at 64 %. Part of that stability is by construction: it uses grayscale and normalizes every descriptor, so it barely sees contrast and night changes.

## Fixes

**Classic filters** (mean gain over severities 1–5, cost on clean images):

| Filter vs. corruption | Gain | Clean cost |
|---|---|---|
| Median vs. salt & pepper | ResNet18 +53, CNN +35, ViT +35, ViT scratch +30, BoVW +15 points | at most −5.5 points |
| Gauss vs. Gaussian noise | ResNet18 +37, ViT +26, CNN +19 points | at most −3 points |
| CLAHE vs. contrast/night | CNN +10/+10, ResNet18 +8/+5 points; ViT about 0 | down to −7 (ViT scratch) |

Smoothing helps most exactly where the texture bias was largest (ResNet18). ResNet18 on salt & pepper at severity 5 goes from 16 % to 86 %.

**Augmentation** (training with noise, blur, contrast and night at severities 1–4; mean accuracy over severities 1–5, before → after):

| Model | Seen: noise | Seen: blur | Unseen: salt & pepper | Unseen: JPEG | Unseen: sticker | Clean |
|---|---|---|---|---|---|---|
| CNN | 73 → 93 | 81 → 90 | 61 → 83 | 94 → 94 | 74 → 75 | 98.5 → 98.5 |
| ResNet18 | 41 → 82 | 67 → 88 | 39 → 61 | 65 → 75 | 81 → 81 | 98.2 → 98.9 |
| ViT | 59 → 82 | 78 → 91 | 63 → 76 | 85 → 89 | 80 → 78 | 98.8 → 98.4 |

Augmentation closes most of ResNet18's texture gap, also transfers to related unseen noise (salt & pepper), and costs nothing on clean images.
It doesn't help against stickers: shape damage can't be fixed by texture augmentation.
Against Gaussian noise, augmentation (ResNet18 +41) and the Gauss filter (+37) work about equally well, but only the filter costs clean accuracy (−3).

## Where does the model look? (qualitative, `explain_*.png`)
- On clean signs, ResNet18 Grad-CAM and ViT attention focus on the digits and the sign's center.
- SIFT finds about 45 keypoints on a clean sign and over 1600 at noise severity 5, almost all of them on noise. This shows why BoVW codewords become unreliable under noise.
- Under noise (severity 3 and 5), the small CNN's Grad-CAM map is empty: after ReLU every value is zero, even though the CNN still predicts the correct class. The last conv layer then shows no localized positive evidence, so Grad-CAM can't explain the decision.
