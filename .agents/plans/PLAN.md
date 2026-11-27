# SignBench – Plan

## 1 · Question
Which classifier survives bad images best: classical, CNN, or ViT?
Hypothesis: CNNs rely on texture (Geirhos et al. 2018), so blur/noise should hurt them more than shape-based damage (sticker), and more than the ViT.

## 2 · Data
- GTSRB, 8 classes (Tempo 30/50/70/80, Stop, Vorfahrt, Vorfahrt gewähren, Fahrverbot), 64×64
- Split **per track**, not per image (else near-duplicates leak into val/test)

## 3 · Models
- **A** Dense SIFT → BoVW (k-means codewords) → SVM
- **B** Small CNN from scratch (opt. pretrained ResNet18, fine-tuned)
- **C** Pretrained ViT, fine-tuned (vs. ViT from scratch, which should fail: no inductive bias, too little data)

## 4 · Benchmark
- Gaussian noise, salt & pepper, blur, motion blur, contrast, night (gamma), JPEG, sticker
- 5 severities each → accuracy curve per model
- Texture vs. shape: compare drop under blur/noise (texture) vs. sticker (shape)

## 5 · Fixes
- Median filter (salt & pepper), Gaussian filter (Gaussian noise), histogram equalization (night/contrast), training with augmentation (train data only!)
- Before vs. after

## 6 · Where does the model look?
- SIFT keypoints, Grad-CAM (beyond lecture), ViT attention, each clean vs. corrupted
