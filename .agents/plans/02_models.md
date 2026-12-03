# SignBench – Step 2 · Models (clean baseline)

Goal: all models from PLAN §3 trained on clean `train`, selected on `val`, scored once on `test`.
Every model exposes the same `predict(x) -> labels` (x: uint8 N×64×64×3 RGB) so §4 Benchmark can run every model through the same corruption loop.

## Files

### `src/bovw.py` · Model A
- `descriptors(x)`: grayscale → dense SIFT grid (`cv2.SIFT_create`, keypoints every 8 px, size 8) → N × K × 128
- `fit(x, y, k)`: MiniBatchKMeans on ~100k sampled descriptors → codeword histograms (L1-normalized) → `SVC(kernel="rbf")`
- `predict(model, x)`
- Pick `k ∈ {100, 200, 400}` and `C ∈ {1, 10, 100}` on `val`
- Save with `joblib` → `results/models/bovw.joblib`

### `src/nets.py` · Models B, C
- `SmallCNN`: 3 × [Conv3×3 → BN → ReLU → MaxPool] (32/64/128) → Dropout → Linear(8)
- `build(name)`: `cnn`, `resnet18` (timm, pretrained), `vit` (timm `vit_tiny_patch16_224`, pretrained), `vit_scratch` (same, `pretrained=False`)
- ViT input: upsample 64 → 224 inside the model wrapper, ImageNet mean/std for pretrained models

### `src/train.py`
- `fit(name, data, epochs, lr)`: AdamW, cross-entropy, batch 128, device `mps`, keep best-val weights → `results/models/{name}.pt`
- `predict(model, x)`: batches, eval mode, argmax
- No augmentation here (it belongs to §5 Fixes, otherwise the baseline is not clean)

### `notebooks/02_models.ipynb`
- Train/load all five models
- Table val/test accuracy → `results/clean.csv`
- Confusion matrices (test) → `results/figures/confusion.png` (expect speed-limit classes to get confused)

### Housekeeping
- `.gitignore`: add `results/models/`
- `requirements.txt`: add `joblib` (already pulled in by scikit-learn, list it anyway since we import it)

## Order
1. `bovw.py` + notebook cell → first number on the board
2. `nets.py` + `train.py` with `cnn`
3. `resnet18`, `vit`, `vit_scratch` (same loop, only `build` changes)
4. Table + confusion matrices, commit

## Done when
- `results/clean.csv` has 5 rows (bovw, cnn, resnet18, vit, vit_scratch)
- Rough expectation: BoVW ~85–95 %, CNN / ResNet18 / ViT ≥ 97 %, ViT scratch clearly below CNN (confirms PLAN §3 C)
- Any model can be reloaded and called via `predict` without retraining

## Open decisions
- Fixed epochs per model (e.g. cnn 20, pretrained 5) vs. early stopping on val – start with fixed epochs + best-val checkpoint
- Grayscale for BoVW loses color (Stop vs. Vorfahrt gewähren are shape-separable, speed limits are not color-separable anyway) – accept it
