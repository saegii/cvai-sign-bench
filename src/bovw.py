from itertools import product

import cv2
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import SVC

from src.dataset import MODELS, SIZE, load

STEP = 8
GRID = [cv2.KeyPoint(float(u), float(v), STEP) for v in range(STEP // 2, SIZE, STEP) for u in range(STEP // 2, SIZE, STEP)]
SIFT = cv2.SIFT_create()


def descriptors(x):
    return np.stack([SIFT.compute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), GRID)[1] for img in x])


def histograms(codebook, d):
    words = codebook.predict(d.reshape(-1, 128)).reshape(len(d), -1)
    return np.stack([np.bincount(w, minlength=codebook.n_clusters) for w in words]) / words.shape[1]


def fit(x, y, k, c, samples=100_000):
    d = descriptors(x)
    flat = d.reshape(-1, 128)
    codebook = MiniBatchKMeans(k, random_state=0).fit(flat[np.random.default_rng(0).choice(len(flat), samples)])
    return codebook, SVC(C=c).fit(histograms(codebook, d), y)


def predict(model, x):
    codebook, svm = model
    return svm.predict(histograms(codebook, descriptors(x)))


if __name__ == "__main__":
    data = load()
    (x, y), (xv, yv) = data["train"], data["val"]
    models = {(k, c): fit(x, y, k, c) for k, c in product([100, 200, 400], [1, 10, 100])}
    scores = {key: (predict(model, xv) == yv).mean() for key, model in models.items()}
    for (k, c), acc in scores.items():
        print(f"k={k} C={c} val={acc:.3f}")
    best = max(scores, key=scores.get)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[best], MODELS / "bovw.joblib")
    print(f"best k={best[0]} C={best[1]} test={(predict(models[best], data['test'][0]) == data['test'][1]).mean():.3f}")
