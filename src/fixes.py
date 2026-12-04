import cv2
import numpy as np
import pandas as pd

from src.corruptions import CORRUPTIONS
from src.dataset import MODELS, load
from src.predictors import predictors

SEVERITIES = range(6)


def median(x, k):
    return np.stack([cv2.medianBlur(img, k) for img in x])


def gauss(x, sigma):
    return np.stack([cv2.GaussianBlur(img, (0, 0), sigma) for img in x])


def clahe(x, clip):
    equalizer = cv2.createCLAHE(clip, (4, 4))

    def one(img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[..., 0] = equalizer.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return np.stack([one(img) for img in x])


FIXES = {"median": median, "gauss": gauss, "clahe": clahe}
PARAMS = {"median": [3, 5], "gauss": [0.5, 1, 1.5], "clahe": [1, 2, 4]}
TARGETS = {"median": ["salt_pepper", "gaussian_noise"], "gauss": ["gaussian_noise", "salt_pepper"], "clahe": ["contrast", "night"]}


def corrupt(x, corruption, severity):
    return x if severity == 0 else CORRUPTIONS[corruption](x, severity)


def tune(predict, x, y, fix):
    scores = {p: np.mean([(predict(FIXES[fix](corrupt(x, c, s), p)) == y).mean() for c in TARGETS[fix] for s in SEVERITIES[1:]]) for p in PARAMS[fix]}
    return max(scores, key=scores.get)


def run():
    data = load()
    (xv, yv), (x, y) = data["val"], data["test"]
    rows = []
    for model, predict in predictors().items():
        for fix in FIXES:
            p = tune(predict, xv, yv, fix)
            for c in TARGETS[fix]:
                for s in SEVERITIES:
                    xc = corrupt(x, c, s)
                    rows += [(model, fix, p, c, s, (predict(xc) == y).mean(), (predict(FIXES[fix](xc, p)) == y).mean())]
                    print(*rows[-1], flush=True)
    pd.DataFrame(rows, columns=["model", "fix", "param", "corruption", "severity", "before", "after"]).to_csv(MODELS.parent / "filters.csv", index=False)


if __name__ == "__main__":
    run()
