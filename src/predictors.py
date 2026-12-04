from functools import partial

import joblib

from src import bovw, train
from src.dataset import MODELS

NETS = ["cnn", "resnet18", "vit", "vit_scratch"]


def predictors():
    return {"bovw": partial(bovw.predict, joblib.load(MODELS / "bovw.joblib"))} | {n: partial(train.predict, train.restore(n)) for n in NETS}
