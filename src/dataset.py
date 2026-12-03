from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data" / "gtsrb"
MODELS = Path(__file__).resolve().parent.parent / "results" / "models"
SIZE = 64
CLASSES = {
    1: "Tempo 30",
    2: "Tempo 50",
    4: "Tempo 70",
    5: "Tempo 80",
    14: "Stop",
    12: "Vorfahrtsstrasse",
    13: "Vorfahrt gewähren",
    15: "Fahrverbot",
}
NAMES = list(CLASSES.values())


def read(df):
    x = np.stack([cv2.resize(cv2.imread(str(ROOT / p))[:, :, ::-1], (SIZE, SIZE)) for p in df.Path])
    y = df.ClassId.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return x, y


def subset(csv):
    df = pd.read_csv(ROOT / csv)
    return df[df.ClassId.isin(CLASSES)]


def load(val_frac=0.2, seed=0):
    train, test = subset("Train.csv"), subset("Test.csv")
    track = train.ClassId.astype(str) + "_" + train.Path.str.split("_").str[1]
    rng = np.random.default_rng(seed)
    val_tracks = []
    for c in CLASSES:
        tracks = track[train.ClassId == c].unique()
        val_tracks.extend(rng.choice(tracks, round(len(tracks) * val_frac), replace=False))
    is_val = track.isin(val_tracks)
    return {"train": read(train[~is_val]), "val": read(train[is_val]), "test": read(test)}


if __name__ == "__main__":
    for split, (x, y) in load().items():
        print(split, x.shape, np.bincount(y, minlength=len(CLASSES)))
