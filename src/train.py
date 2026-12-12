import sys

import numpy as np
import torch
import torch.nn.functional as F

from src.corruptions import CORRUPTIONS
from src.dataset import MODELS, load
from src.nets import build

DEVICE = "mps"
BATCH = 128
AUG = ("gaussian_noise", "blur", "contrast", "night")


def tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255


def augment(x, rng):
    out = x.copy()
    kind = rng.integers(0, len(AUG) * 2, len(x))
    sev = rng.integers(1, 5, len(x))
    for k, name in enumerate(AUG):
        for s in range(1, 5):
            m = (kind == k) & (sev == s)
            if m.any():
                out[m] = CORRUPTIONS[name](out[m], s, rng)
    return out


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(tensor(x[i : i + BATCH]).to(DEVICE)).argmax(1).cpu() for i in range(0, len(x), BATCH)]).numpy()


def restore(name, weights=None):
    model = build(name).to(DEVICE)
    model.load_state_dict(torch.load(MODELS / f"{weights or name}.pt"))
    return model


def fit(name, data, epochs, lr, aug=False):
    (x, y), (xv, yv) = data["train"], data["val"]
    yt = torch.from_numpy(y)
    xv_eval = augment(xv, np.random.default_rng(0)) if aug else xv
    rng = np.random.default_rng(0)
    tag = f"{name}_aug" if aug else name
    model = build(name).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr)
    best = 0
    MODELS.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        xt = tensor(augment(x, rng) if aug else x)
        model.train()
        for i in torch.randperm(len(x)).split(BATCH):
            loss = F.cross_entropy(model(xt[i].to(DEVICE)), yt[i].to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        acc = (predict(model, xv_eval) == yv).mean()
        print(f"{tag} epoch {epoch + 1} loss={loss.item():.3f} val={acc:.3f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), MODELS / f"{tag}.pt")
    return restore(name, tag)


if __name__ == "__main__":
    name, epochs, lr = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    aug = "--aug" in sys.argv
    data = load()
    model = fit(name, data, epochs, lr, aug=aug)
    x, y = data["test"]
    print(f"{name}{'_aug' if aug else ''} test={(predict(model, x) == y).mean():.3f}")
