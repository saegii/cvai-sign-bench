import sys

import torch
import torch.nn.functional as F

from src.dataset import MODELS, load
from src.nets import build

DEVICE = "mps"
BATCH = 128


def tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(tensor(x[i : i + BATCH]).to(DEVICE)).argmax(1).cpu() for i in range(0, len(x), BATCH)]).numpy()


def restore(name):
    model = build(name).to(DEVICE)
    model.load_state_dict(torch.load(MODELS / f"{name}.pt"))
    return model


def fit(name, data, epochs, lr):
    (x, y), (xv, yv) = data["train"], data["val"]
    xt, yt = tensor(x), torch.from_numpy(y)
    model = build(name).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr)
    best = 0
    MODELS.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(x)).split(BATCH):
            loss = F.cross_entropy(model(xt[i].to(DEVICE)), yt[i].to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        acc = (predict(model, xv) == yv).mean()
        print(f"{name} epoch {epoch + 1} loss={loss.item():.3f} val={acc:.3f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), MODELS / f"{name}.pt")
    return restore(name)


if __name__ == "__main__":
    name, epochs, lr = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    data = load()
    model = fit(name, data, epochs, lr)
    x, y = data["test"]
    print(f"{name} test={(predict(model, x) == y).mean():.3f}")
