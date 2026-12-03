import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import CLASSES, SIZE

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Net(nn.Module):
    def __init__(self, body, size):
        super().__init__()
        self.body = body
        self.size = size
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate((x - self.mean) / self.std, size=self.size, mode="bilinear")
        return self.body(x)


def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


def small_cnn():
    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.Flatten(), nn.Dropout(0.5), nn.Linear(128 * (SIZE // 8) ** 2, len(CLASSES)))


BODIES = {
    "cnn": lambda: (small_cnn(), SIZE),
    "resnet18": lambda: (timm.create_model("resnet18", pretrained=True, num_classes=len(CLASSES)), 224),
    "vit": lambda: (timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=len(CLASSES)), 224),
    "vit_scratch": lambda: (timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=len(CLASSES)), 224),
}


def build(name):
    return Net(*BODIES[name]())
