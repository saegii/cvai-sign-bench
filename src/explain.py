import cv2
import torch
import torch.nn.functional as F

from src.dataset import SIZE
from src.train import DEVICE, tensor

SIFT = cv2.SIFT_create()
SCALE = 4


def keypoints(img):
    big = cv2.resize(img, (SIZE * SCALE, SIZE * SCALE), interpolation=cv2.INTER_CUBIC)
    found = SIFT.detect(cv2.cvtColor(big, cv2.COLOR_RGB2GRAY))
    return cv2.drawKeypoints(big, found, None, (255, 0, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS), len(found)


def upscale(m):
    m = F.interpolate(m[None, None], size=SIZE, mode="bilinear")[0, 0]
    return ((m - m.min()) / (m.max() - m.min())).cpu().numpy()


def attention(model, img):
    attn = model.body.blocks[-1].attn
    attn.fused_attn = False
    store = []
    handle = attn.attn_drop.register_forward_hook(lambda m, i, o: store.append(o))
    model.eval()
    with torch.no_grad():
        model(tensor(img[None]).to(DEVICE))
    handle.remove()
    side = int((store[0].shape[-1] - 1) ** 0.5)
    return upscale(store[0][0, :, 0, 1:].mean(0).view(side, side))


def gradcam(model, img, layer):
    store = []
    handle = layer.register_forward_hook(lambda m, i, o: store.append(o))
    model.eval()
    logits = model(tensor(img[None]).to(DEVICE))
    handle.remove()
    grad = torch.autograd.grad(logits[0].max(), store[0])[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * store[0]).sum(1))[0]
    return upscale(cam.detach())
