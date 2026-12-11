import cv2
import numpy as np


def gaussian_noise(x, s, rng):
    sigma = (10, 20, 35, 55, 80)[s - 1]
    return np.clip(x + rng.normal(0, sigma, x.shape), 0, 255).astype(np.uint8)


def salt_pepper(x, s, rng):
    p = (0.02, 0.05, 0.10, 0.18, 0.30)[s - 1]
    out = x.copy()
    r = rng.random(x.shape[:3])
    out[r < p / 2] = 0
    out[r > 1 - p / 2] = 255
    return out


def blur(x, s, rng):
    sigma = (0.8, 1.5, 2.5, 3.8, 5.5)[s - 1]
    return np.stack([cv2.GaussianBlur(img, (0, 0), sigma) for img in x])


def motion_blur(x, s, rng):
    k = (3, 5, 9, 13, 19)[s - 1]
    kernel = np.zeros((k, k))
    kernel[k // 2] = 1 / k
    return np.stack([cv2.filter2D(img, -1, kernel) for img in x])


def contrast(x, s, rng):
    alpha = (0.75, 0.55, 0.38, 0.25, 0.15)[s - 1]
    return np.clip(128 + alpha * (x.astype(np.float32) - 128), 0, 255).astype(np.uint8)


def night(x, s, rng):
    gamma = (1.3, 1.7, 2.2, 2.9, 3.8)[s - 1]
    lut = ((np.arange(256) / 255) ** gamma * 255).astype(np.uint8)
    return lut[x]


def jpeg(x, s, rng):
    q = (50, 30, 18, 10, 5)[s - 1]
    params = [cv2.IMWRITE_JPEG_QUALITY, q]
    return np.stack([cv2.imdecode(cv2.imencode(".jpg", img[:, :, ::-1], params)[1], cv2.IMREAD_COLOR)[:, :, ::-1] for img in x])


def sticker(x, s, rng):
    size = (8, 12, 17, 22, 28)[s - 1]
    out = x.copy()
    hi = x.shape[1] - 8 - size + 1
    for img in out:
        r, c = rng.integers(8, hi, 2)
        img[r : r + size, c : c + size] = rng.integers(0, 256, 3)
    return out


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "salt_pepper": salt_pepper,
    "blur": blur,
    "motion_blur": motion_blur,
    "contrast": contrast,
    "night": night,
    "jpeg": jpeg,
    "sticker": sticker,
}
SEVERITIES = range(1, 6)


def apply(x, name, severity, seed=0):
    return CORRUPTIONS[name](x, severity, np.random.default_rng(seed))
