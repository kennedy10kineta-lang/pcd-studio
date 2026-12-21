from __future__ import annotations

import numpy as np

from .color import otsu_threshold
from .filters import convolve2d, gaussian_blur
from .utils import clip_u8

METHODS = ["Sobel", "Prewitt", "Roberts"]

KERNELS = {
    "Sobel": (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
              np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])),
    "Prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),
                np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])),
    "Roberts": (np.array([[1, 0], [0, -1]]),
                np.array([[0, 1], [-1, 0]])),
}
GAIN = {"Sobel": 4.0, "Prewitt": 3.0, "Roberts": 1.0}


def add_noise(gray: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return clip_u8(gray.astype(np.float32) + rng.normal(0, sigma, gray.shape))


def detect(gray: np.ndarray, method: str, blur: int = 0) -> dict:
    g = gray.astype(np.float32)
    if blur:
        g = gaussian_blur(g, blur)
    kx, ky = KERNELS[method]
    gx = convolve2d(g, kx) / GAIN[method]
    gy = convolve2d(g, ky) / GAIN[method]
    return {"gx": gx, "gy": gy, "mag": np.hypot(gx, gy),
            "angle": np.degrees(np.arctan2(gy, gx))}


def choose_threshold(mag: np.ndarray, mode: str, T: float) -> float:
    return float(otsu_threshold(clip_u8(mag))) if mode == "otsu" else float(T)


def edge_map(mag: np.ndarray, T: float) -> np.ndarray:
    return np.clip(mag, 0, 255) > T


def to_u8(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    top = max(float(np.percentile(a, 99.5)), 1e-6)
    return clip_u8(a / top * 255)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def f1_score(pred: np.ndarray, ref: np.ndarray) -> float:
    tp, fp, fn = (pred & ref).sum(), (pred & ~ref).sum(), (~pred & ref).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def diff_map(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    out = np.empty(e1.shape + (3,), np.uint8)
    out[:] = (22, 26, 36)
    out[e1 & e2] = (255, 255, 255)
    out[e1 & ~e2] = (229, 72, 77)
    out[~e1 & e2] = (62, 99, 221)
    return out
