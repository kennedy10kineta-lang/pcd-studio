from __future__ import annotations

import numpy as np

from .color import otsu_threshold
from .filters import box_mean, gaussian_blur
from .utils import clip_u8


def arithmetic(a, b, op: str, k: float = 128.0, absolute: bool = False) -> np.ndarray:
    A = a.astype(np.float32)
    scalar = np.isscalar(b)
    B = np.float32(b) if scalar else b.astype(np.float32)
    if op == "add":
        r = A + B
    elif op == "sub":
        r = np.abs(A - B) if absolute else A - B
    elif op == "mul":
        r = A * B if scalar else A * B / 255.0
    elif op == "div":
        r = A / max(float(B), 1e-3) if scalar else A / (B + 1.0) * k
    else:
        raise ValueError(f"operasi tidak dikenal: {op}")
    return clip_u8(r)


def logic(a: np.ndarray, b: np.ndarray | None, op: str) -> np.ndarray:
    if op == "not":
        return np.bitwise_not(a)
    if op == "and":
        return np.bitwise_and(a, b)
    if op == "or":
        return np.bitwise_or(a, b)
    if op == "xor":
        return np.bitwise_xor(a, b)
    raise ValueError(f"operasi tidak dikenal: {op}")


def brightness(img: np.ndarray, beta: float) -> np.ndarray:
    return clip_u8(img.astype(np.float32) + beta)


def contrast(img: np.ndarray, alpha: float, pivot: float = 128.0) -> np.ndarray:
    return clip_u8(alpha * (img.astype(np.float32) - pivot) + pivot)


def negative(img: np.ndarray) -> np.ndarray:
    return 255 - img


def global_threshold(gray: np.ndarray, method: str = "manual", T: int = 127):
    if method == "otsu":
        T = otsu_threshold(gray)
    return np.where(gray > T, 255, 0).astype(np.uint8), int(T)


def adaptive_threshold(gray: np.ndarray, block: int = 31, C: float = 8, method: str = "mean") -> np.ndarray:
    g = gray.astype(np.float32)
    local = box_mean(g, block) if method == "mean" else gaussian_blur(g, block)
    return np.where(g > local - C, 255, 0).astype(np.uint8)
