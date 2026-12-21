from __future__ import annotations

import numpy as np


def convolve2d(img: np.ndarray, kernel, border: str = "reflect") -> np.ndarray:
    k = np.asarray(kernel, dtype=np.float32)
    f = img.astype(np.float32)
    kh, kw = k.shape
    ay = kh // 2 if kh % 2 else 0
    ax = kw // 2 if kw % 2 else 0
    pad = [(ay, kh - 1 - ay), (ax, kw - 1 - ax)] + [(0, 0)] * (f.ndim - 2)
    p = np.pad(f, pad, mode=border)
    h, w = f.shape[:2]
    out = np.zeros_like(f)
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0:
                out += k[i, j] * p[i:i + h, j:j + w]
    return out


def gaussian_kernel1d(ksize: int, sigma: float | None = None) -> np.ndarray:
    if sigma is None or sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    ax = np.arange(ksize, dtype=np.float32) - (ksize - 1) / 2
    k = np.exp(-(ax**2) / (2 * sigma**2))
    return (k / k.sum()).astype(np.float32)


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float | None = None) -> np.ndarray:
    k = gaussian_kernel1d(ksize, sigma)
    return convolve2d(convolve2d(img, k[None, :]), k[:, None])


def box_mean(img: np.ndarray, ksize: int) -> np.ndarray:
    f = img.astype(np.float64)
    r = ksize // 2
    p = np.pad(f, ((r, r), (r, r)), mode="reflect")
    c = np.pad(np.cumsum(np.cumsum(p, 0), 1), ((1, 0), (1, 0)))
    h, w = f.shape
    s = (c[ksize:ksize + h, ksize:ksize + w] - c[0:h, ksize:ksize + w]
         - c[ksize:ksize + h, 0:w] + c[0:h, 0:w])
    return (s / (ksize * ksize)).astype(np.float32)
