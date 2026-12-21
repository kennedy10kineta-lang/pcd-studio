from __future__ import annotations

import numpy as np

from .utils import clip_u8


def rgb_to_gray(rgb: np.ndarray, method: str = "luminance") -> np.ndarray:
    f = rgb.astype(np.float32)
    if method == "average":
        g = f.mean(axis=2)
    else:
        g = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return clip_u8(g)


def otsu_threshold(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mt = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mt * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.argmax(np.nan_to_num(sigma_b)))


def threshold_binary(gray: np.ndarray, T: int) -> np.ndarray:
    return np.where(gray > T, 255, 0).astype(np.uint8)


def rgb_to_binary(rgb: np.ndarray, T: int = 127, method: str = "manual"):
    g = rgb_to_gray(rgb)
    if method == "otsu":
        T = otsu_threshold(g)
    return threshold_binary(g, T), int(T)


def rgb_to_hsv(rgb: np.ndarray):
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(axis=2), f.min(axis=2)
    d = mx - mn
    safe = np.where(d == 0, 1, d)
    h = np.select([d == 0, mx == r, mx == g],
                  [0.0, ((g - b) / safe) % 6, (b - r) / safe + 2],
                  default=(r - g) / safe + 4)
    h = (h * 60.0) % 360.0
    s = np.where(mx == 0, 0, d / np.where(mx == 0, 1, mx))
    return h.astype(np.float32), s.astype(np.float32), mx.astype(np.float32)


def hsv_to_rgb(h, s, v) -> np.ndarray:
    c = v * s
    hp = (h / 60.0) % 6
    x = c * (1 - np.abs(hp % 2 - 1))
    m = v - c
    z = np.zeros_like(h)
    cond = [hp < 1, hp < 2, hp < 3, hp < 4, hp < 5]
    r = np.select(cond, [c, x, z, z, x], default=c)
    g = np.select(cond, [x, c, c, x, z], default=z)
    b = np.select(cond, [z, z, x, c, c], default=x)
    return clip_u8(np.dstack([r + m, g + m, b + m]) * 255)


def hsv_channels_u8(h, s, v):
    return clip_u8(h / 360.0 * 255), clip_u8(s * 255), clip_u8(v * 255)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.dstack([y, cb, cr])


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return clip_u8(np.dstack([r, g, b]))
