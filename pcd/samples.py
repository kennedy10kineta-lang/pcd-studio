from __future__ import annotations

import cv2
import numpy as np

from .utils import clip_u8

H, W = 420, 600


def _gradient() -> np.ndarray:
    t = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
    c0, c1 = np.array([30, 60, 160], np.float32), np.array([240, 150, 60], np.float32)
    img = np.repeat(c0 * (1 - t) + c1 * t, H, axis=0)
    shade = (0.70 + 0.30 * np.linspace(1, 0, H, dtype=np.float32))[:, None, None]
    return clip_u8(img * shade)


def shapes() -> np.ndarray:
    img = np.ascontiguousarray(_gradient())
    for y in range(40, H, 60):
        cv2.line(img, (0, y), (W, y), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(img, (150, 150), 80, (255, 215, 40), -1, cv2.LINE_AA)
    cv2.rectangle(img, (340, 70), (540, 210), (245, 245, 245), -1)
    cv2.rectangle(img, (360, 90), (520, 190), (30, 30, 30), 3)
    cv2.fillPoly(img, [np.array([[300, 380], [400, 250], [500, 380]])], (15, 110, 55))
    cv2.circle(img, (110, 330), 45, (200, 40, 60), -1, cv2.LINE_AA)
    cv2.circle(img, (110, 330), 45, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, "PENGOLAHAN CITRA", (150, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


def low_contrast() -> np.ndarray:
    return clip_u8(0.3 * shapes().astype(np.float32) + 60)


def noisy() -> np.ndarray:
    rng = np.random.default_rng(7)
    return clip_u8(shapes().astype(np.float32) + rng.normal(0, 25, (H, W, 3)))


def uneven_light() -> np.ndarray:
    img = np.full((H, W, 3), 225, np.uint8)
    for i, line in enumerate(["Pengolahan Citra Digital", "Adaptive Thresholding",
                              "Cahaya tidak merata", "Teks gelap, latar terang"]):
        cv2.putText(img, line, (30, 85 + i * 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (40, 40, 40), 2, cv2.LINE_AA)
    cv2.rectangle(img, (15, 15), (W - 15, H - 15), (60, 60, 60), 2)
    shade = np.linspace(1.0, 0.30, W, dtype=np.float32)[None, :, None]
    return clip_u8(img * shade)


def circle_mask() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    cv2.circle(img, (W // 2, H // 2), 170, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (20, 20), (170, 120), (255, 255, 255), -1)
    return img


def radial() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(xx - W / 2, yy - H / 2) / np.hypot(W / 2, H / 2)
    return clip_u8(np.dstack([255 * (1 - r), 255 * np.clip(4 * r * (1 - r), 0, 1), 255 * r]))


def checker() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    g = (((yy // 60) + (xx // 60)) % 2 * 255).astype(np.uint8)
    return np.dstack([g, g, g])


SAMPLES = {
    "Bentuk & Gradien": shapes,
    "Kontras Rendah (gelap)": low_contrast,
    "Berderau (noise σ=25)": noisy,
    "Cahaya Tidak Merata (teks)": uneven_light,
    "Lingkaran Putih (mask)": circle_mask,
    "Gradien Radial": radial,
    "Papan Catur": checker,
}
