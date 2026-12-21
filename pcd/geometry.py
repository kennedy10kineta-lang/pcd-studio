from __future__ import annotations

import numpy as np

from .utils import clip_u8


def warp_affine(img, M, out_hw=None, interp: str = "bilinear", fill: float = 0) -> np.ndarray:
    h, w = img.shape[:2]
    H, W = out_hw or (h, w)
    inv = np.linalg.inv(np.vstack([np.asarray(M, float), [0, 0, 1]]))
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
    sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
    out = np.full((H, W) + img.shape[2:], fill, dtype=np.float32)
    f = img.astype(np.float32)
    if interp == "nearest":
        xi, yi = np.rint(sx).astype(int), np.rint(sy).astype(int)
        v = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        out[v] = f[yi[v], xi[v]]
    else:
        v = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        x0 = np.clip(np.floor(sx).astype(int), 0, w - 1)
        y0 = np.clip(np.floor(sy).astype(int), 0, h - 1)
        x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
        dx, dy = (sx - x0)[v], (sy - y0)[v]
        if img.ndim == 3:
            dx, dy = dx[:, None], dy[:, None]
        a, b, c, d = y0[v], y1[v], x0[v], x1[v]
        top = f[a, c] * (1 - dx) + f[a, d] * dx
        bot = f[b, c] * (1 - dx) + f[b, d] * dx
        out[v] = top * (1 - dy) + bot * dy
    return clip_u8(out)


def translate(img, tx: float, ty: float, interp: str = "bilinear"):
    M = np.array([[1, 0, tx], [0, 1, ty]], float)
    return warp_affine(img, M, None, interp), M


def rotation_matrix(angle_deg: float, center) -> np.ndarray:
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    cx, cy = center
    return np.array([[c, s, cx - c * cx - s * cy], [-s, c, cy + s * cx - c * cy]], float)


def rotate(img, angle: float, expand: bool = True, interp: str = "bilinear"):
    h, w = img.shape[:2]
    M = rotation_matrix(angle, ((w - 1) / 2, (h - 1) / 2))
    if not expand:
        return warp_affine(img, M, None, interp), M
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], float).T
    pts = M @ corners
    (minx, miny), (maxx, maxy) = pts.min(axis=1), pts.max(axis=1)
    W, H = int(np.ceil(maxx - minx)) + 1, int(np.ceil(maxy - miny)) + 1
    M = M.copy()
    M[0, 2] -= minx
    M[1, 2] -= miny
    return warp_affine(img, M, (H, W), interp), M


def scale(img, sx: float, sy: float, interp: str = "bilinear"):
    h, w = img.shape[:2]
    W, H = max(1, int(round(w * sx))), max(1, int(round(h * sy)))
    ex, ey = W / w, H / h
    M = np.array([[ex, 0, 0.5 * ex - 0.5], [0, ey, 0.5 * ey - 0.5]], float)
    return warp_affine(img, M, (H, W), interp), M


def flip(img: np.ndarray, mode: str) -> np.ndarray:
    if mode == "horizontal":
        return np.ascontiguousarray(img[:, ::-1])
    if mode == "vertical":
        return np.ascontiguousarray(img[::-1])
    return np.ascontiguousarray(img[::-1, ::-1])


def flip_matrix(w: int, h: int, mode: str) -> np.ndarray:
    fx = -1 if mode in ("horizontal", "both") else 1
    fy = -1 if mode in ("vertical", "both") else 1
    return np.array([[fx, 0, (w - 1) if fx < 0 else 0], [0, fy, (h - 1) if fy < 0 else 0]], float)
