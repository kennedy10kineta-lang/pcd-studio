from __future__ import annotations

import numpy as np

from .utils import clip_u8


def hist(channel: np.ndarray) -> np.ndarray:
    return np.bincount(channel.ravel(), minlength=256)


def normalize(h: np.ndarray) -> np.ndarray:
    return h / h.sum()


def cdf(h: np.ndarray) -> np.ndarray:
    return np.cumsum(h) / h.sum()


def entropy(h: np.ndarray) -> float:
    p = normalize(h)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def stats(channel: np.ndarray) -> dict:
    return {"Rata-rata": float(channel.mean()), "Std. deviasi": float(channel.std()),
            "Min": int(channel.min()), "Maks": int(channel.max()),
            "Entropi (bit)": entropy(hist(channel))}


def stretch(img: np.ndarray, p_low: float = 0.0, p_high: float = 100.0):
    arr = img.astype(np.float32)
    chans = [arr] if arr.ndim == 2 else [arr[..., i] for i in range(arr.shape[2])]
    outs, limits = [], []
    for ch in chans:
        lo, hi = np.percentile(ch, [p_low, p_high])
        if hi - lo < 1e-6:
            outs.append(ch)
        else:
            outs.append((ch - lo) / (hi - lo) * 255.0)
        limits.append((float(lo), float(hi)))
    out = outs[0] if arr.ndim == 2 else np.dstack(outs)
    return clip_u8(out), limits


def match_channel(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    s_cdf, r_cdf = cdf(hist(src)), cdf(hist(ref))
    lut = np.searchsorted(r_cdf, s_cdf, side="left").clip(0, 255).astype(np.uint8)
    return lut[src]


def match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if src.ndim == 2:
        return match_channel(src, ref if ref.ndim == 2 else ref[..., 0])
    return np.dstack([match_channel(src[..., i], ref[..., i]) for i in range(3)])
