from __future__ import annotations

import heapq
import io

import numpy as np
from PIL import Image

from .utils import clip_u8

Q50 = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], np.float32)


def dct_matrix(n: int = 8) -> np.ndarray:
    k, i = np.mgrid[0:n, 0:n]
    C = np.sqrt(2 / n) * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    C[0] /= np.sqrt(2)
    return C.astype(np.float32)


def quant_matrix(quality: int) -> np.ndarray:
    q = int(np.clip(quality, 1, 100))
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((Q50 * s + 50) / 100), 1, 255).astype(np.float32)


def dct_compress(gray: np.ndarray, quality: int = 50) -> dict:
    h, w = gray.shape
    H, W = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    p = np.pad(gray.astype(np.float32), ((0, H - h), (0, W - w)), mode="edge") - 128
    blocks = p.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)
    C, Q = dct_matrix(8), quant_matrix(quality)
    coef = C @ blocks @ C.T
    quant = np.rint(coef / Q)
    rec = C.T @ (quant * Q) @ C
    rec = rec.transpose(0, 2, 1, 3).reshape(H, W)[:h, :w] + 128
    return {"recon": clip_u8(rec), "coef": coef, "quant": quant, "Q": Q}


def entropy_size_bytes(q: np.ndarray) -> float:
    _, counts = np.unique(q, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum() * q.size / 8)


def jpeg_pillow(gray: np.ndarray, quality: int):
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="JPEG", quality=int(quality))
    size = buf.tell()
    buf.seek(0)
    return size, np.array(Image.open(buf).convert("L"))


def png_size(gray: np.ndarray) -> int:
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="PNG", optimize=True)
    return buf.tell()


def rle_encode(gray: np.ndarray):
    flat = gray.ravel()
    change = np.flatnonzero(np.diff(flat)) + 1
    starts = np.r_[0, change]
    lengths = np.r_[change, flat.size] - starts
    vals, lens = [], []
    for v, n in zip(flat[starts].tolist(), lengths.tolist()):
        while n > 255:
            vals.append(v)
            lens.append(255)
            n -= 255
        vals.append(v)
        lens.append(n)
    return np.array(vals, np.uint8), np.array(lens, np.int64)


def rle_decode(vals: np.ndarray, lens: np.ndarray, shape) -> np.ndarray:
    return np.repeat(vals, lens).reshape(shape).astype(np.uint8)


def huffman_encode(gray: np.ndarray):
    flat = gray.ravel()
    freq = np.bincount(flat, minlength=256)
    heap = [(int(f), s, s) for s, f in enumerate(freq) if f > 0]
    heapq.heapify(heap)
    codes: dict[int, str] = {}
    if len(heap) == 1:
        codes[heap[0][2]] = "0"
    else:
        uid = 256
        while len(heap) > 1:
            f1, _, n1 = heapq.heappop(heap)
            f2, _, n2 = heapq.heappop(heap)
            heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
            uid += 1

        def walk(node, prefix):
            if isinstance(node, tuple):
                walk(node[0], prefix + "0")
                walk(node[1], prefix + "1")
            else:
                codes[node] = prefix

        walk(heap[0][2], "")
    bits = "".join(codes[v] for v in flat.tolist())
    return codes, bits


def huffman_decode(bits: str, codes: dict, shape) -> np.ndarray:
    inv = {c: s for s, c in codes.items()}
    out, cur = [], ""
    for ch in bits:
        cur += ch
        if cur in inv:
            out.append(inv[cur])
            cur = ""
    return np.array(out, np.uint8).reshape(shape)
