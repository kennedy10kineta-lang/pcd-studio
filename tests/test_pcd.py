import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcd import color as C
from pcd import compression as CP
from pcd import edge as E
from pcd import filters as F
from pcd import geometry as G
from pcd import histogram as H
from pcd import pixel_ops as P
from pcd.samples import SAMPLES

rng = np.random.default_rng(0)
IMG = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
SHAPES = SAMPLES["Bentuk & Gradien"]()
GRAY = C.rgb_to_gray(SHAPES)


def test_gray_vs_opencv():
    ref = cv2.cvtColor(IMG, cv2.COLOR_RGB2GRAY)
    assert np.abs(C.rgb_to_gray(IMG).astype(int) - ref.astype(int)).max() <= 1


def test_hsv_vs_opencv():
    ref = cv2.cvtColor(IMG.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    h, s, v = C.rgb_to_hsv(IMG)
    assert np.allclose(h, ref[..., 0], atol=0.01) and np.allclose(s, ref[..., 1], atol=1e-4)
    assert np.allclose(v, ref[..., 2], atol=1e-4)


def test_hsv_roundtrip():
    h, s, v = C.rgb_to_hsv(IMG)
    assert np.abs(C.hsv_to_rgb(h, s, v).astype(int) - IMG.astype(int)).max() <= 1


def test_ycbcr_vs_opencv():
    ref = cv2.cvtColor(IMG, cv2.COLOR_RGB2YCrCb).astype(int)
    ycc = np.rint(C.rgb_to_ycbcr(IMG)).astype(int)
    assert np.abs(ycc[..., 0] - ref[..., 0]).max() <= 1
    assert np.abs(ycc[..., 1] - ref[..., 2]).max() <= 1
    assert np.abs(ycc[..., 2] - ref[..., 1]).max() <= 1
    assert np.abs(C.ycbcr_to_rgb(C.rgb_to_ycbcr(IMG)).astype(int) - IMG.astype(int)).max() <= 1


def test_otsu_vs_opencv():
    t = cv2.threshold(GRAY, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    assert abs(C.otsu_threshold(GRAY) - int(t)) <= 1


def test_arithmetic_clipping():
    a = np.full((4, 4), 200, np.uint8)
    b = np.full((4, 4), 100, np.uint8)
    assert (P.arithmetic(a, b, "add") == 255).all()
    assert (P.arithmetic(b, a, "sub") == 0).all()
    assert (P.arithmetic(b, a, "sub", absolute=True) == 100).all()
    assert P.arithmetic(a, 2.0, "div")[0, 0] == 100


def test_logic_truth_table():
    a = np.array([[0, 0, 255, 255]], np.uint8)
    b = np.array([[0, 255, 0, 255]], np.uint8)
    assert P.logic(a, b, "and").tolist() == [[0, 0, 0, 255]]
    assert P.logic(a, b, "or").tolist() == [[0, 255, 255, 255]]
    assert P.logic(a, b, "xor").tolist() == [[0, 255, 255, 0]]
    assert P.logic(a, None, "not").tolist() == [[255, 255, 0, 0]]


def test_negative_and_brightness():
    assert (P.negative(GRAY) == 255 - GRAY).all()
    assert P.brightness(np.array([[250]], np.uint8), 20)[0, 0] == 255


def test_adaptive_vs_opencv():
    ref = cv2.adaptiveThreshold(GRAY, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 8)
    ours = P.adaptive_threshold(GRAY, 31, 8, "mean")
    T = F.box_mean(GRAY.astype(np.float32), 31) - 8
    boundary = np.abs(GRAY.astype(np.float32) - T) <= 1
    assert not ((ref != ours) & ~boundary)[16:-16, 16:-16].any()


def test_box_and_gaussian_vs_opencv():
    g = GRAY.astype(np.float32)
    assert np.abs(F.box_mean(g, 9) - cv2.blur(g, (9, 9), borderType=cv2.BORDER_REFLECT_101)).max() < 0.01
    ref = cv2.GaussianBlur(g, (5, 5), 1.1, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(F.gaussian_blur(g, 5, 1.1) - ref).max() < 0.05


def test_sobel_vs_opencv():
    g = GRAY.astype(np.float32)
    ref = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    ours = F.convolve2d(g, E.KERNELS["Sobel"][0])
    assert np.abs(ref - ours).max() < 1e-3


def test_edge_methods_run_and_detect():
    for m in E.METHODS:
        r = E.detect(GRAY, m)
        assert r["mag"].shape == GRAY.shape and E.edge_map(r["mag"], 40).sum() > 100


def test_histogram_sum_and_cdf():
    h = H.hist(GRAY)
    assert h.sum() == GRAY.size and abs(H.normalize(h).sum() - 1) < 1e-9 and abs(H.cdf(h)[-1] - 1) < 1e-9


def test_stretch_fills_range():
    low = SAMPLES["Kontras Rendah (gelap)"]()
    out, _ = H.stretch(C.rgb_to_gray(low))
    assert out.min() == 0 and out.max() == 255


def test_match_identity_and_shift():
    assert np.array_equal(H.match(GRAY, GRAY), GRAY)
    dark = (GRAY // 3).astype(np.uint8)
    assert abs(H.match(dark, GRAY).mean() - GRAY.mean()) < 6


def test_geometry():
    t, _ = G.translate(GRAY, 10, 5, "nearest")
    assert np.array_equal(t[5:, 10:], GRAY[:-5, :-10]) and (t[:5] == 0).all()
    r0, _ = G.rotate(GRAY, 0, False, "nearest")
    assert np.array_equal(r0, GRAY)
    s1, _ = G.scale(GRAY, 1.0, 1.0, "bilinear")
    assert np.array_equal(s1, GRAY)
    assert np.array_equal(G.flip(G.flip(GRAY, "horizontal"), "horizontal"), GRAY)
    sq = GRAY[:100, :100]
    r90, _ = G.rotate(sq, 90, True, "nearest")
    assert r90.shape == sq.shape and np.array_equal(r90, np.rot90(sq))


def test_dct_quality():
    g = GRAY[:120, :160]
    assert CP.dct_compress(g, 95)["recon"].shape == g.shape
    from pcd.utils import psnr
    assert psnr(g, CP.dct_compress(g, 95)["recon"]) > 35
    assert psnr(g, CP.dct_compress(g, 10)["recon"]) < psnr(g, CP.dct_compress(g, 95)["recon"])


def test_lossless_roundtrip():
    g = GRAY[:80, :100]
    v, n = CP.rle_encode(g)
    assert np.array_equal(CP.rle_decode(v, n, g.shape), g)
    codes, bits = CP.huffman_encode(g)
    assert np.array_equal(CP.huffman_decode(bits, codes, g.shape), g)
    flat = np.full((8, 8), 5, np.uint8)
    c, b = CP.huffman_encode(flat)
    assert np.array_equal(CP.huffman_decode(b, c, flat.shape), flat)
