import numpy as np
import streamlit as st

from pcd import geometry as G
from pcd.ui import latex_matrix, show, theory


def _matrix(M):
    st.latex(r"\begin{bmatrix}x'\\y'\end{bmatrix}=" + latex_matrix(M) +
             r"\begin{bmatrix}x\\y\\1\end{bmatrix}")


def render(a, b):
    st.header("📐 Transformasi Geometri")
    st.caption("Translasi, Rotasi, Scaling, dan Flipping memakai pemetaan terbalik dan interpolasi.")
    h, w = a.shape[:2]
    theory("Pemetaan terbalik dan interpolasi", r"""
Transformasi affine ditulis $\begin{bmatrix}x'\\y'\end{bmatrix}=M\begin{bmatrix}x\\y\\1\end{bmatrix}$.
Aplikasi ini memakai **inverse mapping**: setiap piksel *tujuan* dipetakan balik ke koordinat *sumber*,
sehingga tidak ada lubang pada hasil. Karena koordinat sumber bisa pecahan, dipakai interpolasi:
**Nearest neighbor** (cepat, tepi bergerigi) atau **Bilinear** (rata-rata 4 tetangga, lebih halus).
""")
    interp_name = st.radio("Interpolasi", ["Bilinear", "Nearest neighbor"], horizontal=True, key="g_interp")
    interp = "bilinear" if interp_name == "Bilinear" else "nearest"
    t_tr, t_ro, t_sc, t_fl = st.tabs(["Translasi", "Rotasi", "Scaling", "Flipping"])

    with t_tr:
        st.markdown(r"Pergeseran: $x'=x+t_x,\ y'=y+t_y$")
        c1, c2 = st.columns(2)
        tx = c1.slider("Geser X (piksel)", -w, w, 80, key="tr_x")
        ty = c2.slider("Geser Y (piksel)", -h, h, 40, key="tr_y")
        res, M = G.translate(a, tx, ty, interp)
        show([("Citra asli", a), (f"Translasi ({tx}, {ty})", res)], "trans", ncols=2)
        _matrix(M)

    with t_ro:
        st.markdown(r"Rotasi terhadap pusat citra, sudut $\theta$ (positif = berlawanan arah jarum jam).")
        c1, c2 = st.columns(2)
        ang = c1.slider("Sudut θ (derajat)", -180, 180, 30, key="ro_a")
        exp = c2.checkbox("Perluas kanvas agar tidak terpotong", value=True, key="ro_e")
        res, M = G.rotate(a, ang, exp, interp)
        show([("Citra asli", a), (f"Rotasi {ang}° ({res.shape[1]}×{res.shape[0]} px)", res)], "rot", ncols=2)
        _matrix(M)

    with t_sc:
        st.markdown(r"Skala: $x'=s_x x,\ y'=s_y y$ ($s>1$ memperbesar, $s<1$ memperkecil).")
        c1, c2, c3 = st.columns(3)
        lock = c3.checkbox("Kunci rasio (sy = sx)", value=True, key="sc_lock")
        sx = c1.slider("Skala X (sx)", 0.2, 2.5, 1.5, 0.1, key="sc_x")
        sy = c2.slider("Skala Y (sy)", 0.2, 2.5, 1.5, 0.1, key="sc_y", disabled=lock)
        sy = sx if lock else sy
        res, M = G.scale(a, sx, sy, interp)
        show([(f"Citra asli ({w}×{h} px)", a), (f"Scaling ({res.shape[1]}×{res.shape[0]} px)", res)],
             "scale", ncols=2)
        _matrix(M)

    with t_fl:
        st.markdown(r"Pencerminan: horizontal $x'=w-1-x$, vertikal $y'=h-1-y$.")
        name = st.radio("Arah", ["Horizontal", "Vertikal", "Horizontal + Vertikal"], horizontal=True, key="fl_m")
        mode = {"Horizontal": "horizontal", "Vertikal": "vertical", "Horizontal + Vertikal": "both"}[name]
        res = G.flip(a, mode)
        show([("Citra asli", a), (f"Flip {name}", res)], "flip", ncols=2)
        _matrix(G.flip_matrix(w, h, mode))
