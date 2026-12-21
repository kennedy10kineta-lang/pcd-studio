import streamlit as st

from pcd import color as C
from pcd import pixel_ops as P
from pcd.histogram import hist
from pcd.ui import PALETTE, hist_figure, pyplot, show, theory
from pcd.utils import match_size


def render(a, b):
    st.header("🧮 Operasi Piksel")
    st.caption("Aritmetika, Logika, Intensitas, dan Ambang. Operand kedua = Citra B (sidebar).")
    b = match_size(b, a)
    t_ar, t_lo, t_in, t_th = st.tabs(["Aritmetika", "Logika", "Intensitas", "Ambang (Thresholding)"])

    with t_ar:
        theory("Operasi Aritmetika", r"""
Dikerjakan **piksel demi piksel** pada posisi yang sama, hasil dipotong (*clipping*) ke 0-255.

| Operasi | Rumus | Kegunaan |
|---|---|---|
| Penjumlahan | $C=\mathrm{clip}(A+B)$ | blending, menambah kecerahan |
| Pengurangan | $C=\mathrm{clip}(A-B)$ atau $\lvert A-B\rvert$ | mendeteksi perbedaan antar citra |
| Perkalian | $C=\mathrm{clip}(A\cdot B/255)$ | masking, modulasi kecerahan |
| Pembagian | $C=\mathrm{clip}\!\left(\dfrac{A}{B+1}\cdot k\right)$ | koreksi iluminasi (+1 menghindari bagi nol) |
""")
        ops = {"Penjumlahan": ("add", "+"), "Pengurangan": ("sub", "−"),
               "Perkalian": ("mul", "×"), "Pembagian": ("div", "÷")}
        c1, c2 = st.columns(2)
        op_name = c1.radio("Operasi", list(ops), horizontal=True, key="ar_op")
        mode = c2.radio("Operand kedua", ["Citra B", "Konstanta"], horizontal=True, key="ar_mode")
        op, sym = ops[op_name]
        absolute, k = False, 128
        if op == "sub":
            absolute = st.checkbox("Pakai selisih mutlak |A − B|", key="ar_abs")
        if op == "div" and mode == "Citra B":
            k = st.slider("Faktor skala k", 16, 255, 128, key="ar_k")
        if mode == "Konstanta":
            if op in ("add", "sub"):
                c = float(st.slider("Konstanta c", 0, 255, 80, key="ar_c_int"))
            else:
                c = float(st.slider("Konstanta c", 0.1, 5.0, 1.5, 0.1, key="ar_c_flt"))
            res = P.arithmetic(a, c, op, k, absolute)
            show([("Citra A", a), (f"A {sym} {c:g}", res)], "arit", ncols=3)
        else:
            res = P.arithmetic(a, b, op, k, absolute)
            show([("Citra A", a), ("Citra B", b), (f"Hasil: {op_name}", res)], "arit")

    with t_lo:
        theory("Operasi Logika", r"""
Operasi **bitwise** pada representasi biner tiap piksel. Paling bermakna pada citra biner
(0 = hitam, 255 = putih): **AND** = irisan, **OR** = gabungan, **XOR** = hanya salah satu putih,
**NOT** = kebalikan (komplemen).

| A | B | AND | OR | XOR | NOT A |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 1 |
| 0 | 1 | 0 | 1 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 | 0 |
| 1 | 1 | 1 | 1 | 0 | 0 |
""")
        c1, c2 = st.columns(2)
        op = c1.radio("Operasi", ["AND", "OR", "XOR", "NOT"], horizontal=True, key="lo_op")
        dom = c2.radio("Domain citra", ["Biner (Otsu)", "Grayscale (bitwise 8-bit)", "RGB (per kanal)"],
                       key="lo_dom", horizontal=True)
        if dom.startswith("Biner"):
            ga, gb = C.rgb_to_gray(a), C.rgb_to_gray(b)
            A, B = C.threshold_binary(ga, C.otsu_threshold(ga)), C.threshold_binary(gb, C.otsu_threshold(gb))
        elif dom.startswith("Gray"):
            A, B = C.rgb_to_gray(a), C.rgb_to_gray(b)
        else:
            A, B = a, b
        if op == "NOT":
            show([("Citra A", A), ("NOT A", P.logic(A, None, "not"))], "logic", ncols=3)
        else:
            show([("Citra A", A), ("Citra B", B), (f"A {op} B", P.logic(A, B, op.lower()))], "logic")

    with t_in:
        theory("Operasi Intensitas", r"""
Transformasi titik $s=T(r)$ yang bergantung hanya pada nilai piksel itu sendiri:

- **Brightness**: $s=r+\beta$ (menggeser seluruh histogram)
- **Contrast**: $s=\alpha\,(r-128)+128$ (meregangkan/menekan histogram terhadap titik tengah 128)
- **Image Negative**: $s=255-r$ (membalik intensitas)
""")
        c1, c2 = st.columns(2)
        beta = c1.slider("Brightness β", -150, 150, 60, key="in_b")
        alpha = c2.slider("Contrast α", 0.2, 3.0, 1.6, 0.1, key="in_c")
        show([("Citra asli", a), (f"Brightness (β = {beta:+d})", P.brightness(a, beta)),
              (f"Contrast (α = {alpha:.1f})", P.contrast(a, alpha)), ("Image Negative", P.negative(a))],
             "intens", dl=[1, 2, 3])
        gx = C.rgb_to_gray(a)
        cols = st.columns(3)
        for col, (name, img) in zip(cols, [("Brightness", P.brightness(gx, beta)),
                                           ("Contrast", P.contrast(gx, alpha)),
                                           ("Negative", P.negative(gx))]):
            with col:
                pyplot(hist_figure([("Asli", hist(gx), PALETTE["gray"]), (name, hist(img), PALETTE["amber"])],
                                   f"Histogram: {name}"))

    with t_th:
        theory("Thresholding Global dan Adaptive", r"""
- **Global**: satu ambang $T$ untuk seluruh citra (manual atau **Otsu**). Cepat, tetapi gagal bila
  pencahayaan tidak merata.
- **Adaptive**: ambang dihitung **per piksel** dari lingkungan lokalnya:
  $$T(x,y)=\mu_{\text{lokal}}(x,y)-C,\qquad b(x,y)=255\ \text{jika}\ I(x,y)>T(x,y)$$
  $\mu_{\text{lokal}}$ berupa rata-rata (*mean*) atau rata-rata berbobot Gaussian pada blok $n\times n$.

Coba citra contoh **Cahaya Tidak Merata (teks)**: global gagal di sisi gelap, adaptive tetap berhasil.
""")
        g = C.rgb_to_gray(a)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Global thresholding**")
            gm = st.radio("Metode global", ["Manual", "Otsu"], horizontal=True, key="th_g")
            T = st.slider("Ambang T", 0, 255, 127, key="th_T", disabled=(gm == "Otsu"))
        with c2:
            st.markdown("**Adaptive thresholding**")
            am = st.radio("Metode lokal", ["Mean", "Gaussian"], horizontal=True, key="th_a")
            block = st.slider("Ukuran blok (ganjil)", 3, 101, 31, 2, key="th_blk")
            Cc = st.slider("Konstanta C", 0, 30, 8, key="th_C")
        gb, T_used = P.global_threshold(g, "otsu" if gm == "Otsu" else "manual", T)
        ab = P.adaptive_threshold(g, block, Cc, am.lower())
        show([("Grayscale", g), (f"Global (T = {T_used})", gb),
              (f"Adaptive {am} (blok {block}, C = {Cc})", ab)], "thresh", dl=[1, 2])
