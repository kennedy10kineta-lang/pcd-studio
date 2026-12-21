import pandas as pd
import streamlit as st

from pcd import color as C
from pcd import histogram as H
from pcd.ui import PALETTE, cdf_figure, hist_figure, pyplot, show, theory


def _rgb_series(img):
    return [("R", H.hist(img[..., 0]), PALETTE["R"]), ("G", H.hist(img[..., 1]), PALETTE["G"]),
            ("B", H.hist(img[..., 2]), PALETTE["B"])]


def render(a, b):
    st.header("📊 Histogram Citra")
    st.caption("Analisis histogram, Histogram Matching (Specification), dan Histogram Stretching.")
    t_an, t_mt, t_st = st.tabs(["Analisis Histogram", "Histogram Matching", "Histogram Stretching"])
    ga, gb = C.rgb_to_gray(a), C.rgb_to_gray(b)

    with t_an:
        theory("Analisis Histogram", r"""
Histogram $h(r_k)=n_k$ menghitung jumlah piksel dengan intensitas $r_k$.
**Histogram ternormalisasi** $p(r_k)=n_k/N$ adalah estimasi probabilitas intensitas (jumlahnya 1),
dan **CDF** $F(r_k)=\sum_{j\le k}p(r_j)$ menjadi dasar matching dan equalization.
Histogram sempit menandakan kontras rendah, histogram bergeser ke kiri menandakan citra gelap.
""")
        c0, c1 = st.columns([1, 2])
        with c0:
            st.image(a, caption="Citra A", width="stretch")
        with c1:
            r1 = st.columns(2)
            with r1[0]:
                pyplot(hist_figure([("Gray", H.hist(ga), PALETTE["gray"])], "Histogram Grayscale"))
            with r1[1]:
                pyplot(hist_figure(_rgb_series(a), "Histogram RGB"))
        r2 = st.columns(2)
        with r2[0]:
            pyplot(hist_figure([("p(r)", H.normalize(H.hist(ga)), PALETTE["amber"])],
                               "Histogram Ternormalisasi p(r)", ylabel="Probabilitas"))
        with r2[1]:
            pyplot(cdf_figure([("CDF grayscale", H.cdf(H.hist(ga)), PALETTE["gray"])]))
        rows = {"Gray": ga, "R": a[..., 0], "G": a[..., 1], "B": a[..., 2]}
        df = pd.DataFrame({k: H.stats(v) for k, v in rows.items()}).T.round(2)
        st.dataframe(df)

    with t_mt:
        theory("Histogram Matching (Specification)", r"""
Mengubah histogram citra sumber agar menyerupai histogram citra **referensi (Citra B)**.
Untuk tiap level $r$ dicari level $z$ sehingga $F_{\text{ref}}(z)\approx F_{\text{src}}(r)$:
$$z=F_{\text{ref}}^{-1}\big(F_{\text{src}}(r)\big)$$
Hasilnya berupa tabel pencarian (LUT) yang dipakai untuk memetakan ulang piksel.
Untuk citra berwarna, matching dilakukan **per kanal** (bisa menggeser keseimbangan warna).
""")
        mode = st.radio("Mode", ["Grayscale", "RGB (per kanal)"], horizontal=True, key="mt_mode")
        if mode == "Grayscale":
            src, ref = ga, gb
        else:
            src, ref = a, b
        res = H.match(src, ref)
        show([("Sumber (Citra A)", src), ("Referensi (Citra B)", ref), ("Hasil Matching", res)], "match")
        cols = st.columns(3)
        for col, (name, img) in zip(cols, [("Sumber", src), ("Referensi", ref), ("Hasil", res)]):
            with col:
                ser = _rgb_series(img) if img.ndim == 3 else [(name, H.hist(img), PALETTE["gray"])]
                pyplot(hist_figure(ser, f"Histogram {name}"))
        gres = res if res.ndim == 2 else C.rgb_to_gray(res)
        pyplot(cdf_figure([("Sumber", H.cdf(H.hist(ga)), PALETTE["gray"]),
                           ("Referensi", H.cdf(H.hist(gb)), PALETTE["B"]),
                           ("Hasil", H.cdf(H.hist(gres)), PALETTE["amber"])],
                          "CDF: hasil mengikuti kurva referensi"))

    with t_st:
        theory("Histogram Stretching", r"""
Peregangan kontras **linear** agar rentang intensitas memenuhi 0-255:
$$s=\frac{r-r_{\min}}{r_{\max}-r_{\min}}\times 255$$
Memakai persentil (misalnya 2%-98%) sebagai $r_{\min}$ dan $r_{\max}$ membuat hasil tahan terhadap
piksel pencilan. Coba citra contoh **Kontras Rendah (gelap)**.
""")
        c1, c2 = st.columns(2)
        mode = c1.radio("Mode", ["Grayscale", "RGB (per kanal)"], horizontal=True, key="st_mode")
        lo, hi = c2.slider("Persentil (bawah, atas)", 0.0, 100.0, (0.0, 100.0), 0.5, key="st_pct")
        src = ga if mode == "Grayscale" else a
        if hi - lo < 1:
            st.warning("Jarak persentil terlalu kecil. Lebarkan rentangnya.")
        else:
            res, lims = H.stretch(src, lo, hi)
            st.markdown("Batas yang dipakai (r_min, r_maks): " +
                        ", ".join(f"**{x:.0f}–{y:.0f}**" for x, y in lims))
            show([("Sebelum", src), ("Sesudah stretching", res)], "stretch", ncols=2)
            cols = st.columns(2)
            for col, (name, img) in zip(cols, [("Sebelum", src), ("Sesudah", res)]):
                with col:
                    ser = _rgb_series(img) if img.ndim == 3 else [(name, H.hist(img), PALETTE["gray"])]
                    pyplot(hist_figure(ser, f"Histogram {name}"))
