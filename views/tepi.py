import time

import numpy as np
import pandas as pd
import streamlit as st

import config
from pcd import color as C
from pcd import edge as E
from pcd.ui import latex_matrix, show, theory

ANALISIS = """
| Aspek | Sobel | Prewitt | Roberts |
|---|---|---|---|
| Ukuran kernel | 3×3 | 3×3 | 2×2 |
| Pembobotan | baris/kolom tengah ×2 (1-2-1), mendekati penghalusan Gaussian | rata (1-1-1) | selisih dua diagonal |
| Respon arah | lebih isotropik (diagonal lebih seragam) | cukup baik | hanya 2 arah diagonal |
| Ketahanan noise | baik | baik, setara Sobel pada uji ini | paling rendah (tanpa penghalusan) |
| Ketebalan tepi | sedang | sedang | tipis dan tajam |
| Lokalisasi | baik | baik | tajam tetapi bergeser setengah piksel |
| Biaya hitung | rendah | rendah | paling rendah |

Catatan: ketahanan noise yang sebenarnya diukur lewat metrik **F1** di tabel atas (naikkan slider noise σ).
"""


def _latex_kernels(m):
    kx, ky = E.KERNELS[m]
    st.latex(f"G_x={latex_matrix(kx)}\\qquad G_y={latex_matrix(ky)}")


def _timed(fn, repeat=3):
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best * 1000


def render(a, b):
    digit, nama = config.fitur_pilihan()
    st.header("🧭 Pelacakan Tepi")
    st.caption(f"Fitur pilihan untuk NPM[9] = {digit} ({nama}). Pilih dua metode dari Sobel, Prewitt, "
               "dan Roberts, lalu bandingkan hasilnya.")
    theory("Gradien dan operator tepi", r"""
Tepi adalah perubahan intensitas yang tajam. Operator tepi memperkirakan **gradien** citra memakai dua kernel
(arah horizontal $G_x$ dan vertikal $G_y$), lalu menggabungkannya:
$$|G|=\sqrt{G_x^2+G_y^2},\qquad \theta=\arctan\!\left(\frac{G_y}{G_x}\right)$$
Piksel dianggap tepi bila $|G|>T$. Agar adil, magnitudo tiap metode dibagi **gain kernel**
(Sobel 4, Prewitt 3, Roberts 1), sehingga skalanya sebanding dan satu nilai $T$ bisa dipakai untuk keduanya.
""")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        m1 = c1.selectbox("Metode 1", E.METHODS, index=0, key="ed_m1")
        m2 = c2.selectbox("Metode 2", E.METHODS, index=1, key="ed_m2")
        blur = c3.selectbox("Pra-penghalusan Gaussian", [0, 3, 5], key="ed_blur",
                            format_func=lambda k: "Tanpa" if k == 0 else f"{k}×{k}")
        d1, d2, d3 = st.columns(3)
        mode = d1.radio("Ambang tepi", ["Manual", "Otsu (otomatis)"], horizontal=True, key="ed_tm")
        T = d2.slider("Nilai ambang T", 5, 250, 40, key="ed_T", disabled=mode.startswith("Otsu"))
        sigma = d3.slider("Noise Gaussian σ (uji ketahanan)", 0, 60, 0, key="ed_noise")
    if m1 == m2:
        st.warning("Pilih dua metode yang berbeda untuk dibandingkan.")
        return
    tmode = "otsu" if mode.startswith("Otsu") else "manual"

    gray = C.rgb_to_gray(a)
    work = E.add_noise(gray, sigma) if sigma > 0 else gray

    res = {}
    for m in (m1, m2):
        r, ms = _timed(lambda m=m: E.detect(work, m, blur))
        r["T"] = E.choose_threshold(r["mag"], tmode, T)
        r["edge"] = E.edge_map(r["mag"], r["T"])
        r["ms"] = ms
        if sigma > 0:
            clean = E.detect(gray, m, blur)
            ref = E.edge_map(clean["mag"], E.choose_threshold(clean["mag"], tmode, T))
            r["f1"] = E.f1_score(r["edge"], ref)
        res[m] = r

    st.subheader("Hasil per metode")
    for m in (m1, m2):
        r = res[m]
        st.markdown(f"**{m}** (kernel {E.KERNELS[m][0].shape[0]}×{E.KERNELS[m][0].shape[1]}, T = {r['T']:.0f})")
        show([("Gx (nilai mutlak)", E.to_u8(r["gx"])), ("Gy (nilai mutlak)", E.to_u8(r["gy"])),
              ("Magnitudo |G|", E.to_u8(r["mag"])), (f"Tepi biner: {m}", r["edge"].astype(np.uint8) * 255)],
             f"edge_{m}", dl=[3])
        with st.expander(f"Kernel {m}"):
            _latex_kernels(m)

    st.subheader("Perbandingan dua metode")
    e1, e2 = res[m1]["edge"], res[m2]["edge"]
    show([("Citra grayscale" + (f" + noise σ={sigma}" if sigma else ""), work),
          (f"Tepi {m1}", e1.astype(np.uint8) * 255), (f"Tepi {m2}", e2.astype(np.uint8) * 255),
          (f"Selisih: {m1} saja (merah), {m2} saja (biru), keduanya (putih)", E.diff_map(e1, e2))],
         "edge_cmp", dl=[3])

    n1, n2 = int(e1.sum()), int(e2.sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Kemiripan peta tepi (IoU)", f"{E.iou(e1, e2):.2f}")
    k2.metric(f"Tepi hanya di {m1}", f"{int((e1 & ~e2).sum()):,}")
    k3.metric(f"Tepi hanya di {m2}", f"{int((e2 & ~e1).sum()):,}")

    rows = {
        "Ambang T": [f"{res[m]['T']:.0f}" for m in (m1, m2)],
        "Jumlah piksel tepi": [f"{int(res[m]['edge'].sum()):,}" for m in (m1, m2)],
        "Piksel tepi (%)": [f"{res[m]['edge'].mean() * 100:.2f}" for m in (m1, m2)],
        "Rata-rata |G| pada piksel tepi": [
            f"{res[m]['mag'][res[m]['edge']].mean() if res[m]['edge'].any() else 0:.1f}" for m in (m1, m2)],
        "Waktu hitung (ms)": [f"{res[m]['ms']:.1f}" for m in (m1, m2)],
    }
    if sigma > 0:
        rows["Stabilitas noise: F1 terhadap tepi citra bersih"] = [f"{res[m]['f1']:.3f}" for m in (m1, m2)]
    st.dataframe(pd.DataFrame(rows, index=[m1, m2]).T)

    banyak = m1 if n1 >= n2 else m2
    sedikit = m2 if banyak == m1 else m1
    selisih = abs(n1 - n2) / max(min(n1, n2), 1) * 100
    kalimat = (f"**Kesimpulan otomatis:** pada pengaturan ini {banyak} menghasilkan {selisih:.1f}% lebih banyak "
               f"piksel tepi daripada {sedikit}, dengan IoU {E.iou(e1, e2):.2f}.")
    if sigma > 0:
        stabil = m1 if res[m1]["f1"] >= res[m2]["f1"] else m2
        kalimat += f" Pada noise σ = {sigma}, {stabil} lebih stabil (F1 lebih tinggi)."
    st.info(kalimat)
    with st.expander("Ringkasan karakteristik Sobel, Prewitt, dan Roberts"):
        st.markdown(ANALISIS)
