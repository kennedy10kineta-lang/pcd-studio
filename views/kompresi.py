import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from pcd import color as C
from pcd import compression as CP
from pcd.ui import PALETTE, pyplot, show, theory
from pcd.utils import limit_size, psnr

MAX_SIDE = 256


@st.cache_data(show_spinner="Menghitung RLE dan Huffman...")
def lossless_stats(gray: np.ndarray) -> dict:
    vals, lens = CP.rle_encode(gray)
    rle_ok = bool(np.array_equal(CP.rle_decode(vals, lens, gray.shape), gray))
    codes, bits = CP.huffman_encode(gray)
    huff_ok = bool(np.array_equal(CP.huffman_decode(bits, codes, gray.shape), gray))
    return {"rle_size": 2 * len(vals), "rle_runs": len(vals), "rle_ok": rle_ok,
            "huff_size": (len(bits) + 7) // 8 + 2 * len(codes), "huff_bits": len(bits),
            "huff_syms": len(codes), "huff_ok": huff_ok}


def render(a, b):
    st.header("🗜️ Pemampatan Citra (Bonus)")
    st.caption("Bandingkan metode lossy (JPEG: DCT + Quantization) dengan lossless (RLE dan Huffman).")
    theory("Lossy vs Lossless", r"""
- **Lossy (JPEG)**: citra dibagi blok 8×8, tiap blok ditransformasi **DCT** ke domain frekuensi, lalu
  koefisien **dikuantisasi** (dibagi tabel $Q$ dan dibulatkan). Energi menumpuk di frekuensi rendah, sehingga
  frekuensi tinggi menjadi 0 dan mudah dimampatkan. Informasi **hilang** (diukur dengan PSNR).
  $$F(u,v)=\tfrac14 C_uC_v\sum_{x,y}f(x,y)\cos\tfrac{(2x+1)u\pi}{16}\cos\tfrac{(2y+1)v\pi}{16}$$
- **RLE**: barisan nilai sama disimpan sebagai pasangan (nilai, panjang). Efektif untuk area datar,
  boros pada citra bertekstur.
- **Huffman**: kode berpanjang variabel, nilai yang sering muncul mendapat kode lebih pendek.
  Hasil **identik** dengan aslinya (lossless).
""")
    gray = limit_size(C.rgb_to_gray(a), MAX_SIDE)
    orig = gray.size
    st.caption(f"Citra dikecilkan ke {gray.shape[1]}×{gray.shape[0]} px (grayscale 8-bit, ukuran mentah {orig:,} byte).")
    q = st.slider("Kualitas JPEG / kuantisasi (1-100)", 1, 100, 30, key="cp_q")

    dct = CP.dct_compress(gray, q)
    jsize, jimg = CP.jpeg_pillow(gray, q)
    ll = lossless_stats(gray)
    dct_size = CP.entropy_size_bytes(dct["quant"])
    nz = float((dct["quant"] != 0).mean() * 100)

    st.subheader("Lossy: JPEG dan DCT + Quantization")
    show([("Asli (grayscale)", gray),
          (f"JPEG Pillow: {jsize:,} B, PSNR {psnr(gray, jimg):.1f} dB", jimg),
          (f"DCT + kuantisasi (implementasi sendiri): PSNR {psnr(gray, dct['recon']):.1f} dB", dct["recon"])],
         "kompresi", dl=[1, 2])
    c1, c2 = st.columns(2)
    with c1:
        energi = np.log10(1 + np.abs(dct["coef"]).mean(axis=(0, 1)))
        fig, ax = plt.subplots(figsize=(4.4, 3.4), dpi=110)
        im = ax.imshow(energi, cmap="viridis")
        ax.set_title("Energi koefisien DCT per posisi 8×8 (log)", fontsize=9, fontweight="bold")
        ax.set_xlabel("frekuensi horizontal (u)", fontsize=8)
        ax.set_ylabel("frekuensi vertikal (v)", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        pyplot(fig)
        st.caption(f"Setelah kuantisasi hanya {nz:.1f}% koefisien yang bukan nol.")
    with c2:
        st.markdown(f"**Matriks kuantisasi Q (kualitas {q})**")
        st.dataframe(pd.DataFrame(dct["Q"].astype(int)), hide_index=True)

    st.subheader("Lossless: RLE dan Huffman")
    m1, m2 = st.columns(2)
    m1.metric("RLE", f"{ll['rle_size']:,} B", f"{ll['rle_runs']:,} run")
    m2.metric("Huffman", f"{ll['huff_size']:,} B", f"{ll['huff_syms']} simbol")
    st.success(f"Verifikasi dekode: RLE identik = {ll['rle_ok']}, Huffman identik = {ll['huff_ok']}.")

    st.subheader("Perbandingan")
    rows = [("JPEG (DCT + Quantization, Pillow)", "Lossy", jsize, psnr(gray, jimg)),
            ("DCT + Quantization (estimasi entropi)", "Lossy", dct_size, psnr(gray, dct["recon"])),
            ("RLE", "Lossless", ll["rle_size"], float("inf")),
            ("Huffman", "Lossless", ll["huff_size"], float("inf")),
            ("PNG (referensi)", "Lossless", CP.png_size(gray), float("inf"))]
    df = pd.DataFrame({
        "Metode": [r[0] for r in rows], "Jenis": [r[1] for r in rows],
        "Ukuran (byte)": [f"{r[2]:,.0f}" for r in rows],
        "Rasio kompresi": [f"{orig / r[2]:.2f} : 1" for r in rows],
        "Penghematan (%)": [f"{(1 - r[2] / orig) * 100:.1f}" for r in rows],
        "PSNR (dB)": ["tak hingga (identik)" if np.isinf(r[3]) else f"{r[3]:.1f}" for r in rows],
    })
    st.dataframe(df, hide_index=True)
    st.bar_chart(pd.DataFrame({"Ukuran (byte)": [r[2] for r in rows]}, index=[r[0] for r in rows]),
                 color=PALETTE["B"])
    st.info("Bacaan hasil: pada kualitas rendah JPEG jauh lebih kecil tetapi PSNR turun (informasi hilang). "
            "Huffman dan RLE selalu identik dengan aslinya, namun penghematannya terbatas pada citra bertekstur "
            "atau berderau. Naikkan kualitas ke 95 dan bandingkan lagi.")
