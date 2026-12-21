import pandas as pd
import streamlit as st

import config
from pcd.ui import show

FEATURES = [
    ("Wajib", "Konversi RGB ke Grayscale", "Konversi Warna > Grayscale", "pcd/color.py: rgb_to_gray"),
    ("Wajib", "Konversi RGB ke Biner (Thresholding)", "Konversi Warna > Biner (Thresholding)", "pcd/color.py: rgb_to_binary, otsu_threshold"),
    ("Wajib", "Konversi RGB ke HSV", "Konversi Warna > HSV", "pcd/color.py: rgb_to_hsv"),
    ("Wajib", "Konversi RGB ke YCbCr", "Konversi Warna > YCbCr", "pcd/color.py: rgb_to_ycbcr"),
    ("Wajib", "Aritmetika: tambah, kurang, kali, bagi", "Operasi Piksel > Aritmetika", "pcd/pixel_ops.py: arithmetic"),
    ("Wajib", "Logika: AND, OR, NOT, XOR", "Operasi Piksel > Logika", "pcd/pixel_ops.py: logic"),
    ("Wajib", "Intensitas: Brightness, Contrast, Negative", "Operasi Piksel > Intensitas", "pcd/pixel_ops.py: brightness, contrast, negative"),
    ("Wajib", "Ambang: Global dan Adaptive", "Operasi Piksel > Ambang (Thresholding)", "pcd/pixel_ops.py: global_threshold, adaptive_threshold"),
    ("Wajib", "Histogram Grayscale, RGB, Normalisasi", "Histogram Citra > Analisis Histogram", "pcd/histogram.py: hist, normalize, cdf"),
    ("Wajib", "Histogram Matching (Specification)", "Histogram Citra > Histogram Matching", "pcd/histogram.py: match"),
    ("Wajib", "Histogram Stretching", "Histogram Citra > Histogram Stretching", "pcd/histogram.py: stretch"),
    ("Wajib", "Translasi, Rotasi, Scaling, Flipping", "Transformasi Geometri > 4 tab", "pcd/geometry.py: translate, rotate, scale, flip"),
    ("Pilihan (NPM[9]=5)", "Pelacakan Tepi: bandingkan dua metode (Sobel, Prewitt, Roberts)", "Pelacakan Tepi", "pcd/edge.py: detect, diff_map"),
    ("Bonus", "Lossy: JPEG, DCT, Quantization", "Pemampatan Citra", "pcd/compression.py: dct_compress, jpeg_pillow"),
    ("Bonus", "Lossless: RLE dan Huffman", "Pemampatan Citra", "pcd/compression.py: rle_encode, huffman_encode"),
]


def render(img_a, img_b):
    digit, nama = config.fitur_pilihan()
    st.subheader("Ringkasan proyek")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fitur wajib", "12 / 12")
    c2.metric(f"Fitur pilihan (NPM[9] = {digit})", nama)
    c3.metric("Bonus pemampatan", "2 / 2")
    st.markdown(
        "Setiap menu di sidebar kiri berisi satu kelompok fitur. Tiap halaman memuat **teori singkat** "
        "(buka bagian *Teori singkat*), **kontrol parameter**, dan **hasil sebelum-sesudah** yang bisa "
        "diunduh sebagai PNG. Ganti citra lewat panel *Citra masukan* di sidebar."
    )
    st.subheader("Peta fitur")
    df = pd.DataFrame(FEATURES, columns=["Kategori", "Fitur", "Lokasi di aplikasi", "Fungsi inti"])
    df.insert(0, "Status", "✅")
    st.dataframe(df, hide_index=True)
    st.subheader("Citra aktif")
    show([("Citra A", img_a), ("Citra B", img_b)], "beranda", dl=[])
