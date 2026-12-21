import numpy as np
import streamlit as st

from pcd import color as C
from pcd.histogram import hist
from pcd.ui import PALETTE, hist_figure, pyplot, show, theory
from pcd.utils import psnr


def render(a, b):
    st.header("🎨 Konversi Ruang Warna")
    st.caption("RGB ke Grayscale, Biner (Thresholding), HSV, dan YCbCr.")
    t_gray, t_bin, t_hsv, t_ycc = st.tabs(["Grayscale", "Biner (Thresholding)", "HSV", "YCbCr"])

    with t_gray:
        theory("Grayscale", r"""
Citra grayscale menyimpan satu nilai intensitas per piksel. Dua cara umum:

- **Luminance (ITU-R BT.601)** menyesuaikan sensitivitas mata (hijau paling terang):
  $$Y = 0{,}299\,R + 0{,}587\,G + 0{,}114\,B$$
- **Rata-rata**: $Y = (R+G+B)/3$ memperlakukan semua kanal sama, sehingga hasilnya terlihat
  kurang natural.
""")
        m = st.radio("Metode", ["Luminance (BT.601)", "Rata-rata"], horizontal=True, key="gray_m")
        g = C.rgb_to_gray(a, "luminance" if m.startswith("Lum") else "average")
        show([("Citra RGB asli", a), ("Hasil grayscale", g)], "gray")

    with t_bin:
        theory("Biner (Thresholding)", r"""
Citra biner hanya memiliki dua nilai (0 dan 255). Citra RGB diubah ke grayscale lebih dulu, lalu:
$$b(x,y)=\begin{cases}255 & I(x,y) > T\\ 0 & \text{lainnya}\end{cases}$$
**Metode Otsu** memilih $T$ otomatis dengan memaksimalkan varians antar-kelas
$\sigma_B^2(T)=\omega_0(T)\,\omega_1(T)\,[\mu_0(T)-\mu_1(T)]^2$ pada histogram.
""")
        c1, c2 = st.columns(2)
        mode = c1.radio("Penentuan ambang", ["Manual", "Otsu (otomatis)"], horizontal=True, key="bin_m")
        T = c2.slider("Nilai ambang T", 0, 255, 127, key="bin_T", disabled=mode.startswith("Otsu"))
        out, T_used = C.rgb_to_binary(a, T, "otsu" if mode.startswith("Otsu") else "manual")
        g = C.rgb_to_gray(a)
        st.markdown(f"Ambang yang dipakai: **T = {T_used}**")
        show([("Grayscale", g), (f"Biner (T = {T_used})", out)], "bin", ncols=3)
        pyplot_col = st.columns(3)[0]
        with pyplot_col:
            fig = hist_figure([("Gray", hist(g), PALETTE["gray"])], f"Histogram dan ambang T={T_used}")
            fig.axes[0].axvline(T_used, color=PALETTE["R"], lw=1.5, ls="--")
            pyplot(fig)

    with t_hsv:
        theory("HSV", r"""
HSV memisahkan **warna (Hue)**, **kemurnian (Saturation)**, dan **kecerahan (Value)**:
$V=\max(R,G,B)$, $S=\dfrac{\max-\min}{\max}$, dan $H$ (0-360°) bergantung kanal maksimum:
$H=60^\circ\cdot\left(\dfrac{G-B}{\Delta}\bmod 6\right)$ bila $R$ maksimum,
$60^\circ\left(\dfrac{B-R}{\Delta}+2\right)$ bila $G$ maksimum, dan
$60^\circ\left(\dfrac{R-G}{\Delta}+4\right)$ bila $B$ maksimum ($\Delta=\max-\min$).
Cocok untuk segmentasi berbasis warna karena tidak bergantung pada kecerahan.
""")
        h, s, v = C.rgb_to_hsv(a)
        hu, su, vu = C.hsv_channels_u8(h, s, v)
        hue_color = C.hsv_to_rgb(h, np.ones_like(h), np.ones_like(h))
        show([("Citra RGB asli", a), ("Kanal H (0-360° dipetakan ke 0-255)", hu),
              ("Kanal S", su), ("Kanal V", vu)], "hsv", dl=[1, 2, 3])
        show([("Hue ditampilkan sebagai warna (S=1, V=1)", hue_color)], "hsv_hue", ncols=4, dl=[])

    with t_ycc:
        theory("YCbCr", r"""
YCbCr memisahkan **luma (Y)** dari dua kanal **chroma (Cb, Cr)** (dipakai JPEG dan video):
$$\begin{aligned}Y&=0{,}299R+0{,}587G+0{,}114B\\
C_b&=128-0{,}1687R-0{,}3313G+0{,}5B\\
C_r&=128+0{,}5R-0{,}4187G-0{,}0813B\end{aligned}$$
Mata lebih peka pada Y daripada Cb/Cr, sehingga chroma bisa dimampatkan lebih agresif.
""")
        ycc = C.rgb_to_ycbcr(a)
        y_, cb, cr = (np.clip(np.rint(ycc[..., i]), 0, 255).astype(np.uint8) for i in range(3))
        show([("Citra RGB asli", a), ("Kanal Y (luma)", y_), ("Kanal Cb", cb), ("Kanal Cr", cr)],
             "ycc", dl=[1, 2, 3])
        back = C.ycbcr_to_rgb(ycc)
        sel = int(np.abs(a.astype(int) - back.astype(int)).max())
        nilai = psnr(a, back)
        hasil = "identik (PSNR tak hingga)" if np.isinf(nilai) else f"PSNR = {nilai:.1f} dB"
        st.success(f"Uji konversi balik YCbCr ke RGB: {hasil}, selisih maksimum {sel} level.")
