import streamlit as st

import config
from pcd.samples import SAMPLES
from pcd.utils import load_image
from views import beranda, geometri, histogram, kompresi, piksel, tepi, warna

st.set_page_config(page_title="PCD Studio", page_icon="🖼️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1280px;}
    .app-title {border-left: 6px solid #0E7C86; padding: .1rem 0 .1rem .9rem; margin-bottom: 1.1rem;}
    .app-title h1 {font-size: 1.75rem; margin: 0; padding: 0;}
    .app-title p {margin: .15rem 0 0; color: #4A5568;}
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = {
    "🏠 Beranda": beranda,
    "🎨 Konversi Warna": warna,
    "🧮 Operasi Piksel": piksel,
    "📊 Histogram Citra": histogram,
    "📐 Transformasi Geometri": geometri,
    "🧭 Pelacakan Tepi": tepi,
    "🗜️ Pemampatan Citra": kompresi,
}


@st.cache_data(show_spinner=False)
def get_sample(name: str):
    return SAMPLES[name]()


def pick_image(label: str, default_sample: str, key: str):
    mode = st.radio(label, ["Contoh", "Unggah"], horizontal=True, key=f"{key}_mode")
    if mode == "Unggah":
        f = st.file_uploader("Berkas citra", type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
                             key=f"{key}_file")
        if f is not None:
            return load_image(f)
        st.info("Belum ada berkas. Memakai citra contoh.")
    names = list(SAMPLES)
    name = st.selectbox("Citra contoh", names, index=names.index(default_sample), key=f"{key}_sample")
    return get_sample(name)


with st.sidebar:
    st.markdown("### PCD Studio")
    st.caption("Aplikasi Pengolahan Citra Digital")
    page = st.radio("Menu", list(PAGES), key="menu", label_visibility="collapsed")
    st.divider()
    st.markdown("**Citra masukan**")
    img_a = pick_image("Citra A (utama)", "Bentuk & Gradien", "A")
    with st.expander("Citra B (operand kedua / referensi)"):
        img_b = pick_image("Sumber Citra B", "Lingkaran Putih (mask)", "B")
    st.caption(f"{config.NAMA} · NPM {config.NPM}")

st.markdown(
    f"<div class='app-title'><h1>PCD Studio</h1>"
    f"<p>UAS {config.MATA_KULIAH} · {config.NAMA} · NPM {config.NPM}</p></div>",
    unsafe_allow_html=True,
)

PAGES[page].render(img_a, img_b)
