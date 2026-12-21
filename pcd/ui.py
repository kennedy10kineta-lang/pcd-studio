from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from .utils import to_png_bytes

PALETTE = {"R": "#D64545", "G": "#2F9E6B", "B": "#3563C9", "gray": "#4A5568", "amber": "#D98A1C"}


def theory(title: str, body: str) -> None:
    with st.expander(f"Teori singkat: {title}"):
        st.markdown(body)


def show(items, key: str, ncols: int | None = None, dl=None) -> None:
    n = len(items)
    cols = st.columns(ncols or n)
    dl = [n - 1] if dl is None else dl
    for i, (title, img) in enumerate(items):
        with cols[i % len(cols)]:
            st.image(img, caption=title, width="stretch", clamp=True)
            if i in dl:
                st.download_button("Unduh PNG", to_png_bytes(img), file_name=f"{key}_{i}.png",
                                   mime="image/png", key=f"dl_{key}_{i}")


def pyplot(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def hist_figure(series, title: str, ylabel: str = "Frekuensi"):
    fig, ax = plt.subplots(figsize=(5, 2.7), dpi=110)
    x = np.arange(256)
    for label, counts, color in series:
        ax.fill_between(x, counts, alpha=0.40, color=color)
        ax.plot(x, counts, color=color, lw=0.9, label=label)
    ax.set_xlim(0, 255)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Intensitas (0-255)", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    if len(series) > 1:
        ax.legend(fontsize=7, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def cdf_figure(series, title: str = "Fungsi distribusi kumulatif (CDF)"):
    fig, ax = plt.subplots(figsize=(5, 2.7), dpi=110)
    for label, c, color in series:
        ax.plot(np.arange(256), c, color=color, lw=1.6, label=label)
    ax.set_xlim(0, 255)
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Intensitas (0-255)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def latex_matrix(m, fmt: str = "{:g}") -> str:
    rows = [" & ".join(fmt.format(round(float(v), 3)) for v in r) for r in np.atleast_2d(m)]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"
