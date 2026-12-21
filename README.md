# PCD Studio

Aplikasi web pengolahan citra untuk UAS Pengolahan Citra.

## Menjalankan

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Lalu buka http://localhost:8501.

## Isi aplikasi

- Konversi warna: grayscale, biner, HSV, YCbCr
- Operasi piksel: aritmetika, logika, intensitas, thresholding
- Histogram: analisis, matching, stretching
- Transformasi geometri: translasi, rotasi, scaling, flipping
- Pelacakan tepi: perbandingan dua metode (Sobel, Prewitt, Roberts)
- Pemampatan citra: JPEG/DCT, RLE, Huffman

## Struktur

- `app.py`: halaman utama dan menu
- `pcd/`: fungsi pengolahan citra
- `views/`: tampilan tiap halaman
- `tests/`: pengujian (`pytest -q`)
