NAMA = "Kineta Adria Candra Kinanti"
NPM = "2517051015"
MATA_KULIAH = "Pengolahan Citra"

KELOMPOK_PILIHAN = {
    (0, 1): "Penapisan Spasial",
    (2, 3): "Morfologi Citra",
    (4, 5): "Pelacakan Tepi",
    (6, 7): "Perbaikan Citra",
    (8, 9): "Pemulihan Citra",
}


def fitur_pilihan(npm: str = NPM) -> tuple[int, str]:
    digit = int(npm[-1])
    for digits, nama in KELOMPOK_PILIHAN.items():
        if digit in digits:
            return digit, nama
    raise ValueError("NPM tidak valid")
