"""Preprocessing teks pertanyaan pelanggan.

Modul ini dipakai di SEMUA tempat (notebook, scripts/train_intent.py, dan API)
agar teks saat training dan saat inferensi diproses dengan cara yang sama.

Tahapan:
1. lowercase
2. hapus URL, email, dan nomor telepon (privasi + noise)
3. normalisasi huruf berulang ("bangettt" -> "banget")
4. hapus tanda baca (angka dipertahankan karena ukuran, mis. "14 inch", penting)
5. normalisasi kata tidak baku / singkatan chat ("brp" -> "berapa")

Stopword removal sengaja TIDAK dilakukan: kata seperti "tidak", "belum", "kok"
justru penanda kuat intent keluhan.
"""
from __future__ import annotations

import re

SLANG = {
    # negasi
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "g": "tidak",
    "blm": "belum", "blum": "belum",
    # kata tanya
    "brp": "berapa", "berapaan": "berapa", "gmn": "bagaimana", "gimana": "bagaimana",
    "bgmn": "bagaimana", "knp": "kenapa", "kpn": "kapan", "dmn": "dimana",
    # kata umum
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "utk": "untuk", "untk": "untuk",
    "sy": "saya", "aku": "saya", "gw": "saya", "gue": "saya", "aq": "saya",
    "bs": "bisa", "bsa": "bisa", "sdh": "sudah", "udh": "sudah", "udah": "sudah", "dah": "sudah",
    "krn": "karena", "karna": "karena", "tp": "tapi", "jg": "juga", "lg": "lagi",
    "aja": "saja", "aj": "saja", "sj": "saja", "dr": "dari", "trs": "terus", "trus": "terus",
    "mo": "mau", "pengen": "ingin", "pgn": "ingin", "ingn": "ingin",
    "kak": "kakak", "ka": "kakak", "kk": "kakak", "min": "admin", "mimin": "admin",
    "hrg": "harga", "hrga": "harga", "pesen": "pesan", "psn": "pesan", "order": "pesan",
    "ongkir": "ongkos kirim", "brg": "barang", "barangnya": "barang",
    "tf": "transfer", "trf": "transfer", "rek": "rekening",
    "sragam": "seragam", "srgm": "seragam", "drumben": "drumband",
    "marchingband": "marching band", "tks": "terima kasih", "makasih": "terima kasih",
    "mksh": "terima kasih", "thx": "terima kasih", "thanks": "terima kasih",
    "ok": "oke", "okay": "oke", "pls": "tolong", "plis": "tolong",
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_PHONE = re.compile(r"(\+62|62|0)8[\d\- ]{7,13}")
_REPEAT = re.compile(r"([a-z])\1{2,}")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Bersihkan satu kalimat. Mengembalikan string kosong jika input kosong."""
    if not text:
        return ""
    t = text.lower()
    t = _URL.sub(" ", t)
    t = _EMAIL.sub(" ", t)
    t = _PHONE.sub(" ", t)
    t = _REPEAT.sub(r"\1", t)
    t = _NON_ALNUM.sub(" ", t)
    tokens = [SLANG.get(tok, tok) for tok in t.split()]
    return _SPACES.sub(" ", " ".join(tokens)).strip()


def preprocess_batch(texts) -> list[str]:
    return [normalize_text(t) for t in texts]
