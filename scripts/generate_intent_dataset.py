"""Generator dataset intent SINTETIS (berbasis template) untuk Marching Pose.

MENGAPA SINTETIS: dataset dari tim Data Science (main_data.csv) berisi transaksi,
bukan percakapan pelanggan berlabel. Agar model tetap "disesuaikan dengan data DS",
slot produk/kategori diisi dari katalog resmi (data/processed/catalog.json, dibuat oleh
build_knowledge_base.py). Label mengikuti FAQ tim DS (data/raw/faq_knowledge_base.csv). Dataset ini WAJIB diberi label sintetis di README
beserta keterbatasannya, dan sebaiknya ditambah pertanyaan nyata dari chat WhatsApp
owner (dianonimkan) -> taruh di data/raw/intent_real.csv dengan kolom text,intent.

Kolom output: text, intent, template_id, source
template_id dipakai untuk split berbasis grup (StratifiedGroupKFold) agar kalimat dari
template yang sama tidak muncul di train dan test sekaligus (mencegah kebocoran data).

Pemakaian: python scripts/generate_intent_dataset.py [--per-intent 300] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SEGMEN = ["TK", "SD", "SMP", "SMA", "SMK", "paud", "taruna", "dinas", "komunitas", "sekolah", "kampus"]
KOTA = ["Medan", "Pontianak", "Makassar", "Sorong", "Jakarta", "Surabaya", "Palembang", "Balikpapan",
        "Kupang", "Ambon", "Bantul", "Sleman", "Padang", "Manado", "Jayapura", "Semarang"]
WARNA = ["merah putih", "biru navy", "hijau botol", "hitam emas", "putih biru", "kuning", "marun", "ungu"]
UKURAN = ["S", "M", "L", "XL", "anak TK", "SD", "dewasa", "14 inch", "16 inch", "18 inch"]
ACARA = ["agustusan", "lomba drumband", "pawai", "karnaval", "takbiran", "wisuda", "HUT sekolah", "festival"]
JUMLAH = ["2", "5", "10", "12", "15", "20", "25", "30", "40", "50", "satu set", "dua set"]
N = ["2", "3", "4", "5", "10"]
ORDER_ID = ["MP-2026-00123", "MP-2026-00045", "MP-2025-00310", "no 87", "atas nama sekolah kami"]
TOPIK = ["sejarah kemerdekaan", "fotosintesis", "blockchain", "cara kerja vaksin", "teori relativitas",
         "perang dunia 2", "ekonomi makro", "kecerdasan buatan", "tata surya", "candi borobudur"]
HAL = ["film horor", "tempat wisata di bali", "laptop gaming", "hp murah", "resep nasi goreng",
       "lagu galau", "skincare", "saham", "game online", "novel romantis"]
TUGAS = ["kerjakan pr matematika saya", "buatkan esai bahasa inggris", "terjemahkan kalimat ini ke bahasa jepang",
         "buatkan kode python untuk kalkulator", "jawab soal fisika ini", "buatkan puisi cinta",
         "rangkum bab 3 buku sejarah", "buatkan caption instagram"]

TEMPLATES = {
    "tanya_produk": [
        "harga {produk} berapa", "{produk} ready gak", "ada {produk} ukuran {ukuran}",
        "mau tanya {produk} bahannya apa ya", "{produk} bisa custom warna {warna}",
        "kisaran harga {produk} berapaan", "jual {produk} nggak", "spesifikasi {produk} gimana",
        "{produk} untuk anak {segmen} ada", "paket lengkap drumband isinya apa aja",
        "beda {produk} sama {produk2} apa ya", "rekomendasi {kategori} buat {segmen} dong",
        "ada katalog {kategori}", "{produk} warna apa saja yang tersedia", "minimal order berapa pcs",
        "bisa kirim ke {kota} gak", "ongkir ke {kota} kira kira berapa", "melayani pengiriman luar pulau",
        "berapa lama produksi {jumlah} seragam", "bisa bordir logo sekolah di {produk}", "{produk} awet gak bahannya",
        "harga paket seragam drumband per stel berapa", "stok {produk} masih ada",
        "minta info harga {kategori} dong", "{produk} yang paling murah berapa",
        "kalau {produk} ukuran {ukuran} harganya beda", "ada foto {produk}",
        "seragam bahannya drill atau satin", "ada harga khusus untuk {segmen}",
        "{kategori} apa saja yang dijual", "produk paling laris apa",
    ],
    "pemesanan": [
        "mau pesan {produk} {jumlah} buah", "saya mau order {jumlah} stel seragam untuk {segmen}",
        "cara pesannya gimana", "bisa pesan {produk} sekarang butuh untuk {acara}",
        "kalau mau order {produk} prosesnya gimana", "dp nya berapa persen",
        "pembayaran bisa transfer", "sudah transfer dp selanjutnya apa",
        "pesanan saya {order_id} statusnya gimana", "kapan pesanan saya jadi",
        "mau repeat order seperti tahun lalu",
        "bisa pesan dulu bayar belakangan", "ambil {jumlah} {produk} dikirim ke {kota} totalnya berapa",
        "tolong buatkan penawaran {produk} {jumlah} unit untuk {segmen}",
        "mau tambah pesanan {produk} {jumlah} lagi", "formulir pemesanannya di mana",
        "saya mau booking untuk {acara} bulan depan",
        "pelunasan bisa kapan", "mau ganti ukuran pesanan saya jadi {ukuran}",
        "nota pesanan {order_id} sudah lunas belum", "pesan paket lengkap drumband untuk {segmen} mohon dibantu",
        "kirim nomor rekening untuk dp dong", "saya jadi ambil {produk} ya {jumlah} pcs",
        "invoice pesanan saya bisa dikirim", "bisa bayar di tempat atau cod",
        "mau pesan seragam warna {warna} untuk {acara}", "checkout {produk} gimana caranya",
    ],
    "keluhan": [
        "pesanan saya belum sampai padahal sudah {n} minggu", "{produk} yang saya terima rusak",
        "ukuran seragam tidak sesuai pesanan", "warna {produk} beda dengan yang dipesan",
        "kok lama banget prosesnya", "jahitan seragamnya lepas lepas", "saya kecewa pelayanannya lambat",
        "chat saya tidak dibalas dari kemarin", "{produk} cacat minta ganti",
        "barang kurang {n} pcs dari pesanan", "sudah bayar dp tapi belum ada kabar",
        "suara {produk} sumbang tidak bagus", "kiriman ke {kota} telat acara tinggal {n} hari",
        "saya minta refund", "bordir logonya salah", "kualitas bahannya jelek tidak seperti di foto",
        "{produk} patah baru dipakai sekali", "salah kirim barang", "kurirnya bilang paket hilang",
        "tolong tanggung jawab dong", "harga tidak sesuai kesepakatan",
        "saya komplain soal pesanan {order_id}", "seragamnya kekecilan semua",
        "cat {produk} mengelupas", "adminnya tidak responsif", "barang datang penyok",
        "sudah {n} kali tanya tidak ada jawaban", "kecewa berat dengan {produk} nya",
    ],
    "lainnya": [
        "halo", "hai", "assalamualaikum", "selamat pagi", "selamat malam", "p", "permisi",
        "terima kasih", "oke siap", "makasih infonya", "cuaca hari ini gimana",
        "bisa jelaskan tentang {topik}", "rekomendasi {hal} dong", "{tugas}",
        "siapa presiden indonesia sekarang", "jadwal bola malam ini", "cara diet yang sehat",
        "berapa kurs dollar hari ini", "kamu pakai model ai apa", "ceritakan lelucon dong",
        "ibukota jepang apa", "jual pulsa gak", "kamu siapa sih", "lagi apa",
        "apa arti hidup", "berita terbaru hari ini apa", "tips belajar gitar", "cara bikin website",
        # info toko: label mengikuti FAQ tim DS (intent lainnya); tetap dijawab lewat RAG
        "tokonya di mana lokasinya", "jam buka toko jam berapa", "alamat kantornya di mana",
        "toko buka hari minggu gak", "nomor wa owner berapa", "marching pose itu usaha apa",
        "mau ngobrol langsung sama owner", "ini bot atau admin beneran",
    ],
}

PREFIX = ["", "", "", "kak ", "min ", "halo kak ", "permisi ", "maaf ", "kakak "]
SUFFIX = ["", "", "", " kak", " ya", " min", "?", " ?", " kak?", " ya kak", " terima kasih"]


def fill(template: str, rng: random.Random, catalog: list[dict]) -> str:
    def repl(m):
        slot = m.group(1)
        if slot in ("produk", "produk2"):
            return rng.choice(catalog)["produk"].lower()
        if slot == "kategori":
            return rng.choice(catalog)["kategori"].lower()
        pools = {"segmen": SEGMEN, "kota": KOTA, "warna": WARNA, "ukuran": UKURAN, "acara": ACARA,
                 "jumlah": JUMLAH, "n": N, "order_id": ORDER_ID, "topik": TOPIK, "hal": HAL, "tugas": TUGAS}
        return rng.choice(pools[slot])
    return re.sub(r"\{(\w+)\}", repl, template)


def generate(per_intent: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    catalog = json.loads((ROOT / "data" / "processed" / "catalog.json").read_text(encoding="utf-8"))
    rows = []
    for intent, templates in TEMPLATES.items():
        seen: set[str] = set()
        attempts = 0
        while len(seen) < per_intent and attempts < per_intent * 50:
            attempts += 1
            tid = rng.randrange(len(templates))
            text = rng.choice(PREFIX) + fill(templates[tid], rng, catalog) + rng.choice(SUFFIX)
            text = re.sub(r"\s+", " ", text).strip()
            if text not in seen:
                seen.add(text)
                rows.append({"text": text, "intent": intent, "template_id": f"{intent}_{tid:02d}", "source": "sintetis_template"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-intent", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    df = generate(args.per_intent, args.seed)
    out = ROOT / "data" / "processed" / "intent_dataset.csv"
    df.to_csv(out, index=False)
    print(f"{out.relative_to(ROOT)}: {len(df)} baris")
    print(df["intent"].value_counts().to_string())


if __name__ == "__main__":
    main()
