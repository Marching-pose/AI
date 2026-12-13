"""Rekap penjualan historis dari dataset tim Data Science untuk chatbot owner.

Sumber (repo tim DS, TIDAK di-commit karena memuat nama, alamat, dan nomor HP pelanggan):
    data_asli.csv      149 transaksi nyata UMKM (Jan 2025 - Jul 2026)
    data_simulasi.csv  6.000 transaksi sintetis (Jan 2015 - Nov 2026); menurut kebijakan data
                       tim DS TIDAK boleh diklaim sebagai catatan pembukuan nyata UMKM.

Output: data/processed/sales_history.json, HANYA angka agregat per bulan dan per tahun,
dipisah per sumber: "asli", "simulasi", dan "gabungan" (asli + simulasi). Tidak ada data pribadi,
sehingga aman di-commit dan ikut ke Hugging Face Space.

Semua angka dihitung di sini dengan pandas. Gemini hanya membacakan angka ini, tidak menghitung.

Definisi omzet di dataset DS = jumlah Total_Harga (Jumlah x Harga_Satuan) per tanggal pesanan.
Semua baris berstatus Lunas dan tidak ada pesanan batal di dataset ini.

Pemakaian (dari root repo):
    python scripts/build_sales_history.py [--src source/ds/DS/data/raw]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "sales_history.json"

WILAYAH = [
    "D.I. Yogyakarta", "Jawa Non-DIY", "Sumatera", "Kalimantan",
    "Sulawesi", "Bali & Nusa Tenggara", "Maluku & Papua",
]
TOP_N = 5


def load(src: Path) -> pd.DataFrame:
    frames = []
    for name, label in [("data_asli.csv", "asli"), ("data_simulasi.csv", "simulasi")]:
        df = pd.read_csv(src / name)
        df["sumber"] = label
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["tanggal"] = pd.to_datetime(df["Tanggal"])
    df["periode"] = df["tanggal"].dt.strftime("%Y-%m")
    df["tahun"] = df["tanggal"].dt.year.astype(str)
    unknown = set(df["Wilayah"].dropna()) - set(WILAYAH)
    if unknown:
        raise SystemExit(f"Wilayah tidak dikenal di dataset DS: {sorted(unknown)}")
    return df


def summarize(rows: pd.DataFrame, detail: bool) -> dict:
    out = {
        "total_omzet": int(rows["Total_Harga"].sum()),
        "jumlah_pesanan": int(len(rows)),
        "jumlah_unit": int(rows["Jumlah"].sum()),
    }
    if detail:
        top = (
            rows.groupby("Item_Pesanan")
            .agg(jumlah=("Jumlah", "sum"), omzet=("Total_Harga", "sum"))
            .sort_values(["jumlah", "omzet"], ascending=False)
            .head(TOP_N)
        )
        out["produk_terlaris"] = [
            {"item": item, "jumlah": int(r.jumlah), "omzet": int(r.omzet)} for item, r in top.iterrows()
        ]
        wil = rows.groupby("Wilayah").agg(total_omzet=("Total_Harga", "sum"), jumlah_pesanan=("Jumlah", "size"))
        out["omzet_per_wilayah"] = [
            {
                "wilayah": w,
                "total_omzet": int(wil.loc[w, "total_omzet"]) if w in wil.index else 0,
                "jumlah_pesanan": int(wil.loc[w, "jumlah_pesanan"]) if w in wil.index else 0,
            }
            for w in WILAYAH
        ]
    return out


def build(df: pd.DataFrame) -> dict:
    sources = {"asli": df[df["sumber"] == "asli"], "simulasi": df[df["sumber"] == "simulasi"], "gabungan": df}
    result = {
        "_catatan": (
            "Rekap otomatis dari dataset tim Data Science (scripts/build_sales_history.py). "
            "asli = transaksi nyata UMKM; simulasi = data sintetis yang TIDAK boleh diklaim sebagai "
            "pembukuan nyata; gabungan = asli + simulasi. Omzet = jumlah Total_Harga per tanggal pesanan."
        ),
        "rentang": {
            k: {"dari": v["tanggal"].min().strftime("%Y-%m-%d"), "sampai": v["tanggal"].max().strftime("%Y-%m-%d"),
                "jumlah_transaksi": int(len(v))}
            for k, v in sources.items()
        },
        "tahunan": {},
        "bulanan": {},
    }
    for key, col, detail in [("tahunan", "tahun", False), ("bulanan", "periode", True)]:
        for period in sorted(df[col].unique()):
            entry = {}
            for label, rows in sources.items():
                r = rows[rows[col] == period]
                if len(r):
                    entry[label] = summarize(r, detail)
            result[key][period] = entry
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "source" / "ds" / "DS" / "data" / "raw",
                    help="folder berisi data_asli.csv dan data_simulasi.csv dari repo tim DS")
    args = ap.parse_args()
    df = load(args.src)
    history = build(df)
    OUT.write_text(json.dumps(history, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    r = history["rentang"]
    print(f"Tersimpan {OUT.relative_to(ROOT)}: {len(history['bulanan'])} bulan, {len(history['tahunan'])} tahun")
    for k, v in r.items():
        print(f"  {k:9s} {v['dari']} s.d. {v['sampai']} ({v['jumlah_transaksi']} transaksi)")


if __name__ == "__main__":
    main()
