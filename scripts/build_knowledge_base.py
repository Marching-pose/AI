"""Membangun knowledge base RAG dari dokumen resmi Marching Pose + FAQ tim Data Science.

Input (semua di data/raw/, tanpa data pribadi pelanggan, boleh di-commit):
  catalog_official.json   katalog + harga resmi (disalin dari dokumen teks website owner)
  business_info.json      profil usaha, alamat, jam operasional
  ordering_policy.json    alur pemesanan, minimal order, waktu produksi, pengiriman
  payment_policy.json     metode pembayaran, DP, pelunasan
  faq_knowledge_base.csv  FAQ tim Data Science (kolom: kategori, intent, topik,
                          contoh_pertanyaan, jawaban, status)
Output:
  data/processed/catalog.json    daftar produk & kategori (slot generator dataset intent)
  data/processed/kb_chunks.jsonl dokumen siap di-index retriever

Catatan: harga diambil dari katalog resmi, BUKAN dari main_data.csv tim DS, karena
5.000 dari 5.149 baris main_data.csv adalah data simulasi.

Pemakaian (dari folder genAI/): python scripts/build_knowledge_base.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"

# baris FAQ yang tidak dimasukkan ke knowledge base:
# sapaan dijawab template di chat_service, baris "Fallback" adalah contoh penolakan/placeholder
SKIP_STATUS = {"Fallback"}
SKIP_TOPIK = {"Salam", "Terima kasih", "Selamat pagi"}


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def rupiah(x: int) -> str:
    return "Rp" + f"{int(x):,}".replace(",", ".")


def is_todo(v) -> bool:
    return isinstance(v, str) and v.strip().upper().startswith("TODO")


# ------------------------------------------------------------------ katalog
def load_catalog() -> list[dict]:
    return json.loads((RAW / "catalog_official.json").read_text(encoding="utf-8"))["produk"]


def product_chunk(p: dict) -> dict:
    harga = ", ".join(
        rupiah(v) if k in ("satuan", "paket") else f"{k} {rupiah(v)}" for k, v in p["harga"].items()
    )
    parts = [f"{p['produk']} (kategori {p['kategori']}). {p['deskripsi']}", f"Harga: {harga}."]
    if p.get("warna"):
        parts.append("Warna: " + ", ".join(p["warna"]) + ".")
    if p.get("kelengkapan"):
        parts.append(("Isi paket: " if p["kategori"] == "Paket Produk" else "Kelengkapan: ") + ", ".join(p["kelengkapan"]) + ".")
    if p.get("catatan"):
        parts.append(p["catatan"])
    return {"id": f"produk-{slugify(p['produk'])}", "source": "katalog", "title": p["produk"], "text": " ".join(parts)}


def category_chunks(catalog: list[dict]) -> list[dict]:
    by_cat: dict[str, list[str]] = {}
    for p in catalog:
        by_cat.setdefault(p["kategori"], []).append(p["produk"])
    chunks = [
        {"id": f"kategori-{slugify(k)}", "source": "katalog", "title": f"Kategori {k}",
         "text": f"Kategori {k} di Marching Pose berisi produk: {', '.join(v)}."}
        for k, v in by_cat.items()
    ]
    chunks.append({
        "id": "kategori-semua", "source": "katalog", "title": "Kategori katalog Marching Pose",
        "text": "Katalog Marching Pose terdiri dari kategori: " + ", ".join(by_cat) + ".",
    })
    return chunks


# ------------------------------------------------------------------ dokumen usaha
def dict_chunks(path: Path, source: str, title_prefix: str) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for key, val in data.items():
        if key.startswith("_") or is_todo(val):
            continue
        if isinstance(val, list):
            val = " ".join(f"{i}. {v}" for i, v in enumerate(val, 1))
        elif isinstance(val, dict):
            val = "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in val.items() if not is_todo(v))
        label = key.replace("_", " ")
        out.append({"id": f"{source}-{key}", "source": source, "title": f"{title_prefix} - {label}", "text": f"{label.capitalize()}: {val}"})
    return out


# ------------------------------------------------------------------ FAQ tim DS
def load_faq() -> pd.DataFrame:
    df = pd.read_csv(RAW / "faq_knowledge_base.csv")
    df = df.dropna(subset=["contoh_pertanyaan", "jawaban"])
    return df[~df["status"].isin(SKIP_STATUS) & ~df["topik"].isin(SKIP_TOPIK)]


def faq_chunks(df: pd.DataFrame) -> list[dict]:
    """Keluhan diberi source 'keluhan' agar chat_service bisa memakai jawabannya saat handoff."""
    out, seen = [], Counter()
    for _, r in df.iterrows():
        slug = slugify(r["topik"])
        seen[slug] += 1
        cid = f"faq-{slug}" if seen[slug] == 1 else f"faq-{slug}-{seen[slug]}"
        out.append({
            "id": cid,
            "source": "keluhan" if r["intent"] == "keluhan" else "faq",
            "title": r["topik"],
            "text": f"Pertanyaan: {r['contoh_pertanyaan']} Jawaban: {str(r['jawaban']).strip()}",
        })
    return out


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    (PROCESSED / "catalog.json").write_text(
        json.dumps([{"kategori": p["kategori"], "produk": p["produk"]} for p in catalog], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    chunks = [product_chunk(p) for p in catalog] + category_chunks(catalog)
    chunks += dict_chunks(RAW / "business_info.json", "profil", "Profil Marching Pose")
    chunks += dict_chunks(RAW / "ordering_policy.json", "pemesanan", "Pemesanan")
    chunks += dict_chunks(RAW / "payment_policy.json", "pembayaran", "Pembayaran")
    chunks += faq_chunks(load_faq())

    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "id chunk duplikat"
    with open(PROCESSED / "kb_chunks.jsonl", "w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    print(f"catalog.json: {len(catalog)} produk | kb_chunks.jsonl: {len(chunks)} chunk")
    print(dict(Counter(c["source"] for c in chunks)))


if __name__ == "__main__":
    main()
