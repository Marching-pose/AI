"""Data penjualan historis dari dataset tim DS untuk chatbot owner.

sales_context dari backend hanya berisi periode terkini (hari ini, bulan ini, bulan lalu).
Untuk pertanyaan periode lain ("omzet Juli 2026", "tahun 2024"), modul ini mengambil rekap
yang sudah dihitung oleh scripts/build_sales_history.py, lalu hanya periode yang ditanyakan
yang dikirim ke Gemini (agar prompt tetap kecil). Gemini tidak menghitung angka apa pun.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime
from pathlib import Path

from app.services.preprocess import normalize_text

log = logging.getLogger(__name__)

BULAN = {
    "januari": 1, "jan": 1, "februari": 2, "feb": 2, "maret": 3, "mar": 3, "april": 4, "apr": 4,
    "mei": 5, "juni": 6, "jun": 6, "juli": 7, "jul": 7, "agustus": 8, "agu": 8, "agt": 8, "agus": 8,
    "september": 9, "sep": 9, "sept": 9, "oktober": 10, "okt": 10, "november": 11, "nov": 11, "nop": 11,
    "desember": 12, "des": 12,
}
_BULAN_RE = "|".join(sorted(BULAN, key=len, reverse=True))
RE_MONTH_YEAR = re.compile(rf"\b({_BULAN_RE})\b(?:\s+(?:tahun\s+)?(20\d\d)\b|\s+tahun\s+(lalu|kemarin|ini)\b)?")
RE_ISO_MONTH = re.compile(r"\b(20\d\d)[-/](0?[1-9]|1[0-2])\b|\b(0?[1-9]|1[0-2])[-/](20\d\d)\b")
RE_YEAR = re.compile(r"\b(20\d\d)\b")
MAX_MONTHS = 12

# Field yang dikirim ke Gemini dipilih dari kata kunci pertanyaan. Makin sedikit angka di prompt,
# makin kecil peluang Gemini salah membaca angka sampingan (mis. jumlah unit tertukar).
BASE_FIELDS = ("total_omzet", "jumlah_pesanan")
OPTIONAL_FIELDS = {
    "jumlah_unit": ("unit", "pcs", "terjual", "jumlah barang", "berapa barang", "kuantitas"),
    "produk_terlaris": ("produk", "laku", "laris", "terlaris", "item", "barang apa", "best seller"),
    "omzet_per_wilayah": ("wilayah", "daerah", "kota", "provinsi", "pulau", "jogja", "yogyakarta", "diy",
                          "jawa", "sumatera", "kalimantan", "sulawesi", "bali", "maluku", "papua", "luar"),
}
# pertanyaan tren umum tanpa periode spesifik ("bagaimana tren penjualan?") -> kirim rekap tahunan
TREND_WORDS = ("tren", "tahunan", "per tahun", "tiap tahun", "setiap tahun", "dari tahun ke tahun",
               "perkembangan", "pertumbuhan", "historis", "sejarah", "selama ini", "sejak awal")


def wanted_fields(q: str) -> tuple[str, ...]:
    """q sudah dinormalisasi."""
    extra = tuple(f for f, words in OPTIONAL_FIELDS.items() if any(re.search(rf"\b{w}", q) for w in words))
    return BASE_FIELDS + extra


def _trim(summary: dict, fields: tuple[str, ...]) -> dict:
    return {k: v for k, v in summary.items() if k in fields}

CATATAN = (
    "asli = transaksi nyata UMKM. simulasi = data sintetis tim Data Science, BUKAN pembukuan nyata. "
    "gabungan = asli + simulasi. Periode yang tidak tercantum di sini berarti tidak ada transaksi "
    "pada sumber tersebut. Hanya field yang relevan dengan pertanyaan yang dikirim; jangan menyebut "
    "angka lain yang tidak ada di sini."
)


def _today(sales_context: dict | None) -> date:
    raw = (sales_context or {}).get("dihitung_pada")
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw).date()
        except ValueError:
            pass
    return date.today()


def extract_periods(question: str, today: date) -> tuple[list[str], list[str]]:
    """Kembalikan (bulan 'YYYY-MM', tahun 'YYYY') yang disebut di pertanyaan."""
    q = normalize_text(question)
    months: list[str] = []
    years: list[str] = []

    for m in RE_ISO_MONTH.finditer(question):
        y, mo = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        months.append(f"{int(y):04d}-{int(mo):02d}")

    used_years = set()
    relative_year_used = False
    for m in RE_MONTH_YEAR.finditer(q):
        mo = BULAN[m.group(1)]
        tail = m.group(2) or m.group(3)
        if tail and tail.isdigit():
            y = int(tail)
            used_years.add(tail)
        elif tail in ("lalu", "kemarin"):
            y, relative_year_used = today.year - 1, True
        elif tail == "ini":
            y, relative_year_used = today.year, True
        else:
            # tanpa tahun -> kemunculan terakhir bulan itu yang tidak melewati hari ini
            y = today.year if mo <= today.month else today.year - 1
        months.append(f"{y:04d}-{mo:02d}")

    for y in RE_YEAR.findall(q):
        if y not in used_years and not any(p.startswith(y) for p in months):
            years.append(y)
    if not relative_year_used:
        if "tahun ini" in q:
            years.append(str(today.year))
        if "tahun lalu" in q or "tahun kemarin" in q:
            years.append(str(today.year - 1))

    dedup = lambda xs: list(dict.fromkeys(xs))  # noqa: E731
    return dedup(months)[:MAX_MONTHS], dedup(years)


RE_PER_PREFIX = re.compile(
    r"^\s*Per\s+(?:tanggal\s+)?\d{1,2}\s+[A-Za-z]+\s+20\d\d(?:\s*(?:pukul|jam)\s*\d{1,2}[.:]\d{2}(?:\s*WIB)?)?\s*,\s*"
)


def _sales_context_periods(sales_context: dict | None) -> set[str]:
    """Periode 'YYYY-MM' yang angkanya ada di sales_context dari backend."""
    periods = set()
    for key in ("hari_ini", "bulan_ini", "bulan_lalu"):
        v = (sales_context or {}).get(key)
        if isinstance(v, dict):
            p = str(v.get("periode") or v.get("tanggal") or "")[:7]
            if re.fullmatch(r"20\d\d-\d\d", p):
                periods.add(p)
    return periods


def strip_misplaced_timestamp(answer: str, question: str, sales_context: dict | None) -> str:
    """Hapus awalan "Per <dihitung_pada>, " jika semua periode yang ditanyakan berasal dari data
    historis DS. dihitung_pada adalah waktu backend menghitung sales_context, jadi menyebutnya
    untuk angka historis menyesatkan. Pertanyaan tanpa periode spesifik tidak diubah."""
    months, years = extract_periods(question, _today(sales_context))
    if not months and not years:
        return answer
    current = _sales_context_periods(sales_context)
    touches_current = any(m in current for m in months) or any(p.startswith(y) for y in years for p in current)
    if touches_current:
        return answer
    stripped = RE_PER_PREFIX.sub("", answer, count=1)
    if stripped != answer and stripped:
        stripped = stripped[0].upper() + stripped[1:]
    return stripped


class SalesHistory:
    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.rentang = data["rentang"]
        self.tahunan = data["tahunan"]
        self.bulanan = data["bulanan"]
        log.info("Data historis DS dimuat: %d bulan, %d tahun", len(self.bulanan), len(self.tahunan))

    def context_for(self, question: str, sales_context: dict | None = None) -> dict | None:
        """Potongan data historis yang relevan untuk satu pertanyaan owner.

        Data asli adalah bawaan. Angka simulasi/gabungan hanya dikirim ke Gemini jika owner
        memintanya, atau jika periode itu tidak punya data asli, agar Gemini tidak mencampur
        data sintetis ke jawaban tentang pembukuan nyata.

        Mengembalikan None jika pertanyaan cukup dijawab dari sales_context (bulan ini, bulan lalu,
        status pesanan, dll.), agar Gemini tidak mengira pertanyaan itu tentang data historis.
        """
        months, years = extract_periods(question, _today(sales_context))
        q = normalize_text(question)
        wants_sim = any(w in q for w in ("simulasi", "gabungan", "sintetis", "semua data"))
        # bulan yang angkanya sudah ada di sales_context (database backend) tidak diambil dari data DS,
        # kecuali owner meminta data simulasi/gabungan secara eksplisit
        if not wants_sim:
            current = _sales_context_periods(sales_context)
            months = [m for m in months if m not in current]
        trend = any(w in q for w in TREND_WORDS)
        if not months and not years and not trend and not wants_sim:
            return None
        fields = wanted_fields(q)
        # rincian produk/wilayah hanya ada di rekap bulanan; untuk rekap per tahun cukup angka total
        total_fields = tuple(f for f in fields if f in ("total_omzet", "jumlah_pesanan", "jumlah_unit"))

        def pick(entry: dict, flds: tuple[str, ...]) -> dict:
            if wants_sim:
                chosen = entry
            elif "asli" in entry:
                chosen = {"asli": entry["asli"]}
            else:
                chosen = {k: v for k, v in entry.items() if k == "simulasi"}
            return {src: _trim(v, flds) for src, v in chosen.items()}

        ctx: dict = {
            "catatan": CATATAN,
            "rentang_data": self.rentang if wants_sim else {"asli": self.rentang["asli"]},
        }
        if years:
            # hanya tahun yang ditanyakan (tahun tanpa data asli -> simulasi berlabel)
            ctx["rekap_tahunan"] = {y: pick(self.tahunan.get(y, {}), total_fields) for y in years}
        elif not months:
            # tren umum tanpa tahun spesifik: hanya tahun yang punya data asli, kecuali simulasi diminta
            ctx["rekap_tahunan"] = {
                y: pick(e, total_fields) for y, e in self.tahunan.items() if wants_sim or "asli" in e
            }
        if months:
            ctx["rekap_bulan_ditanyakan"] = {m: pick(self.bulanan.get(m, {}), fields) for m in months}
        for y in years:
            # tahun yang punya data asli -> rincian bulan asli saja (bulan kosong tidak diisi simulasi)
            year_has_real = "asli" in self.tahunan.get(y, {})
            ctx.setdefault("rekap_bulanan_tahun_ditanyakan", {})[y] = {
                p: pick(e, total_fields) for p, e in self.bulanan.items()
                if p.startswith(y) and (wants_sim or not year_has_real or "asli" in e)
            }
        if not wants_sim:
            ctx["catatan"] += (
                " Yang dikirim di sini hanya data asli, kecuali periode yang tidak punya data asli "
                "(ditandai dengan kunci simulasi)."
            )
        return ctx


def load_sales_history(path: Path) -> SalesHistory | None:
    try:
        return SalesHistory(path)
    except FileNotFoundError:
        log.warning("%s tidak ada: chatbot owner hanya memakai sales_context dari backend. "
                    "Jalankan: python scripts/build_sales_history.py", path)
        return None
