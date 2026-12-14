"""Data historis tim DS untuk chatbot owner (data/processed/sales_history.json)."""
import json
import re
from datetime import date

import pytest

from app.config import settings
from app.services.sales_history import SalesHistory, extract_periods
from conftest import HEADERS, FakeLLM

TODAY = date(2026, 12, 9)


@pytest.mark.parametrize("question, months, years", [
    ("total pendapatan bulan juli 2026", ["2026-07"], []),
    ("Omzet Agustus berapa?", ["2026-08"], []),            # tanpa tahun -> kemunculan terakhir
    ("omzet januari?", ["2026-01"], []),
    ("penjualan bulan des tahun lalu", ["2025-12"], []),
    ("omzet juli kemarin", ["2026-07"], []),
    ("omzet 2026-03?", ["2026-03"], []),
    ("omzet maret 2025 vs maret 2026", ["2025-03", "2026-03"], []),
    ("bandingkan omzet tahun 2024 dan 2025", [], ["2024", "2025"]),
    ("tren tahun ini", [], ["2026"]),
    ("produk paling laku bulan ini", [], []),
])
def test_extract_periods(question, months, years):
    assert extract_periods(question, TODAY) == (months, years)


@pytest.fixture(scope="module")
def history():
    return SalesHistory(settings.sales_history_path)


def test_history_has_no_personal_data():
    # dataset DS memuat nama, alamat, dan No_HP pelanggan; rekap yang di-commit hanya boleh berisi angka
    text = settings.sales_history_path.read_text(encoding="utf-8")
    for pattern in [r"XXXX", r"\bJl\.", r"Nama_Pelanggan", r"\b08\d{2}-\d{4}", r"Alamat"]:
        assert not re.search(pattern, text), pattern


def test_history_totals_match_ds_readme(history):
    # README tim DS: 149 transaksi asli, total omzet Rp 333.231.000; 6.000 transaksi simulasi
    asli = sum(e["asli"]["total_omzet"] for e in history.tahunan.values() if "asli" in e)
    assert asli == 333_231_000
    assert history.rentang["asli"]["jumlah_transaksi"] == 149
    assert history.rentang["simulasi"]["jumlah_transaksi"] == 6000


def test_default_sends_only_real_data(history):
    ctx = history.context_for("total pendapatan bulan juli 2026", {"dihitung_pada": "2026-12-09T10:00:00+07:00"})
    assert set(ctx["rekap_bulan_ditanyakan"]["2026-07"]) == {"asli"}
    assert set(ctx["rentang_data"]) == {"asli"}
    # tahun yang punya data asli: bulan tanpa data asli tidak diisi simulasi
    ctx = history.context_for("bandingkan omzet tahun 2025 dan 2026", None)
    data = json.dumps({k: v for k, v in ctx.items() if k != "catatan"})
    assert '"simulasi":' not in data and '"gabungan":' not in data
    assert set(ctx["rekap_tahunan"]) == {"2025", "2026"}


@pytest.mark.parametrize("question, extra", [
    ("total pendapatan bulan juli 2026", set()),
    ("berapa unit terjual juli 2026", {"jumlah_unit"}),
    ("produk paling laku maret 2026", {"produk_terlaris"}),
    ("omzet juli 2026 per wilayah", {"omzet_per_wilayah"}),
])
def test_only_relevant_fields_are_sent(history, question, extra):
    # angka yang tidak ditanyakan tidak dikirim ke Gemini, agar tidak salah dibaca
    month = next(iter(history.context_for(question, None)["rekap_bulan_ditanyakan"].values()))
    assert set(month["asli"]) == {"total_omzet", "jumlah_pesanan"} | extra


def test_yearly_recap_only_when_relevant(history):
    assert "rekap_tahunan" not in history.context_for("total pendapatan bulan juli 2026", None)
    assert "rekap_tahunan" in history.context_for("bagaimana tren penjualan?", None)
    # tahun tanpa data asli -> simulasi berlabel, hanya tahun yang ditanyakan
    ctx = history.context_for("omzet tahun 2022 berapa?", None)
    assert set(ctx["rekap_tahunan"]) == {"2022"} and set(ctx["rekap_tahunan"]["2022"]) == {"simulasi"}


def test_simulation_only_when_no_real_data_or_requested(history):
    # September 2026 tidak punya data asli -> hanya simulasi (berlabel)
    ctx = history.context_for("omzet september 2026", None)
    assert set(ctx["rekap_bulan_ditanyakan"]["2026-09"]) == {"simulasi"}
    # diminta eksplisit -> ketiga sumber
    ctx = history.context_for("omzet juli 2026 data simulasi dan gabungan", None)
    assert set(ctx["rekap_bulan_ditanyakan"]["2026-07"]) == {"asli", "simulasi", "gabungan"}


def test_owner_prompt_includes_requested_history(client):
    svc = client.app.state.chat_service
    assert svc.history is not None
    old = svc.llm
    try:
        svc.llm = FakeLLM("Omzet Juli 2026 Rp 4.052.000.")
        payload = {"question": "total pendapatan bulan juli 2026",
                   "sales_context": {"dihitung_pada": "2026-12-09T10:00:00+07:00",
                                     "bulan_ini": {"periode": "2026-12", "total_omzet": 0, "jumlah_pesanan": 0}}}
        r = client.post("/api/v1/chat/owner", json=payload, headers=HEADERS)
        assert r.status_code == 200
        prompt = svc.llm.calls[0][0]["text"]
        assert "DATA HISTORIS DATASET TIM DS" in prompt
        assert '"2026-07":{"asli":{"total_omzet":4052000' in prompt
    finally:
        svc.llm = old


CTX = {"dihitung_pada": "2026-12-13T20:33:00+07:00",
       "bulan_ini": {"periode": "2026-12", "total_omzet": 2500000, "jumlah_pesanan": 2, "berjalan": True},
       "bulan_lalu": {"periode": "2026-11", "total_omzet": 0, "jumlah_pesanan": 0}}


@pytest.mark.parametrize("answer, question, expected", [
    # angka historis: awalan waktu backend dihapus
    ("Per 13 Desember 2026 pukul 20.33, berdasarkan data transaksi asli, omzet Juli 2026 Rp 4.052.000.",
     "coba pada bulan juli 2026", "Berdasarkan data transaksi asli, omzet Juli 2026 Rp 4.052.000."),
    ("Per 13 Desember 2026, omzet tahun 2022 Rp 52.690.000.", "omzet tahun 2022",
     "Omzet tahun 2022 Rp 52.690.000."),
    # periode ada di sales_context: tetap
    ("Per 13 Desember 2026 pukul 20.33, omzet November 2026 Rp 0.", "omzet november 2026",
     "Per 13 Desember 2026 pukul 20.33, omzet November 2026 Rp 0."),
    ("Per 13 Desember 2026 pukul 20.33, omzet 2026 ...", "omzet tahun 2026", "Per 13 Desember 2026 pukul 20.33, omzet 2026 ..."),
    # tanpa periode spesifik ("bulan ini"): tetap
    ("Per 13 Desember 2026 pukul 20.33, omzet bulan ini Rp 2.500.000.", "omzet bulan ini berapa?",
     "Per 13 Desember 2026 pukul 20.33, omzet bulan ini Rp 2.500.000."),
])
def test_strip_misplaced_timestamp(answer, question, expected):
    from app.services.sales_history import strip_misplaced_timestamp
    assert strip_misplaced_timestamp(answer, question, CTX) == expected


def test_backend_period_is_not_overridden_by_history(history):
    # November 2026 = bulan_lalu di sales_context (0 pesanan) -> angka backend yang dipakai, bukan simulasi DS
    assert history.context_for("omzet november 2026?", CTX) is None
    # diminta simulasi secara eksplisit -> tetap boleh
    ctx = history.context_for("omzet november 2026 data simulasi", CTX)
    assert "2026-11" in ctx["rekap_bulan_ditanyakan"]


@pytest.mark.parametrize("question", [
    "omzet november 2026?",          # = bulan_lalu di sales_context
    "omzet bulan ini berapa?",
    "berapa pesanan yang masih menunggu dp?",
    "ada pesanan dari papua bulan ini?",
])
def test_no_history_block_when_backend_answers(history, question):
    # data historis tidak dikirim sama sekali agar Gemini memakai DATA PENJUALAN dari backend
    assert history.context_for(question, CTX) is None
