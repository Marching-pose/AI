"""Skema request/response = kontrak API dengan backend Express (lihat docs/api_contract.md)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.config import INTENTS, settings

IntentLabel = Literal["tanya_produk", "pemesanan", "keluhan", "lainnya"]
assert set(IntentLabel.__args__) == set(INTENTS)


def _clean(v: str) -> str:
    v = (v or "").strip()
    if not v:
        raise ValueError("Teks tidak boleh kosong.")
    return v


class PredictIntentRequest(BaseModel):
    text: str = Field(..., max_length=settings.max_message_chars, examples=["Harga snare drum berapa kak?"])
    _v = field_validator("text")(_clean)


class PredictIntentResponse(BaseModel):
    intent: IntentLabel
    confidence: float = Field(..., ge=0, le=1)
    probabilities: dict[str, float]


class CustomerChatRequest(BaseModel):
    message: str = Field(..., max_length=settings.max_message_chars, examples=["Bisa custom warna seragam?"])
    session_id: str | None = Field(None, max_length=100, description="Diteruskan apa adanya untuk logging di backend.")
    _v = field_validator("message")(_clean)


class Source(BaseModel):
    title: str
    source: str
    score: float


class CustomerChatResponse(BaseModel):
    answer: str
    intent: IntentLabel
    confidence: float = Field(..., ge=0, le=1)
    route: Literal["rag", "handoff", "greeting", "refusal"]
    handoff: bool = Field(..., description="True = tampilkan tombol hubungi owner (mis. keluhan).")
    fallback: bool = Field(..., description="True = Gemini gagal, jawaban diambil langsung dari knowledge base.")
    whatsapp_url: str | None = None
    sources: list[Source] = []
    session_id: str | None = None


class OwnerChatRequest(BaseModel):
    question: str = Field(..., max_length=settings.max_message_chars, examples=["Bagaimana omzet bulan ini?"])
    sales_context: dict[str, Any] = Field(
        ...,
        description="Ringkasan data penjualan yang DIHITUNG backend dari PostgreSQL.",
        examples=[{
            "dihitung_pada": "2026-12-07T14:00:00+07:00",
            "hari_ini": {"tanggal": "2026-12-07", "total_omzet": 1850000, "jumlah_pesanan": 2},
            "bulan_ini": {"periode": "2026-12", "total_omzet": 12400000, "jumlah_pesanan": 9, "berjalan": True},
            "bulan_lalu": {"periode": "2026-11", "total_omzet": 48250000, "jumlah_pesanan": 37},
            "produk_terlaris_bulan_ini": [
                {"item": "Seragam Drumband", "jumlah": 60, "omzet": 11340000},
                {"item": "Topi Drumband", "jumlah": 10, "omzet": 480000},
            ],
            "status_pesanan_aktif": {"menunggu_dp": 4, "dalam_produksi": 9, "siap_kirim": 2},
            "selesai_bulan_ini": 5,
            "pembayaran": {"sisa_pelunasan": 15600000, "pesanan_belum_lunas": 6},
            "omzet_per_wilayah_bulan_ini": [
                {"wilayah": "D.I. Yogyakarta", "total_omzet": 4200000, "jumlah_pesanan": 3},
                {"wilayah": "Jawa Non-DIY", "total_omzet": 8200000, "jumlah_pesanan": 6},
            ],
        }],
    )
    _v = field_validator("question")(_clean)

    @field_validator("sales_context")
    @classmethod
    def _not_empty(cls, v):
        if not v:
            raise ValueError("sales_context tidak boleh kosong.")
        return v


class OwnerChatResponse(BaseModel):
    answer: str


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    retriever: str | None
    llm_configured: bool
