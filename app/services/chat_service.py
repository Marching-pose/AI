"""Orkestrator chatbot: intent classifier -> routing -> RAG/Gemini atau handoff.

Routing pelanggan:
    tanya_produk / pemesanan -> RAG (retriever + Gemini)
    keluhan                  -> TANPA LLM: jawaban keluhan dari FAQ tim DS yang paling mirip
                                (atau template umum) + handoff ke owner (link WhatsApp)
    lainnya                  -> sapaan dijawab template; selain itu RAG, karena FAQ tim DS
                                memberi label lainnya juga untuk info toko (jam buka, alamat).
                                Jika tidak ada dokumen relevan -> ditolak dengan sopan.
    confidence < ambang      -> RAG dengan prompt yang tetap menolak topik di luar usaha
    RAG tanpa dokumen relevan -> penolakan sopan + arahan ke owner (tanpa LLM)

Jika Gemini gagal (kuota/timeout/tidak tersedia), pelanggan tetap mendapat jawaban
dari dokumen paling relevan + arahan ke owner (fallback=True), bukan error.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import quote

from app.config import WILAYAH, settings
from app.services.classifier import IntentClassifier
from app.services.llm import GeminiClient, LLMError
from app.services.preprocess import normalize_text
from app.services.retriever import RetrievedChunk, TfidfRetriever, load_chunks
from app.services.sales_history import strip_misplaced_timestamp

log = logging.getLogger(__name__)

GREETING_RE = re.compile(
    r"^(halo|hallo|hai|hi|hello|hey|pagi|siang|sore|malam|selamat (pagi|siang|sore|malam)"
    r"|assalamualaikum|permisi|p|terima kasih|oke|siap|mantap)\b"
)

MSG_GREETING = (
    "Halo Kak, selamat datang di Marching Pose! Saya asisten virtual yang siap membantu "
    "informasi seputar seragam, alat drumband, dan cara pemesanan. Ada yang bisa saya bantu?"
)
MSG_REFUSAL = (
    "Mohon maaf Kak, saya hanya dapat membantu pertanyaan seputar produk, pemesanan, dan "
    "layanan Marching Pose (seragam dan peralatan drumband). Ada yang ingin ditanyakan "
    "tentang produk kami?"
)
MSG_NO_CONTEXT = (
    "Mohon maaf Kak, saya hanya dapat membantu pertanyaan seputar produk, pemesanan, dan "
    "layanan Marching Pose, dan informasi yang Kakak tanyakan belum tersedia. Jika pertanyaan "
    "Kakak terkait produk atau pesanan, silakan hubungi owner melalui WhatsApp."
)
MSG_COMPLAINT = (
    "Mohon maaf atas ketidaknyamanannya, Kak. Keluhan Kakak perlu ditangani langsung oleh "
    "owner Marching Pose agar bisa segera dicek. Silakan hubungi owner melalui WhatsApp, "
    "sertakan ID pesanan jika ada."
)
MSG_COMPLAINT_SUFFIX = "\n\nSilakan hubungi owner melalui WhatsApp agar keluhan Kakak segera ditindaklanjuti."
# Pesan berintent "lainnya" kebanyakan sapaan/di luar topik, jadi dokumen harus jauh lebih mirip
# agar dianggap info toko. Uji: info toko asli skor >= 0.42, pertanyaan di luar topik <= 0.33.
LAINNYA_SCORE_FACTOR = 1.8
# skor minimal agar jawaban keluhan dari FAQ DS dianggap cocok (TF-IDF karakter)
# Uji 14 contoh keluhan: kecocokan benar 0.30-0.58, salah cocok ("ringnya bengkok" -> "Sudah lunas
# belum dikirim") 0.28. Di bawah ambang -> template keluhan umum (tetap diteruskan ke owner).
COMPLAINT_MIN_SCORE = 0.30
# Pertanyaan gabungan ("alamat & jam buka", "harga bass drum dan alamat toko") dipecah per
# bagian; tiap bagian dicari sendiri agar satu topik tidak memonopoli dokumen konteks.
PART_SPLIT_RE = re.compile(r"\s*(?:[&,;?+/]|\bdan\b|\bserta\b|\bterus\b|\btrus\b)\s*", re.IGNORECASE)
PART_TOP_K = 2       # dokumen teratas per bagian yang ditambahkan
MAX_CONTEXT_DOCS = 6  # batas dokumen yang dikirim ke Gemini


def _question_parts(message: str) -> list[str]:
    # buang emoji/tanda baca di tepi bagian (tombol FE: "📍 Alamat & jam operasional toko?")
    parts = [re.sub(r"^\W+|\W+$", "", p) for p in PART_SPLIT_RE.split(message)]
    return [p for p in parts if sum(ch.isalpha() for ch in p) >= 4]


MSG_FALLBACK_PREFIX = (
    "Mohon maaf Kak, asisten AI sedang tidak dapat merangkai jawaban saat ini. "
    "Berikut informasi yang paling relevan:\n\n"
)
MSG_FALLBACK_SUFFIX = "\n\nUntuk informasi lebih lanjut, silakan hubungi owner melalui WhatsApp."


@dataclass
class ChatResult:
    answer: str
    intent: str
    confidence: float
    route: str  # rag | handoff | greeting | refusal
    handoff: bool = False
    fallback: bool = False
    whatsapp_url: str | None = None
    sources: list[dict] = field(default_factory=list)


def whatsapp_url(text: str) -> str | None:
    digits = re.sub(r"\D", "", settings.owner_wa_number)
    if not digits:
        return None
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    return f"https://wa.me/{digits}?text={quote(text)}"


def _load_prompt(name: str) -> str:
    return (settings.prompts_dir / name).read_text(encoding="utf-8").strip()


def _load_few_shot() -> list[dict]:
    path = settings.prompts_dir / "few_shot.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    turns = []
    for ex in data.get("customer", []):
        turns.append({"role": "user", "text": ex["user"]})
        turns.append({"role": "model", "text": ex["assistant"]})
    return turns


def _format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n".join(f"[{i}] {c.title}: {c.text}" for i, c in enumerate(chunks, 1))


class ChatService:
    def __init__(self, classifier: IntentClassifier, retriever, llm: GeminiClient, history=None):
        self.classifier = classifier
        self.retriever = retriever
        self.llm = llm
        self.history = history  # SalesHistory dari dataset tim DS (opsional)
        self.customer_prompt = _load_prompt("customer_system.txt")
        self.owner_prompt = _load_prompt("owner_system.txt")
        self.few_shot = _load_few_shot()
        # jawaban keluhan dari FAQ tim DS (source "keluhan" di kb_chunks.jsonl)
        complaints = [c for c in load_chunks(settings.kb_path) if c.source == "keluhan"]
        self.complaint_retriever = TfidfRetriever(complaints) if complaints else None

    # ---------------- pelanggan ----------------
    def customer(self, message: str) -> ChatResult:
        pred = self.classifier.predict(message)
        intent, conf = pred.intent, pred.confidence
        low_conf = conf < settings.confidence_threshold

        if intent == "keluhan" and not low_conf:
            return self._complaint_answer(message, intent, conf)
        if intent == "lainnya" and not low_conf:
            if GREETING_RE.match(normalize_text(message)):
                return ChatResult(MSG_GREETING, intent, conf, "greeting")
            # info toko (jam buka, alamat) dijawab dari KB; topik di luar usaha ditolak
            return self._rag_answer(message, intent, conf, no_context_msg=MSG_REFUSAL, score_factor=LAINNYA_SCORE_FACTOR)

        return self._rag_answer(message, intent, conf)

    def _complaint_answer(self, message: str, intent: str, conf: float) -> ChatResult:
        """Keluhan tidak dijawab LLM: pakai jawaban FAQ tim DS yang paling mirip, lalu handoff."""
        answer, sources = MSG_COMPLAINT, []
        if self.complaint_retriever:
            best = self.complaint_retriever.search(message, k=1)[0]
            if best.score >= COMPLAINT_MIN_SCORE:
                answer = _fallback_text(best) + MSG_COMPLAINT_SUFFIX
                sources = [{"title": best.title, "source": best.source, "score": best.score}]
        return ChatResult(
            answer, intent, conf, "handoff", handoff=True, sources=sources,
            whatsapp_url=whatsapp_url(f"Halo Marching Pose, saya ingin menyampaikan keluhan: {message}"),
        )

    def _search(self, message: str, k: int) -> list[RetrievedChunk]:
        """Cari dengan pertanyaan utuh, lalu tambahkan dokumen teratas tiap bagian pertanyaan."""
        found = {c.id: c for c in self.retriever.search(message, k=k)}
        must: set[str] = set()  # dokumen teratas tiap bagian selalu ikut
        parts = _question_parts(message)
        if len(parts) > 1:
            for part in parts:
                hits = self.retriever.search(part, k=PART_TOP_K)
                if hits:
                    must.add(hits[0].id)
                for c in hits:
                    if c.id not in found or c.score > found[c.id].score:
                        found[c.id] = c
        ranked = sorted(found.values(), key=lambda c: c.score, reverse=True)
        keep = [c for c in ranked if c.id in must]
        keep += [c for c in ranked if c.id not in must][: max(0, MAX_CONTEXT_DOCS - len(keep))]
        return sorted(keep, key=lambda c: c.score, reverse=True)

    def _rag_answer(
        self, message: str, intent: str, conf: float,
        no_context_msg: str = MSG_NO_CONTEXT, score_factor: float = 1.0,
    ) -> ChatResult:
        chunks = self._search(message, k=settings.retriever_top_k)
        # score_factor hanya menjadi gerbang (dokumen teratas harus sangat mirip). Setelah lolos,
        # dokumen lain cukup ambang normal agar pertanyaan gabungan ("alamat dan jam buka")
        # tidak kehilangan bagian keduanya.
        if not chunks or max(c.score for c in chunks) < self.retriever.min_score * score_factor:
            chunks = []
        relevant = [c for c in chunks if c.score >= self.retriever.min_score]
        sources = [{"title": c.title, "source": c.source, "score": c.score} for c in relevant]
        wa = whatsapp_url(f"Halo Marching Pose, saya ingin bertanya: {message}")

        # Guardrail: tidak ada dokumen relevan -> kemungkinan besar di luar konteks usaha
        # atau belum ada di knowledge base. Tolak dengan sopan tanpa memanggil LLM.
        if not relevant:
            return ChatResult(no_context_msg, intent, conf, "refusal", whatsapp_url=wa)

        user_turn = (
            f"KONTEKS:\n{_format_context(relevant)}\n\n"
            f"INTENT TERDETEKSI: {intent} (confidence {conf:.2f})\n"
            f"PERTANYAAN PELANGGAN: {message}"
        )
        try:
            answer = self.llm.generate(self.customer_prompt, self.few_shot + [{"role": "user", "text": user_turn}])
            return ChatResult(answer, intent, conf, "rag", sources=sources, whatsapp_url=wa)
        except LLMError as exc:
            log.warning("Fallback RAG tanpa LLM: %s", exc)
            answer = MSG_FALLBACK_PREFIX + _fallback_text(relevant[0]) + MSG_FALLBACK_SUFFIX
            return ChatResult(answer, intent, conf, "rag", fallback=True, sources=sources, whatsapp_url=wa)

    # ---------------- owner ----------------
    def owner(self, question: str, sales_context: dict) -> str:
        """Angka HANYA berasal dari sales_context (dihitung backend dari PostgreSQL) dan rekap
        historis tim DS (dihitung scripts/build_sales_history.py). Gemini hanya merangkai narasi.
        Error LLM diteruskan ke router -> HTTP 429/503/504."""
        sales_context = complete_regions(sales_context)
        user_turn = (
            "DATA PENJUALAN (sumber kebenaran, dihitung dari database):\n"
            f"{json.dumps(sales_context, ensure_ascii=False, indent=2)}\n\n"
        )
        hist = self.history.context_for(question, sales_context) if self.history else None
        if hist:
            user_turn += (
                "DATA HISTORIS DATASET TIM DS (rekap per sumber: asli, simulasi, gabungan):\n"
                f"{json.dumps(hist, ensure_ascii=False, separators=(',', ':'))}\n\n"
            )
        user_turn += f"PERTANYAAN OWNER: {question}"
        answer = self.llm.generate(self.owner_prompt, [{"role": "user", "text": user_turn}], max_tokens=700)
        if self.history:
            answer = strip_misplaced_timestamp(answer, question, sales_context)
        return answer


def complete_regions(sales_context: dict) -> dict:
    """Backend hanya mengirim wilayah yang ada pesanannya. Lengkapi ketujuh wilayah dengan 0 agar
    Gemini menjawab "belum ada pesanan" untuk wilayah kosong, bukan "data belum tersedia".
    Bucket lain dari backend ("Tidak diketahui", "Lainnya") dipertahankan apa adanya."""
    rows = sales_context.get("omzet_per_wilayah_bulan_ini")
    if not isinstance(rows, list):
        return sales_context
    present = {r.get("wilayah") for r in rows if isinstance(r, dict)}
    missing = [{"wilayah": w, "total_omzet": 0, "jumlah_pesanan": 0} for w in WILAYAH if w not in present]
    if not missing:
        return sales_context
    return {**sales_context, "omzet_per_wilayah_bulan_ini": rows + missing}


def _fallback_text(chunk: RetrievedChunk) -> str:
    # untuk FAQ/keluhan, tampilkan jawabannya saja
    if chunk.source in ("faq", "keluhan") and "Jawaban:" in chunk.text:
        return chunk.text.split("Jawaban:", 1)[1].strip()
    return chunk.text
