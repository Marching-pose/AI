# Kontrak API — Layanan Gen AI Marching Pose

Status: **DRAFT untuk disepakati bersama tim Full-Stack** sebelum integrasi.
Swagger interaktif: `GET {BASE_URL}/docs` · OpenAPI JSON: `GET {BASE_URL}/openapi.json`

## Aturan umum

- Hanya **backend Express** yang memanggil layanan ini. Frontend tidak memanggil layanan Gen AI langsung, agar API key dan URL tetap aman di server.
- Setiap request ke `/api/v1/*` wajib membawa header `X-API-Key: <SERVICE_API_KEY>`.
- Body dan response memakai JSON UTF-8. Panjang teks maksimal 500 karakter.
- Timeout yang disarankan di sisi Express adalah **20 detik**. Jika layanan tidak merespons, tampilkan pesan umum dan tombol WhatsApp owner.
- Express menyimpan setiap request dan response chat ke tabel `chat_logs` (riwayat inferensi, Side Quest Full-Stack).

### Format error (semua endpoint)

```json
{ "error": { "code": "INVALID_INPUT", "message": "message: Teks tidak boleh kosong." } }
```

| HTTP | code | Kapan terjadi | Saran tampilan di frontend |
|---|---|---|---|
| 401 | `UNAUTHORIZED` | `X-API-Key` salah atau tidak ada | (bug konfigurasi, jangan ditampilkan ke user) |
| 422 | `INVALID_INPUT` | teks kosong, lebih dari 500 karakter, atau field wajib hilang | "Pesan tidak boleh kosong / terlalu panjang." |
| 429 | `LLM_QUOTA_EXCEEDED` | kuota Gemini habis (hanya `/chat/owner`) | "Asisten sedang sibuk, coba lagi beberapa menit." |
| 503 | `LLM_UNAVAILABLE` / `MODEL_NOT_LOADED` | Gemini atau model tidak tersedia | "Asisten AI sedang tidak tersedia." |
| 504 | `LLM_TIMEOUT` | Gemini terlalu lama merespons (hanya `/chat/owner`) | "Asisten lambat merespons, coba lagi." |
| 500 | `INTERNAL_ERROR` | error tak terduga | pesan umum |

> `/chat/customer` **tidak** mengembalikan 429/503/504 saat Gemini gagal. Endpoint ini tetap merespons 200 dengan `fallback: true` dan jawaban diambil dari knowledge base, supaya chat pelanggan tidak pernah "mati".

---

## `GET /health`

```json
{ "status": "ok", "model_loaded": true, "retriever": "chroma", "llm_configured": true }
```

## `POST /api/v1/predict-intent`

Mengklasifikasikan maksud (intent) pertanyaan pelanggan dengan model buatan tim (Main Quest).

Request:
```json
{ "text": "Harga snare drum berapa kak?" }
```
Response 200:
```json
{
  "intent": "tanya_produk",
  "confidence": 0.91,
  "probabilities": { "tanya_produk": 0.91, "pemesanan": 0.05, "lainnya": 0.03, "keluhan": 0.01 }
}
```
Daftar intent: `tanya_produk`, `pemesanan`, `keluhan`, `lainnya`.

## `POST /api/v1/chat/customer`

Chatbot pelanggan di website. Intent menentukan rute: RAG + Gemini, handoff ke owner, sapaan, atau penolakan.

Request:
```json
{ "message": "Bisa custom warna seragam kak?", "session_id": "optional-id-dari-frontend" }
```
Response 200:
```json
{
  "answer": "Bisa, Kak. Seragam dapat dipesan dengan kombinasi warna, ukuran, dan bahan sesuai kebutuhan ...",
  "intent": "tanya_produk",
  "confidence": 0.87,
  "route": "rag",
  "handoff": false,
  "fallback": false,
  "whatsapp_url": "https://wa.me/62812xxxxxxx?text=Halo%20Marching%20Pose%2C%20saya%20ingin%20bertanya%3A%20...",
  "sources": [ { "title": "Warna seragam custom", "source": "faq", "score": 0.71 } ],
  "session_id": "optional-id-dari-frontend"
}
```

| Field | Arti untuk frontend |
|---|---|
| `route` | `rag` (jawaban dari knowledge base, termasuk info toko seperti jam buka/alamat), `handoff` (keluhan: jawaban dari FAQ keluhan + diteruskan ke owner, tanpa LLM), `greeting`, `refusal` (di luar konteks) |
| `handoff` | `true` → tampilkan tombol **"Hubungi Owner via WhatsApp"** dengan `whatsapp_url` secara menonjol |
| `fallback` | `true` → Gemini gagal; tampilkan jawaban seperti biasa (sudah berisi arahan ke owner) |
| `whatsapp_url` | link WhatsApp berisi pesan yang sudah terisi; `null` jika `OWNER_WA_NUMBER` belum diisi |
| `sources` | opsional ditampilkan. Nilai `source`: `katalog`, `faq`, `keluhan`, `profil`, `pemesanan`, `pembayaran` |

## `POST /api/v1/chat/owner`

Chatbot owner di dashboard admin. **Express menghitung angka dari PostgreSQL**, lalu Gemini hanya merangkai penjelasannya. Gemini tidak pernah mengarang angka.

Request:
```json
{
  "question": "Bagaimana omzet bulan ini dibanding bulan lalu?",
  "sales_context": {
    "periode": "2026-11",
    "total_omzet": 48250000,
    "jumlah_pesanan": 37,
    "produk_terlaris": [ { "item": "Baju Seragam Drumband", "jumlah": 120, "omzet": 23400000 } ],
    "status_pesanan": { "menunggu_dp": 4, "dalam_produksi": 9, "siap_kirim": 2, "selesai": 22 },
    "periode_sebelumnya": { "periode": "2026-10", "total_omzet": 39100000, "jumlah_pesanan": 30 }
  }
}
```
Response 200:
```json
{ "answer": "Omzet November 2026 sebesar Rp 48.250.000 dari 37 pesanan, naik Rp 9.150.000 dibanding Oktober (Rp 39.100.000) ..." }
```

Isi `sales_context` bebas (JSON object), tetapi **disarankan** memakai field di atas. Usulan endpoint Express yang menyiapkannya: `GET /api/v1/reports/summary?period=YYYY-MM`.
