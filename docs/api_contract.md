# Kontrak API — Layanan Gen AI Marching Pose

Status: **DRAFT untuk disepakati bersama tim Full-Stack** sebelum integrasi.
Swagger interaktif: `GET {BASE_URL}/docs` · OpenAPI JSON: `GET {BASE_URL}/openapi.json`

## Aturan umum

- Hanya **backend Express** yang memanggil layanan ini. Frontend tidak memanggil layanan Gen AI langsung, agar API key dan URL tetap aman di server.
- Setiap request ke `/api/v1/*` wajib membawa header `X-API-Key: <SERVICE_API_KEY>`.
- Body dan response memakai JSON UTF-8. Panjang teks maksimal 500 karakter.
- Timeout di sisi Express adalah **20 detik**. Timeout Gemini di layanan ini **15 detik** (`LLM_TIMEOUT_SECONDS`, tanpa retry), sehingga `LLM_TIMEOUT` atau jawaban fallback selalu terkirim sebelum Express memutus request.
- Express menyimpan setiap chat, **dari pelanggan maupun owner**, ke tabel **`chatbot_logs`** beserta intent, confidence, route, handoff, fallback, kode error, dan latensi (riwayat inferensi, Side Quest Full-Stack).
- `OWNER_WA_NUMBER` di layanan Gen AI diisi dengan nomor yang sama seperti di backend, supaya link WhatsApp selalu konsisten.

### Format error (semua endpoint)

```json
{ "error": { "code": "INVALID_INPUT", "message": "message: Teks tidak boleh kosong." } }
```

Semua error memakai bentuk ini, **termasuk** error validasi FastAPI dan 404/405. Layanan ini tidak pernah mengembalikan bentuk bawaan `{"detail": [...]}`.

| HTTP | code | Kapan terjadi | Saran tampilan di frontend |
|---|---|---|---|
| 401 | `UNAUTHORIZED` | `X-API-Key` salah atau tidak ada | (bug konfigurasi, jangan ditampilkan ke user) |
| 422 | `INVALID_INPUT` | teks kosong, lebih dari 500 karakter, atau field wajib hilang | "Pesan tidak boleh kosong / terlalu panjang." |
| 429 | `LLM_QUOTA_EXCEEDED` | kuota Gemini habis (hanya `/chat/owner`) | "Asisten sedang sibuk, coba lagi beberapa menit." |
| 503 | `LLM_UNAVAILABLE` / `MODEL_NOT_LOADED` | Gemini atau model tidak tersedia | "Asisten AI sedang tidak tersedia." |
| 504 | `LLM_TIMEOUT` | Gemini terlalu lama merespons, lebih dari 15 detik (hanya `/chat/owner`) | "Asisten lambat merespons, coba lagi." |
| 404 / 405 | `NOT_FOUND` / `METHOD_NOT_ALLOWED` | path atau method salah | (bug integrasi, jangan ditampilkan ke user) |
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
  "whatsapp_url": "https://wa.me/628122951360?text=Halo%20Marching%20Pose%2C%20saya%20ingin%20bertanya%3A%20...",
  "sources": [ { "title": "Warna seragam custom", "source": "faq", "score": 0.71 } ],
  "session_id": "optional-id-dari-frontend"
}
```

| Field | Arti untuk frontend |
|---|---|
| `intent` | salah satu dari 4 intent. **Bisa `null`** jika jawaban berasal dari fallback backend (lihat di bawah) |
| `confidence` | angka 0–1 dari model intent (disimpan ke `chatbot_logs` untuk evaluasi). **Bisa `null`** pada fallback backend |
| `route` | `rag` (jawaban dari knowledge base, termasuk info toko seperti jam buka/alamat), `handoff` (keluhan: jawaban dari FAQ keluhan + diteruskan ke owner, tanpa LLM), `greeting`, `refusal` (di luar konteks) |
| `handoff` | `true` → tampilkan tombol **"Hubungi Owner via WhatsApp"** dengan `whatsapp_url` secara menonjol |
| `fallback` | `true` → Gemini gagal; tampilkan jawaban seperti biasa (sudah berisi arahan ke owner) |
| `whatsapp_url` | link WhatsApp berisi pesan yang sudah terisi; `null` jika `OWNER_WA_NUMBER` belum diisi |
| `sources` | opsional ditampilkan. Nilai `source`: `katalog`, `faq`, `keluhan`, `profil`, `pemesanan`, `pembayaran` |

#### Fallback dari backend (layanan AI tidak bisa dihubungi)

Jika layanan Gen AI mati, lambat (lebih dari `GENAI_TIMEOUT_MS`, bawaan 20 detik), atau error, **Express sendiri** yang menjawab `POST /chatbot/customer` ke frontend dengan status **200**. Express juga mengganti nama field: `answer` → `reply`, `whatsapp_url` → `wa_url`.

```json
{
  "reply": "Maaf, asisten sedang tidak dapat menjawab. Silakan hubungi owner Marching Pose lewat WhatsApp.",
  "intent": null,
  "confidence": null,
  "route": "fallback",
  "handoff": true,
  "fallback": true,
  "wa_url": "https://wa.me/62...",
  "sources": [],
  "session_id": "..."
}
```

Frontend harus siap menerima `intent` dan `confidence` bernilai `null` serta `route: "fallback"`. Nilai `route` ini hanya dibuat Express; respons dari layanan Gen AI sendiri selalu berisi intent dan confidence (tidak pernah `null`) dan `route` salah satu dari `rag`, `handoff`, `greeting`, `refusal`.

## `POST /api/v1/chat/owner`

Chatbot owner di dashboard admin. Jika layanan Gen AI gagal, Express menjawab sendiri dengan ringkasan templat dari angka `sales_context` (HTTP 200, `fallback: true`). Setiap pertanyaan dikirim tanpa riwayat percakapan, jadi pertanyaan lanjutan seperti "kalau bulan sebelumnya?" tidak dipahami; owner perlu menyebut periodenya.

**Express menghitung angka dari PostgreSQL setiap kali owner bertanya** (real-time), lalu mengirimnya di `sales_context`. Gemini hanya merangkai penjelasan dan tidak pernah menghitung atau mengarang angka. Layanan Gen AI tidak punya akses ke database.

**Data historis (tanpa perubahan request/response):** untuk periode yang tidak ada di `sales_context` (misalnya "omzet Juli 2026" atau "tahun 2024"), layanan Gen AI memakai rekap dataset transaksi tim DS yang sudah tersimpan di layanan. Jawaban selalu menyebut sumbernya: **data transaksi asli** (bawaan), atau **data simulasi / gabungan tim DS** (hanya jika owner memintanya atau data asli periode itu tidak ada, dengan keterangan bukan pembukuan nyata). Jika periode ada di `sales_context`, angka dari backend yang dipakai.

```
Owner bertanya di dashboard → Express query PostgreSQL saat itu juga → POST /api/v1/chat/owner
{question, sales_context} → Gemini menjelaskan angka → jawaban ke dashboard
```

Request:
```json
{
  "question": "Bagaimana omzet bulan ini dibanding bulan lalu?",
  "sales_context": {
    "dihitung_pada": "2026-12-07T14:00:00+07:00",
    "hari_ini":   { "tanggal": "2026-12-07", "total_omzet": 1850000, "jumlah_pesanan": 2 },
    "bulan_ini":  { "periode": "2026-12", "total_omzet": 12400000, "jumlah_pesanan": 9, "berjalan": true },
    "bulan_lalu": { "periode": "2026-11", "total_omzet": 48250000, "jumlah_pesanan": 37 },
    "produk_terlaris_bulan_ini": [
      { "item": "Seragam Drumband", "jumlah": 60, "omzet": 11340000 },
      { "item": "Topi Drumband", "jumlah": 10, "omzet": 480000 }
    ],
    "status_pesanan_aktif": { "menunggu_dp": 4, "dalam_produksi": 9, "siap_kirim": 2 },
    "selesai_bulan_ini": 5,
    "pembayaran": { "sisa_pelunasan": 15600000, "pesanan_belum_lunas": 6 },
    "omzet_per_wilayah_bulan_ini": [
      { "wilayah": "D.I. Yogyakarta", "total_omzet": 4200000, "jumlah_pesanan": 3 },
      { "wilayah": "Jawa Non-DIY", "total_omzet": 8200000, "jumlah_pesanan": 6 }
    ]
  }
}
```
Response 200:
```json
{ "answer": "Per 7 Desember 2026 pukul 14.00, omzet Desember sementara Rp 12.400.000 dari 9 pesanan. Bulan lalu (November) omzet Rp 48.250.000 dari 37 pesanan; karena Desember masih berjalan, angka ini belum bisa dibandingkan langsung ..." }
```

### Isi `sales_context` yang disarankan

Express **selalu mengirim paket yang sama** setiap kali owner bertanya, apa pun pertanyaannya. Backend tidak perlu memahami pertanyaan; Gemini yang memilih angka yang relevan. Field bersifat opsional (kirim yang sudah tersedia), tetapi `sales_context` tidak boleh kosong.

| Field | Isi | Contoh pertanyaan yang terjawab |
|---|---|---|
| `dihitung_pada` | Waktu query dijalankan (ISO 8601, WIB) | semua jawaban menyebut "per tanggal/jam ..." |
| `hari_ini` | Omzet & jumlah pesanan hari ini | "hari ini ada pesanan?" |
| `bulan_ini` | Omzet & jumlah pesanan bulan berjalan, `berjalan: true` | "omzet bulan ini berapa?" |
| `bulan_lalu` | Omzet & jumlah pesanan bulan sebelumnya (penuh) | "naik atau turun dari bulan lalu?" |
| `produk_terlaris_bulan_ini` | Top 5 produk berdasarkan jumlah unit | "produk apa yang paling laku?" |
| `status_pesanan_aktif` | Jumlah pesanan per status **saat ini** (belum selesai) | "berapa yang belum DP?" |
| `selesai_bulan_ini` | Jumlah pesanan berstatus selesai pada bulan ini | "berapa pesanan yang sudah selesai?" |
| `pembayaran` | Total sisa pelunasan & jumlah pesanan belum lunas | "masih ada tagihan berapa?" |
| `omzet_per_wilayah_bulan_ini` | Omzet per wilayah (7 wilayah seperti data DS) | "pelanggan luar Jogja banyak?" |

**Definisi yang perlu disamakan dengan dashboard DS:**
- **Omzet** (`total_omzet`) = Σ `orders.final_total`, yaitu **harga final yang sudah disepakati** (PRD backend BR-08). Pesanan yang harganya **masih estimasi tidak masuk omzet**, tetapi **tetap dihitung** di `jumlah_pesanan`. Akibatnya `jumlah_pesanan` bisa lebih dari 0 sementara `total_omzet` 0; chatbot menjelaskan bahwa harga final pesanan tersebut belum disepakati.
- Acuannya **tanggal pesanan dibuat (WIB)**. Pesanan yang **dibatalkan tidak dihitung**.
- `pembayaran.sisa_pelunasan` = Σ (`final_total` − `paid_amount`) untuk pesanan non-batal yang `final_total`-nya sudah terisi dan belum lunas (posisi saat ini, semua periode).
- Data historis tim DS (lihat di atas) memakai `Total_Harga`, karena dataset DS tidak memiliki status harga estimasi/final.
- `selesai_bulan_ini` dihitung dari **waktu pesanan benar-benar selesai**, bukan dari perkiraan tanggal selesai.
- Nominal dalam Rupiah (integer, tanpa titik).

**Data kosong:** Express hanya mengirim wilayah di `omzet_per_wilayah_bulan_ini` yang **ada pesanannya**. Layanan Gen AI melengkapi sisa dari 7 wilayah dengan nilai `0` sebelum dikirim ke Gemini, sehingga pertanyaan seperti "ada pesanan dari Papua?" dijawab "belum ada pesanan", bukan "data belum tersedia". Selain 7 wilayah, Express dapat mengirim `"Tidak diketahui"` (provinsi kosong) dan `"Lainnya"` (provinsi tidak dikenali); keduanya disebut apa adanya oleh chatbot. `produk_terlaris_bulan_ini` bisa berupa `[]`, dan omzet bisa `0`. Chatbot menjawab "belum ada pesanan" untuk nilai 0 atau `[]`, dan tidak mengarang angka.

Pertanyaan periode lain dijawab dari rekap historis dataset tim DS (lihat di atas). Jika periode itu juga tidak ada di dataset DS, chatbot menjawab jujur bahwa datanya belum tersedia dan mengarahkan owner ke menu laporan.

### Data yang perlu disiapkan backend

Cara mengambil data dari database diserahkan ke tim backend. Yang dibutuhkan chatbot hanyalah hasil hitungannya, dengan aturan berikut. Semua tanggal memakai zona waktu **WIB** dan semua perhitungan omzet **tidak menyertakan pesanan yang dibatalkan**.

| Field | Yang perlu dihitung |
|---|---|
| `dihitung_pada` | Tanggal dan jam saat data diambil. |
| `hari_ini` | Total nilai pesanan dan jumlah pesanan yang **tanggal pesanannya hari ini**. |
| `bulan_ini` | Total nilai pesanan (definisi omzet di atas) dan jumlah pesanan sejak **tanggal 1 bulan ini sampai sekarang**. Sertakan `berjalan: true` karena bulan belum selesai. |
| `bulan_lalu` | Total nilai pesanan dan jumlah pesanan selama **satu bulan penuh sebelumnya** (tanggal 1 sampai akhir bulan). |
| `produk_terlaris_bulan_ini` | Lima produk dengan **jumlah unit terbanyak** pada pesanan bulan ini, masing-masing dengan jumlah unit dan total nilainya. |
| `status_pesanan_aktif` | Jumlah pesanan yang **saat ini** berstatus menunggu DP, dalam produksi, dan siap kirim (tidak dibatasi bulan). |
| `selesai_bulan_ini` | Jumlah pesanan yang **benar-benar selesai** (berdasarkan waktu selesai) pada bulan ini. |
| `pembayaran` | Untuk pesanan yang harga finalnya sudah disepakati dan belum lunas: **total sisa tagihan** (harga final dikurangi pembayaran yang sudah masuk, termasuk DP) dan **jumlah pesanannya**. |
| `omzet_per_wilayah_bulan_ini` | Total nilai dan jumlah pesanan bulan ini **per wilayah**, memakai 7 wilayah yang sama dengan data DS (D.I. Yogyakarta, Jawa Non-DIY, Sumatera, Kalimantan, Sulawesi, Bali & Nusa Tenggara, Maluku & Papua). Hanya wilayah yang ada pesanannya yang dikirim (layanan Gen AI melengkapi sisanya dengan 0), ditambah `"Tidak diketahui"` atau `"Lainnya"` bila ada. |

Catatan:
- Nominal dikirim sebagai angka bulat Rupiah tanpa titik, misalnya `12400000`.
- Jika suatu data belum bisa dihitung (misalnya tabel pembayaran belum ada), field tersebut boleh tidak dikirim. Chatbot akan menjawab bahwa data itu belum tersedia.
- Data diambil **ulang setiap kali owner bertanya**, sehingga jawaban chatbot selalu mengikuti kondisi terbaru.

Usulan endpoint Express internal yang menyusun paket ini: `GET /api/v1/reports/summary`. Endpoint yang sama bisa dipakai untuk kartu ringkasan di dashboard, sehingga angka chatbot dan angka dashboard selalu sama.
