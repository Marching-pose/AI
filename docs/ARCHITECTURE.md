# Arsitektur Gen AI — Marching Pose

```
 React (Frontend)
      │  Axios
      ▼
 Express (Backend) ── PostgreSQL (pesanan, transaksi, chat_logs)
      │  HTTP + header X-API-Key        (API key Gemini tidak pernah ada di frontend)
      ▼
 ┌──────────────────── FastAPI Gen AI Service (repo Marching-pose/AI) ────────────┐
 │ 1. Validasi input (Pydantic)            app/schemas.py                          │
 │ 2. Preprocessing                        app/services/preprocess.py              │
 │ 3. Intent classifier (MAIN QUEST)       app/services/classifier.py              │
 │       │ intent + confidence             models/intent_clf.joblib                │
 │       ├─ tanya_produk / pemesanan ─► Hybrid retriever (Chroma + TF-IDF)         │
 │       │                              ─► Gemini Flash + system prompt + few-shot │
 │       │        (tidak ada dokumen relevan ─► penolakan sopan, tanpa LLM)        │
 │       ├─ keluhan ──────────────────► jawaban FAQ keluhan tim DS + handoff ke   │
 │       │                              owner (link WhatsApp), tanpa LLM           │
 │       └─ lainnya ──► sapaan → template │ info toko (jam buka, alamat) → RAG     │
 │                      (ambang dokumen 1,8× lebih ketat) │ tidak relevan → tolak  │
 │    confidence < 0.5 ───────────────► jalur RAG (prompt tetap menolak topik luar)│
 │ 4. Fallback: Gemini kuota habis / timeout / mati ─► jawaban dari dokumen        │
 │    paling relevan + link WhatsApp owner (fallback=true, tetap HTTP 200)         │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

## Komponen

| Komponen | Teknologi | Peran di checklist |
|---|---|---|
| Klasifikasi intent | scikit-learn: TF-IDF (kata + karakter) + LogisticRegression | **Main Quest**: model AI buatan sendiri, preprocessing, perbandingan ≥2 model |
| Generator jawaban | Gemini API (model Flash) melalui `google-genai` | Main Quest: fitur generatif tambahan |
| Embedding | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Side Quest RAG |
| Vector database | ChromaDB (persisten di `vectorstore/`, dibangun otomatis dari KB) | Side Quest RAG |
| Knowledge base | `data/processed/kb_chunks.jsonl`: katalog resmi owner, profil, kebijakan, FAQ tim DS (175 chunk) | Side Quest RAG |
| Serving | FastAPI + Swagger `/docs` | Main Quest: REST API; Side Quest: dokumentasi API |

## Chatbot owner

Express menghitung ringkasan penjualan dari PostgreSQL, lalu mengirimnya di field `sales_context` ke `/api/v1/chat/owner`. Gemini hanya merangkai penjelasan, sehingga angka selalu sama dengan catatan transaksi dan layanan Gen AI tidak perlu akses ke database.

Untuk periode di luar `sales_context`, layanan menambahkan rekap historis dari dataset transaksi tim DS (`data/processed/sales_history.json`, dibuat oleh `scripts/build_sales_history.py`). Rekap dipisah per sumber: asli, simulasi, dan gabungan. Secara bawaan hanya data asli yang dikirim ke Gemini; data simulasi hanya dikirim jika diminta atau jika periode itu tidak punya data asli, dan selalu diberi label "bukan pembukuan nyata".

## Alur data

```
data/raw/catalog_official.json (katalog & harga resmi owner) ─┐
data/raw/business_info|ordering_policy|payment_policy.json ───┼─► scripts/build_knowledge_base.py ─► data/processed/kb_chunks.jsonl ─► Chroma
data/raw/faq_knowledge_base.csv (FAQ tim DS) ─────────────────┘                                  └► data/processed/catalog.json
catalog.json ──► scripts/generate_intent_dataset.py ──► data/processed/intent_dataset.csv (sintetis)
intent_dataset.csv + pertanyaan faq_knowledge_base.csv (+ intent_real.csv) ──► scripts/train_intent.py ──► models/intent_clf.joblib
```

## Deploy

Layanan dikemas dengan `Dockerfile` dan di-deploy ke **Hugging Face Spaces (SDK Docker, CPU gratis)**. Platform ini dipilih karena RAM-nya cukup untuk PyTorch dan model embedding. Variabel rahasia (`GEMINI_API_KEY`, `SERVICE_API_KEY`, `OWNER_WA_NUMBER`) diisi di menu *Settings → Secrets* Space.
URL Space diberikan ke tim Full-Stack sebagai `GENAI_BASE_URL`.
Jika memakai layanan dengan RAM kecil (misalnya Render free), set `RETRIEVER_BACKEND=tfidf` dan hapus `torch`/`sentence-transformers` dari image.
