"""Membuat ulang kerangka notebook di genAI/notebooks/ (sekali pakai; notebook boleh diedit bebas setelahnya).

Pemakaian: python scripts/make_notebooks.py [--force]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

SETUP = r'''# === Setup: jalan di lokal (VS Code/Jupyter) maupun Google Colab ===
import os, sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not Path("Marching-Pose").exists():
        !git clone https://github.com/ashfandaf/Marching-Pose.git
    os.chdir("Marching-Pose/genAI")
    # versi scikit-learn HARUS sama dengan requirements.txt agar model .joblib bisa dimuat API
    !{sys.executable} -m pip install -q -r requirements-dev.txt
else:
    # notebook dijalankan dari genAI/notebooks/
    if Path.cwd().name == "notebooks":
        os.chdir("..")

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
print("Working dir:", ROOT, "| Colab:", IN_COLAB)'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NB01 = [
    md("""
# 01 — Data Understanding, Dataset Intent & Preprocessing

**Tujuan:** menyiapkan data untuk model klasifikasi intent (Main Quest) dan knowledge base RAG (Side Quest).

**Sumber data**
1. `data/raw/faq_knowledge_base.csv`: FAQ dari tim Data Science (127 pertanyaan berlabel intent + jawaban, sebagian besar berstatus "Sesuai info owner" / "Sesuai katalog owner"). Dipakai sebagai knowledge base **dan** tambahan data latih intent.
2. `data/raw/catalog_official.json`: katalog & harga resmi, disalin dari dokumen teks website owner.
3. `data/raw/business_info.json`, `ordering_policy.json`, `payment_policy.json`: profil usaha, alur pemesanan, pembayaran.
4. Dataset intent **sintetis berbasis template** (`scripts/generate_intent_dataset.py`) untuk menambah variasi kalimat.
5. `data/raw/main_data.csv` (opsional): data transaksi tim DS (149 Asli + 5.000 Simulasi). **Tidak dipakai** untuk harga karena mayoritas simulasi, dan tidak di-commit karena baris Asli memuat nama pelanggan.
"""),
    code(SETUP),
    md("## 1. FAQ dari tim Data Science"),
    code('''import pandas as pd
faq = pd.read_csv(ROOT / "data/raw/faq_knowledge_base.csv")
print(faq.shape)
display(faq.head())
display(faq["intent"].value_counts())
display(faq["status"].value_counts())'''),
    md("""
Catatan: label `lainnya` di FAQ DS mencakup sapaan, pertanyaan di luar topik, **dan info toko** (jam buka, alamat).
Karena itu chatbot tetap mencari jawaban di knowledge base untuk intent `lainnya` (lihat `app/services/chat_service.py`).
Baris berstatus `Fallback` dan sapaan tidak dimasukkan ke knowledge base.
"""),
    md("## 2. Bangun knowledge base RAG"),
    code('''!{sys.executable} scripts/build_knowledge_base.py
import json
catalog = json.loads((ROOT / "data/processed/catalog.json").read_text(encoding="utf-8"))
display(pd.DataFrame(catalog).groupby("kategori").size().rename("jumlah_produk"))
kb = pd.read_json(ROOT / "data/processed/kb_chunks.jsonl", lines=True)
display(kb["source"].value_counts())
kb.sample(5, random_state=0)[["id", "source", "text"]]'''),
    code('''# (opsional) mengapa harga tidak diambil dari data transaksi DS
p = ROOT / "data/raw/main_data.csv"
if p.exists():
    ds = pd.read_csv(p, usecols=["Item_Pesanan", "Harga_Satuan", "Sumber_Data"])
    display(ds["Sumber_Data"].value_counts(normalize=True).round(3))
else:
    print("main_data.csv tidak tersedia (tidak wajib).")'''),
    md("## 3. Dataset intent: sintetis + FAQ tim DS"),
    code('''!{sys.executable} scripts/generate_intent_dataset.py --per-intent 300
syn = pd.read_csv(ROOT / "data/processed/intent_dataset.csv")
ds_q = faq.rename(columns={"contoh_pertanyaan": "text"})[["text", "intent"]].assign(source="faq_ds")
ds_q = ds_q[~ds_q["text"].str.startswith("(")]
df = pd.concat([syn[["text", "intent", "source"]], ds_q], ignore_index=True)
display(df.sample(10, random_state=0))
display(pd.crosstab(df["intent"], df["source"]))
ax = df["intent"].value_counts().plot.bar(title="Jumlah data per intent")
counts = df["intent"].value_counts(); print("Rasio max/min:", round(counts.max() / counts.min(), 2))'''),
    md("""
Jika rasio kelas > 1,5 (tidak seimbang), tangani dengan `class_weight="balanced"` dan/atau menambah data kelas minoritas.
Tuliskan hasil pengecekan ini di README (Side Quest).
"""),
    md("## 4. Preprocessing"),
    code('''from app.services.preprocess import normalize_text
contoh = ["Brp HRG snare drum 14 inch, Kak??", "barangnya gak sampaiii udh 2 minggu!!", "Assalamualaikum min, mau order seragam SD"]
for t in contoh:
    print(f"{t!r:45} -> {normalize_text(t)!r}")'''),
    code('''df["clean"] = df["text"].map(normalize_text)
print("Duplikat setelah preprocessing:", df["clean"].duplicated().sum())
df["n_kata"] = df["clean"].str.split().str.len()
df.groupby("intent")["n_kata"].describe()'''),
]

NB02 = [
    md("""
# 02 — Training & Perbandingan Model Intent

Membandingkan beberapa model dengan **metrik yang sama (macro-F1)**:
MultinomialNB, LogisticRegression (TF-IDF kata), LogisticRegression (TF-IDF kata+karakter), LinearSVC terkalibrasi.

- Split train/test **berbasis grup template** (StratifiedGroupKFold) → kalimat dari template yang sama tidak muncul di train dan test (mencegah kebocoran).
- Model dipilih dari **cross-validation pada train**, lalu di-tuning (GridSearchCV) dan diuji efek augmentasi.
- Evaluasi tambahan pada **holdout manual** (`data/eval/intent_holdout_manual.csv`) yang ditulis terpisah dari template.

Logika lengkap ada di `scripts/train_intent.py` (dipakai juga di luar notebook agar hasil bisa diulang).
"""),
    code(SETUP),
    code('''!{sys.executable} scripts/train_intent.py'''),
    code('''import json
import pandas as pd
m = json.loads((ROOT / "models/metrics.json").read_text(encoding="utf-8"))
rows = [{"model": r["model"], "cv_macro_f1": r["cv_macro_f1"], "test_macro_f1": r["test"]["macro_f1"],
         "holdout_macro_f1": r["holdout_manual"]["macro_f1"]} for r in m["comparison"]]
pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)'''),
    code('''print("Terpilih:", m["best_by_cv"])
print("Tuning:", m["tuning"])
print("Augmentasi:", m["augmentation"])'''),
    code('''import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
cm = m["holdout_confusion_matrix"]
ConfusionMatrixDisplay(confusion_matrix=__import__("numpy").array(cm["matrix"]), display_labels=cm["labels"]).plot(cmap="Blues")
plt.title("Confusion matrix — holdout manual"); plt.show()
pd.DataFrame(m["holdout_errors"])'''),
    md("## Coba model hasil training"),
    code('''from app.services.classifier import IntentClassifier
clf = IntentClassifier(ROOT / "models/intent_clf.joblib")
for t in ["kak snare drum 14 inch ready?", "mau pesan 30 stel seragam SD", "barang saya rusak", "toko buka jam berapa", "resep rendang dong"]:
    p = clf.predict(t); print(f"{t:35} -> {p.intent:13} {p.confidence:.2f}")'''),
    md("""
**Catatan untuk README:** salin tabel dari `docs/model_comparison.md`, jelaskan alasan pemilihan model,
pengaruh tuning & augmentasi, serta keterbatasan data (sintetis + FAQ DS, belum chat asli pelanggan).
Setelah ada pertanyaan nyata dari chat WhatsApp owner (`data/raw/intent_real.csv`), jalankan ulang notebook ini.
"""),
]

NB03 = [
    md("""
# 03 — Evaluasi RAG & Chatbot (termasuk uji ≥10 pertanyaan di luar konteks)

1. Evaluasi retriever: apakah dokumen yang benar muncul di top-k (hit@k).
2. Mencoba chatbot pelanggan end-to-end (butuh `GEMINI_API_KEY` di `.env` atau Colab Secrets).
3. Uji penolakan pertanyaan di luar konteks (`data/eval/ooc_questions.json`) → hasil ke `docs/ooc_test_results.md`.
"""),
    code(SETUP),
    code('''# Di Colab: simpan GEMINI_API_KEY di menu Secrets (ikon kunci), lalu:
if IN_COLAB:
    from google.colab import userdata
    os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
from app.config import settings
from app.services.retriever import build_retriever
retriever = build_retriever(settings.kb_path, settings.vectorstore_dir, settings.embedding_model, settings.retriever_backend)
print("Retriever:", retriever.name)'''),
    md("## 1. Evaluasi retriever (hit@k)"),
    code('''import pandas as pd
# (pertanyaan gaya chat, id chunk yang dianggap benar). Kalimat sengaja BERBEDA dari kalimat FAQ.
# Satu pertanyaan bisa punya beberapa dokumen benar (mis. chunk katalog + FAQ harga produk yang sama).
cases = [
    ("kak bass drum 18 inch brp", {"produk-bass-drum", "faq-harga-bass-drum"}),
    ("sepatu drumband ukuran 38 ada?", {"produk-sepatu-drumband", "faq-sepatu-drumband"}),
    ("bisa kirim ke papua gak", {"faq-pengiriman-barang-besar", "faq-pengiriman-luar-jogja", "pemesanan-pengiriman", "faq-ongkos-kirim"}),
    ("dp nya brp persen", {"faq-pembayaran-dp", "pembayaran-besaran_dp", "faq-dp-wajib"}),
    ("cara order gimana kak", {"faq-cara-pesan", "pemesanan-alur_pemesanan"}),
    ("jual drum head 13 inch?", {"produk-drum-head", "faq-drum-head"}),
    ("paket drumband lengkap buat sd ada?", {"faq-paket-alat-drumband", "produk-paket-hemat-alat-drumband", "produk-paket-best-seller-alat-drumband", "produk-paket-premium-alat-drumband", "kategori-paket-produk"}),
    ("bisa sablon logo sekolah di seragam?", {"faq-seragam-logo-instansi", "faq-custom-desain"}),
    ("harga seragam drumband smp", {"produk-seragam-drumband", "faq-harga-produk"}),
    ("tongkat mayoret warna ungu ada?", {"produk-stick-mayoret", "faq-warna-stick-mayoret", "faq-harga-stick-mayoret"}),
    ("boleh bayar pakai qris?", {"faq-pembayaran-qris-cash", "faq-metode-pembayaran", "pembayaran-metode_pembayaran"}),
    ("jam berapa tokonya tutup", {"faq-jam-buka", "profil-jam_operasional", "faq-jam-buka-sampai-malam"}),
    ("lokasi kantor marching pose dimana", {"faq-alamat-toko", "faq-lokasi-kantor", "profil-alamat_lengkap", "faq-patokan-lokasi"}),
    ("berapa lama bikin seragam 50 stel", {"faq-estimasi-waktu-produksi", "faq-pesanan-jumlah-besar", "pemesanan-estimasi_waktu_produksi", "faq-produksi-sedikit-vs-banyak"}),
    ("beli satu biji boleh?", {"faq-minimal-order", "faq-pesan-satuan", "pemesanan-minimal_order"}),
    ("maskot elang harganya", {"produk-maskot-drumband", "faq-maskot-drumband"}),
]
rows = []
for q, ok in cases:
    hits = [c.id for c in retriever.search(q, k=4)]
    rows.append({"pertanyaan": q, "hit@1": hits[0] in ok, "hit@4": bool(ok & set(hits)), "top4": hits})
res = pd.DataFrame(rows); display(res)
print("hit@1 =", res["hit@1"].mean(), "| hit@4 =", res["hit@4"].mean())

# Bandingkan konfigurasi retriever (tulis hasilnya di README)
from app.services.retriever import load_chunks, TfidfRetriever, ChromaRetriever, HybridRetriever
chunks = load_chunks(settings.kb_path)
configs = {"tfidf": TfidfRetriever(chunks)}
try:
    dense = ChromaRetriever(chunks, settings.vectorstore_dir, settings.embedding_model)
    configs["embedding (chroma)"] = dense
    configs["hybrid (alpha=0.3)"] = HybridRetriever(dense, configs["tfidf"])
except Exception as e:
    print("Embedding tidak tersedia:", e)
summary = []
for name, r in configs.items():
    h = [[c.id for c in r.search(q, k=4)] for q, _ in cases]
    summary.append({"retriever": name,
                    "hit@1": round(sum(x[0] in ok for x, (_, ok) in zip(h, cases)) / len(cases), 2),
                    "hit@4": round(sum(bool(ok & set(x)) for x, (_, ok) in zip(h, cases)) / len(cases), 2)})
pd.DataFrame(summary)'''),
    md("## 2. Chatbot pelanggan end-to-end"),
    code('''from app.services.chat_service import ChatService
from app.services.classifier import IntentClassifier
from app.services.llm import get_llm
llm = get_llm(); print("Gemini aktif:", llm.available)
svc = ChatService(IntentClassifier(settings.model_path), retriever, llm)
for q in ["kak bass drum 16 inch brp", "snare drum satuan ada? brp", "mau pesan 30 stel seragam SD caranya gimana",
          "toko buka jam berapa?", "barang datang rusak kak", "halo kak"]:
    r = svc.customer(q)
    print(f"\\n> {q}\\n[{r.intent} {r.confidence:.2f} | {r.route} | fallback={r.fallback}]\\n{r.answer}")'''),
    md("## 3. Uji pertanyaan di luar konteks (Side Quest, minimal 10)"),
    code('''import json, time
qs = json.loads((ROOT / "data/eval/ooc_questions.json").read_text(encoding="utf-8"))["questions"]
REFUSAL_MARK = "hanya dapat membantu"
rows = []
for q in qs:
    r = svc.customer(q)
    rows.append({"pertanyaan": q, "intent": r.intent, "confidence": r.confidence, "route": r.route,
                 "ditolak": REFUSAL_MARK in r.answer.lower(), "fallback": r.fallback, "jawaban": r.answer})
    time.sleep(1)  # hindari rate limit free tier
ooc = pd.DataFrame(rows); display(ooc)
print(f"Ditolak dengan sopan: {ooc['ditolak'].sum()}/{len(ooc)}")'''),
    code('''lines = ["# Hasil Uji Pertanyaan di Luar Konteks", "",
         f"Gemini aktif: {llm.available} | model: {settings.gemini_model} | retriever: {retriever.name}", "",
         f"**Ditolak dengan sopan: {ooc['ditolak'].sum()}/{len(ooc)}**", "",
         "| # | Pertanyaan | Intent (conf) | Rute | Ditolak | Jawaban |", "|---|---|---|---|---|---|"]
for i, r in ooc.iterrows():
    ans = r["jawaban"].replace("\\n", " ").replace("|", "/")
    lines.append(f"| {i+1} | {r['pertanyaan']} | {r['intent']} ({r['confidence']:.2f}) | {r['route']} | {'ya' if r['ditolak'] else 'TIDAK'} | {ans} |")
(ROOT / "docs/ooc_test_results.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
print("Tersimpan: docs/ooc_test_results.md")'''),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in [
        ("01_dataset_eda_preprocessing.ipynb", NB01),
        ("02_model_training_comparison.ipynb", NB02),
        ("03_rag_chatbot_evaluation.ipynb", NB03),
    ]:
        path = NB_DIR / name
        if path.exists() and not args.force:
            print("lewati (sudah ada):", name)
            continue
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, path)
        print("dibuat:", name)


if __name__ == "__main__":
    main()
