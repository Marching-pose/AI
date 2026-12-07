# Perbandingan Model Klasifikasi Intent

_Dibuat otomatis oleh `scripts/train_intent.py` pada 2026-12-07T14:01:03+00:00 (scikit-learn 1.9.1)._

Sumber data: sintetis_template 1116, faq_ds 122 baris (setelah preprocessing & dedup).

Data: 990 train / 248 test (split berbasis grup template, tidak ada template yang sama di train dan test) + 60 kalimat holdout manual.

| Model | CV macro-F1 (train) | Test macro-F1 | Test akurasi | Holdout manual macro-F1 | Holdout akurasi |
|---|---|---|---|---|---|
| MultinomialNB (TF-IDF kata) | 0.6489 ± 0.0958 | 0.7589 | 0.7742 | 0.7519 | 0.75 |
| LogisticRegression (TF-IDF kata) | 0.7071 ± 0.0623 | 0.8342 | 0.8427 | 0.7835 | 0.7833 |
| LogisticRegression (TF-IDF kata+karakter) **(terpilih)** | 0.7235 ± 0.1029 | 0.8513 | 0.8629 | 0.8508 | 0.85 |
| LinearSVC terkalibrasi (TF-IDF kata+karakter) | 0.7101 ± 0.0901 | 0.8218 | 0.8427 | 0.8045 | 0.8 |

Model dipilih berdasarkan **CV macro-F1 pada data train** (test dan holdout tidak dipakai untuk memilih).

## Hyperparameter tuning
Parameter terbaik: `{'clf__C': '20', 'tfidf__char__ngram_range': '(2, 4)'}` → CV macro-F1 0.7325, test macro-F1 0.8442, holdout macro-F1 0.8202.

## Augmentasi data (typo, tukar huruf, singkatan chat, hapus kata; hanya pada data train)
Baris train 990 → 1600. Test macro-F1 0.8501, holdout macro-F1 0.8202. Dipakai pada model final: **ya**.

## Kesalahan pada holdout manual
- "Bahan seragamnya panas gak kak buat dipakai siang2" → label `tanya_produk`, prediksi `keluhan`
- "mau lihat contoh warna seragam yang pernah dibuat dong" → label `tanya_produk`, prediksi `keluhan`
- "Pelunasannya boleh setelah barang sampai kak?" → label `pemesanan`, prediksi `keluhan`
- "Notanya bisa dikirim ulang kak buat laporan bendahara" → label `pemesanan`, prediksi `tanya_produk`
- "Snare yang dikirim ringnya bengkok kak" → label `keluhan`, prediksi `tanya_produk`
- "Mau minta pengembalian dana saja kak" → label `keluhan`, prediksi `tanya_produk`
- "Stik mayoretnya patah waktu latihan pertama" → label `keluhan`, prediksi `tanya_produk`
- "Berapa hasil 125 dikali 8" → label `lainnya`, prediksi `tanya_produk`
- "Bisa ajarin bahasa inggris?" → label `lainnya`, prediksi `tanya_produk`
- "Ada lowongan kerja ga kak?" → label `lainnya`, prediksi `tanya_produk`
- "Cara install windows gimana" → label `lainnya`, prediksi `pemesanan`
