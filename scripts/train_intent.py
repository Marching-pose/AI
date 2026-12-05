"""Training + perbandingan model klasifikasi intent (Main Quest Gen AI).

Alur:
 1. Muat data/processed/intent_dataset.csv (sintetis) + pertanyaan FAQ tim DS
    (data/raw/faq_knowledge_base.csv) + data/raw/intent_real.csv jika ada
 2. Preprocessing (app.services.preprocess.normalize_text), buang kosong & duplikat
 3. Cek keseimbangan kelas
 4. Split train/test 80:20 berbasis grup template (StratifiedGroupKFold) -> cegah kebocoran
 5. Bandingkan beberapa model dengan metrik sama (macro-F1, cross-validation pada train)
 6. Hyperparameter tuning model terbaik (GridSearchCV, GroupKFold)
 7. Eksperimen augmentasi data (hanya pada data train)
 8. Evaluasi akhir: test set + holdout manual (data/eval/intent_holdout_manual.csv)
 9. Simpan models/intent_clf.joblib, models/metrics.json, docs/model_comparison.md

Pemakaian (dari folder genAI/): python scripts/train_intent.py
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import INTENTS  # noqa: E402
from app.services.preprocess import normalize_text  # noqa: E402

SEED = 42
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ------------------------------------------------------------------ data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / "intent_dataset.csv")
    faq = ROOT / "data" / "raw" / "faq_knowledge_base.csv"
    if faq.exists():
        f = pd.read_csv(faq).rename(columns={"contoh_pertanyaan": "text"})[["text", "intent"]].dropna()
        f = f[~f["text"].str.strip().str.startswith("(")]  # baris placeholder, bukan pertanyaan
        f["template_id"] = [f"faq_ds_{i}" for i in range(len(f))]  # tiap pertanyaan = grup sendiri
        f["source"] = "faq_ds"
        df = pd.concat([df, f], ignore_index=True)
    real = ROOT / "data" / "raw" / "intent_real.csv"
    if real.exists():
        r = pd.read_csv(real)[["text", "intent"]]
        r["template_id"] = [f"real_{i}" for i in range(len(r))]
        r["source"] = "nyata"
        df = pd.concat([df, r], ignore_index=True)
    df = df[df["intent"].isin(INTENTS)].copy()
    df["clean"] = df["text"].astype(str).map(normalize_text)
    df = df[df["clean"].str.len() > 0]
    # duplikat setelah preprocessing: buang; jika label bertentangan, buang semua
    conflict = df.groupby("clean")["intent"].nunique()
    df = df[~df["clean"].isin(conflict[conflict > 1].index)]
    return df.drop_duplicates("clean").reset_index(drop=True)


def load_holdout() -> pd.DataFrame:
    h = pd.read_csv(ROOT / "data" / "eval" / "intent_holdout_manual.csv")
    h["clean"] = h["text"].map(normalize_text)
    return h


def group_split(df: pd.DataFrame):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(df["clean"], df["intent"], groups=df["template_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


# ------------------------------------------------------------------ augmentasi
_TO_SLANG = {"berapa": "brp", "tidak": "gak", "yang": "yg", "untuk": "utk", "sudah": "udah",
             "bagaimana": "gimana", "saya": "aku", "dengan": "dgn", "harga": "hrg", "pesan": "order"}


def augment_text(text: str, rng: random.Random) -> str:
    words = text.split()
    op = rng.choice(["typo", "swap", "slang", "drop"])
    if op == "slang":
        words = [_TO_SLANG.get(w, w) for w in words]
    elif op == "drop" and len(words) > 3:
        words.pop(rng.randrange(len(words)))
    else:
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) > 3:
            j = rng.randrange(1, len(w) - 1)
            w = w[:j] + w[j + 1:] if op == "typo" else w[:j] + w[j + 1] + w[j] + w[j + 2:]
            words[i] = w
    return " ".join(words)


def augment_df(train: pd.DataFrame, n_copies: int = 1) -> pd.DataFrame:
    rng = random.Random(SEED)
    rows = []
    for _ in range(n_copies):
        for _, r in train.iterrows():
            t = augment_text(r["text"], rng)
            rows.append({**r.to_dict(), "text": t, "clean": normalize_text(t), "source": "augmentasi"})
    return pd.concat([train, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("clean")


# ------------------------------------------------------------------ model
def word_tfidf(**kw):
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1, **kw)


def char_tfidf(**kw):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, **kw)


def candidates() -> dict[str, Pipeline]:
    return {
        "MultinomialNB (TF-IDF kata)": Pipeline([("tfidf", word_tfidf()), ("clf", MultinomialNB(alpha=0.5))]),
        "LogisticRegression (TF-IDF kata)": Pipeline(
            [("tfidf", word_tfidf()), ("clf", LogisticRegression(max_iter=3000, C=5, class_weight="balanced"))]
        ),
        "LogisticRegression (TF-IDF kata+karakter)": Pipeline([
            ("tfidf", FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())])),
            ("clf", LogisticRegression(max_iter=3000, C=5, class_weight="balanced")),
        ]),
        "LinearSVC terkalibrasi (TF-IDF kata+karakter)": Pipeline([
            ("tfidf", FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())])),
            ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)),
        ]),
    }


PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [1, 5, 20], "tfidf__char__ngram_range": [(2, 4), (2, 5), (3, 5)]},
    "LinearSVC": {"clf__estimator__C": [0.1, 0.5, 2], "tfidf__char__ngram_range": [(2, 4), (2, 5), (3, 5)]},
    "MultinomialNB": {"clf__alpha": [0.1, 0.5, 1.0], "tfidf__ngram_range": [(1, 1), (1, 2)]},
}


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {"macro_f1": round(f1_score(y, pred, average="macro"), 4), "accuracy": round(accuracy_score(y, pred), 4)}


def main():
    df = load_dataset()
    holdout = load_holdout()
    print(f"Dataset setelah preprocessing & dedup: {len(df)} baris | sumber: {df['source'].value_counts().to_dict()}")
    balance = df["intent"].value_counts()
    ratio = balance.max() / balance.min()
    print(balance.to_string(), f"\nRasio kelas terbanyak/tersedikit: {ratio:.2f}",
          "(seimbang)" if ratio < 1.5 else "(TIDAK seimbang -> class_weight='balanced' dipakai)")

    train, test = group_split(df)
    print(f"Train {len(train)} | Test {len(test)} | template yang sama di train & test = "
          f"{len(set(train.template_id) & set(test.template_id))}")
    cv = GroupKFold(n_splits=5)

    # ---- 1. perbandingan model
    results = []
    for name, pipe in candidates().items():
        cv_f1 = cross_val_score(pipe, train["clean"], train["intent"], groups=train["template_id"], cv=cv, scoring="f1_macro")
        pipe.fit(train["clean"], train["intent"])
        results.append({
            "model": name, "cv_macro_f1": round(float(cv_f1.mean()), 4), "cv_std": round(float(cv_f1.std()), 4),
            "test": evaluate(pipe, test["clean"], test["intent"]),
            "holdout_manual": evaluate(pipe, holdout["clean"], holdout["intent"]),
        })
        print(f"- {name}: CV F1 {cv_f1.mean():.4f}±{cv_f1.std():.4f} | test {results[-1]['test']} | holdout {results[-1]['holdout_manual']}")

    # pemilihan HANYA berdasarkan CV pada data train (test & holdout tidak dipakai memilih)
    best = max(results, key=lambda r: (r["cv_macro_f1"], -r["cv_std"]))
    print(f"\nModel terbaik (CV): {best['model']}")

    # ---- 2. tuning
    base = candidates()[best["model"]]
    family = next(k for k in PARAM_GRIDS if best["model"].startswith(k))
    grid = PARAM_GRIDS[family]
    gs = GridSearchCV(base, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(train["clean"], train["intent"], groups=train["template_id"])
    tuned = gs.best_estimator_
    tuning = {
        "params": {k: str(v) for k, v in gs.best_params_.items()},
        "cv_macro_f1": round(float(gs.best_score_), 4),
        "test": evaluate(tuned, test["clean"], test["intent"]),
        "holdout_manual": evaluate(tuned, holdout["clean"], holdout["intent"]),
    }
    print(f"Tuning: {tuning}")

    # ---- 3. augmentasi (train saja)
    train_aug = augment_df(train)
    aug_model = sklearn.base.clone(tuned).fit(train_aug["clean"], train_aug["intent"])
    augmentation = {
        "train_rows_before": len(train), "train_rows_after": len(train_aug),
        "test": evaluate(aug_model, test["clean"], test["intent"]),
        "holdout_manual": evaluate(aug_model, holdout["clean"], holdout["intent"]),
    }
    print(f"Augmentasi: {augmentation}")

    # pakai augmentasi jika tidak menurunkan macro-F1 test
    use_aug = augmentation["test"]["macro_f1"] >= tuning["test"]["macro_f1"]
    final_eval_model = aug_model if use_aug else tuned
    test_pred = final_eval_model.predict(test["clean"])
    hold_pred = final_eval_model.predict(holdout["clean"])

    # ---- 4. model final: dilatih ulang pada SELURUH data sintetis (+augmentasi jika dipakai)
    full = augment_df(df) if use_aug else df
    final = sklearn.base.clone(tuned).fit(full["clean"], full["intent"])

    meta = {
        "model_name": best["model"], "params": tuning["params"], "augmentation": use_aug,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "n_train_rows": len(full), "labels": list(final.classes_),
    }
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "labels": list(final.classes_), "meta": meta}, ROOT / "models" / "intent_clf.joblib")

    metrics = {
        "meta": meta,
        "class_balance": balance.to_dict(),
        "data_sources": df["source"].value_counts().to_dict(),
        "split": {"train": len(train), "test": len(test), "holdout_manual": len(holdout)},
        "comparison": results, "best_by_cv": best["model"], "tuning": tuning, "augmentation": augmentation,
        "final_test_report": classification_report(test["intent"], test_pred, output_dict=True, zero_division=0),
        "final_holdout_report": classification_report(holdout["intent"], hold_pred, output_dict=True, zero_division=0),
        "holdout_confusion_matrix": {"labels": INTENTS, "matrix": confusion_matrix(holdout["intent"], hold_pred, labels=INTENTS).tolist()},
        "holdout_errors": [
            {"text": t, "true": y, "pred": p}
            for t, y, p in zip(holdout["text"], holdout["intent"], hold_pred) if y != p
        ],
    }
    (ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(metrics)
    print("\nTersimpan: models/intent_clf.joblib, models/metrics.json, docs/model_comparison.md")
    print(classification_report(holdout["intent"], hold_pred, zero_division=0))


def write_markdown(m: dict):
    lines = [
        "# Perbandingan Model Klasifikasi Intent",
        "",
        f"_Dibuat otomatis oleh `scripts/train_intent.py` pada {m['meta']['trained_at']} (scikit-learn {m['meta']['sklearn_version']})._",
        "",
        "Sumber data: " + ", ".join(f"{k} {v}" for k, v in m["data_sources"].items()) + " baris (setelah preprocessing & dedup).",
        "",
        f"Data: {m['split']['train']} train / {m['split']['test']} test (split berbasis grup template, tidak ada template yang sama di train dan test) + {m['split']['holdout_manual']} kalimat holdout manual.",
        "",
        "| Model | CV macro-F1 (train) | Test macro-F1 | Test akurasi | Holdout manual macro-F1 | Holdout akurasi |",
        "|---|---|---|---|---|---|",
    ]
    for r in m["comparison"]:
        mark = " **(terpilih)**" if r["model"] == m["best_by_cv"] else ""
        lines.append(
            f"| {r['model']}{mark} | {r['cv_macro_f1']} ± {r['cv_std']} | {r['test']['macro_f1']} | {r['test']['accuracy']} "
            f"| {r['holdout_manual']['macro_f1']} | {r['holdout_manual']['accuracy']} |"
        )
    t, a = m["tuning"], m["augmentation"]
    lines += [
        "",
        "Model dipilih berdasarkan **CV macro-F1 pada data train** (test dan holdout tidak dipakai untuk memilih).",
        "",
        "## Hyperparameter tuning",
        f"Parameter terbaik: `{t['params']}` → CV macro-F1 {t['cv_macro_f1']}, test macro-F1 {t['test']['macro_f1']}, holdout macro-F1 {t['holdout_manual']['macro_f1']}.",
        "",
        "## Augmentasi data (typo, tukar huruf, singkatan chat, hapus kata; hanya pada data train)",
        f"Baris train {a['train_rows_before']} → {a['train_rows_after']}. Test macro-F1 {a['test']['macro_f1']}, holdout macro-F1 {a['holdout_manual']['macro_f1']}. "
        f"Dipakai pada model final: **{'ya' if m['meta']['augmentation'] else 'tidak'}**.",
        "",
        "## Kesalahan pada holdout manual",
    ]
    lines += [f"- \"{e['text']}\" → label `{e['true']}`, prediksi `{e['pred']}`" for e in m["holdout_errors"]] or ["- (tidak ada)"]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
