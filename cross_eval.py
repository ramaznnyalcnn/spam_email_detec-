# ============================================================
#  cross_eval.py — Çapraz Veri Seti Değerlendirmesi
#  Görev: Bir veri setinde (ör. Enron) eğitilen modelleri
#         farklı bir veri setinde (ör. SpamAssassin) test eder.
#
#  Bu test "genelleme" gücünü ölçer — model sadece eğitim
#  verisini ezberlemiyor, yeni veri setine de uyum sağlıyor mu?
#
#  Kullanım:
#    python cross_eval.py                       # Enron → SpamAssassin (varsayılan)
#    python cross_eval.py --external data/raw/spamassassin.csv
#    python cross_eval.py --bert --reuse-bert   # BERT'i de dahil et
# ============================================================
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

from src.data_utils import load_dataset
from src.evaluation import compute_classification_metrics, create_dataset_splits
from src.modeling import build_models, plot_confusion_matrix


def train_all_models(splits) -> dict:
    """Tüm modelleri eğitim bölümü üzerinde eğitir ve bir sözlükte döndürür."""
    le = LabelEncoder().fit(["ham", "spam"])
    x_train = splits.train_df["text"]
    y_train = splits.train_df["label"]

    trained: dict = {}
    for name, pipeline in build_models().items():
        print(f"  Egitiliyor: {name}")
        # XGBoost sayısal etiket ister; diğerleri string 'ham'/'spam' kabul eder
        fit_labels = le.transform(y_train) if name == "XGBoost" else y_train
        pipeline.fit(x_train, fit_labels)
        trained[name] = (pipeline, le if name == "XGBoost" else None)
    return trained


def evaluate_on_external(trained: dict, x_ext: pd.Series, y_ext: pd.Series) -> pd.DataFrame:
    """
    Eğitilmiş modelleri harici (dış) test seti üzerinde değerlendirir.
    Eğitim setindeki başarıyla karşılaştırılarak genelleme gücü ölçülür.
    """
    rows = []
    for name, (pipeline, le) in trained.items():
        raw_preds = pipeline.predict(x_ext)
        preds = le.inverse_transform(raw_preds) if le is not None else raw_preds

        if hasattr(pipeline[-1], "predict_proba"):
            proba = pipeline.predict_proba(x_ext)
            if le is not None:
                scores = proba[:, 1]
            else:
                scores = proba[:, list(pipeline[-1].classes_).index("spam")]
        else:
            scores = pipeline.decision_function(x_ext)

        m = compute_classification_metrics(y_ext, preds, scores)
        rows.append({
            "model":     name,
            "accuracy":  m["accuracy"],
            "precision": m["precision"],
            "recall":    m["recall"],
            "f1_score":  m["f1_score"],
            "roc_auc":   m["roc_auc"],
        })
    return pd.DataFrame(rows).sort_values("f1_score", ascending=False).reset_index(drop=True)


def save_confusion_matrices(trained: dict, x_ext: pd.Series, y_ext: pd.Series, out_dir: Path) -> None:
    """Her modelin harici test setindeki confusion matrix'ini CSV ve PNG olarak kaydeder."""
    for name, (pipeline, le) in trained.items():
        raw_preds = pipeline.predict(x_ext)
        preds = le.inverse_transform(raw_preds) if le is not None else raw_preds
        cm = pd.DataFrame(
            confusion_matrix(y_ext, preds, labels=["ham", "spam"]),
            index=["actual_ham", "actual_spam"],
            columns=["pred_ham", "pred_spam"],
        )
        cm.to_csv(out_dir / f"{name}_cross_confusion_matrix.csv")
        plot_confusion_matrix(cm, f"{name} (SpamAssassin)", out_dir)


def run_bert_cross(bert_dir: Path, x_ext: pd.Series, y_ext: pd.Series, device: str, max_length: int) -> dict | None:
    """
    Kayıtlı BERT modelini harici veri seti üzerinde test eder.
    BERT klasörü yoksa veya bağımlılıklar eksikse None döndürür.
    """
    try:
        from src.bert_model import predict_bert_with_scores
    except ImportError:
        print("BERT modulu bulunamadi.")
        return None

    best_model_dir = bert_dir / "best"
    if not best_model_dir.exists():
        print(f"Kayitli BERT modeli yok: {best_model_dir} -- once run.py --bert ile egit.")
        return None

    print("  BERT tahmin ediliyor...")
    preds, scores = predict_bert_with_scores(x_ext.tolist(), best_model_dir, device=device, max_length=max_length)
    m = compute_classification_metrics(y_ext.tolist(), preds, scores)
    return {
        "model":     "BERT",
        "accuracy":  m["accuracy"],
        "precision": m["precision"],
        "recall":    m["recall"],
        "f1_score":  m["f1_score"],
        "roc_auc":   m["roc_auc"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=None, help="Enron CSV (varsayilan: data/raw/spam.csv)")
    parser.add_argument("--external", type=Path, default=None, help="Dis test CSV (varsayilan: data/raw/spamassassin.csv)")
    parser.add_argument("--bert", action="store_true", help="Kayitli BERT modelini de test et")
    parser.add_argument("--reuse-bert", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=None, help="Sonuc klasoru (varsayilan: results/cross_eval)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent

    train_csv = args.train or project_root / "data" / "raw" / "spam.csv"
    external_csv = args.external or project_root / "data" / "raw" / "spamassassin.csv"

    if not train_csv.exists():
        raise SystemExit(f"Egitim verisi bulunamadi: {train_csv}")
    if not external_csv.exists():
        raise SystemExit(
            f"Dis test verisi bulunamadi: {external_csv}\n"
            "Once su komutu calistir:\n"
            "  python3 prepare_spamassassin_csv.py"
        )

    # 1) Eğitim verisi yükle ve böl
    print(f"\nEgitim verisi yukleniyor: {train_csv.name}")
    train_df = load_dataset(train_csv)
    splits = create_dataset_splits(train_df)
    print(f"  Train: {len(splits.train_df)}  Val: {len(splits.val_df)}  Test: {len(splits.test_df)}")

    # 2) Harici test verisi yükle
    print(f"\nDis test verisi yukleniyor: {external_csv.name}")
    ext_df = load_dataset(external_csv)
    spam_n = (ext_df["label"] == "spam").sum()
    ham_n  = (ext_df["label"] == "ham").sum()
    print(f"  Toplam: {len(ext_df)}  (spam={spam_n}, ham={ham_n})")

    # 3) Modelleri eğitim seti üzerinde eğit
    print("\nModeller Enron train seti ile egitiliyor...")
    trained = train_all_models(splits)

    # 4) Harici veri setinde değerlendir — iç test setinden farklı bir kaynakta
    print("\nSpamAssassin uzerinde degerlendiriliyor...")
    results_df = evaluate_on_external(trained, ext_df["text"], ext_df["label"])

    # 5) Opsiyonel: BERT de değerlendirmeye dahil et
    if args.bert:
        bert_dir = project_root / "models" / "bert"
        bert_row = run_bert_cross(bert_dir, ext_df["text"], ext_df["label"], args.device, args.max_length)
        if bert_row:
            results_df = pd.concat([results_df, pd.DataFrame([bert_row])], ignore_index=True)
            results_df = results_df.sort_values("f1_score", ascending=False).reset_index(drop=True)

    out_dir = args.out_dir or (project_root / "results" / "cross_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    save_confusion_matrices(trained, ext_df["text"], ext_df["label"], out_dir)

    out_csv = out_dir / "cross_eval_metrics.csv"
    results_df.to_csv(out_csv, index=False)

    label = f"{train_csv.stem} -> {external_csv.stem}"
    print(f"\n=== Cross-Dataset Sonuclari ({label}) ===")
    print(results_df.to_string(index=False))
    print(f"\nSonuclar: {out_dir}")


if __name__ == "__main__":
    main()
