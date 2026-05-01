# ============================================================
#  run.py — Ana Çalıştırma Scripti
#  Kullanım:
#    python run.py                        # Klasik modeller (NB, LR, SVC, RF, XGB)
#    python run.py --bert                 # BERT modeli eğit + değerlendir
#    python run.py --bert --reuse-bert    # Kayıtlı BERT'i yeniden eğitmeden kullan
#    python run.py --device cuda          # GPU ile eğit
# ============================================================

import argparse
from pathlib import Path

from src.data_utils import load_dataset
from src.evaluation import compute_classification_metrics, create_dataset_splits, save_evaluation_artifacts


def find_dataset_path(data_dir: Path) -> Path:
    """
    data/raw/ klasöründe önce spam.csv'yi arar, yoksa ilk CSV dosyasını kullanır.
    Desteklenen veri setleri: Enron, SpamAssassin, LingSpam...
    """
    preferred_path = data_dir / "spam.csv"
    if preferred_path.exists():
        return preferred_path

    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV dataset found in: {data_dir}\n"
            "Place a CSV file under data/raw/."
        )

    return csv_files[0]


def run_classical(splits, results_dir: Path, dataset_name: str) -> None:
    """Tüm klasik modelleri eğitir, değerlendirir ve sonuçları kaydeder."""
    from src.modeling import evaluate_models, save_results

    metrics_df, confusion_matrices, roc_data, pr_data, pipelines = evaluate_models(splits)
    save_results(metrics_df, confusion_matrices, results_dir, roc_data, pr_data, pipelines)

    print("\nModel comparison:")
    print(metrics_df.to_string(index=False))
    print(f"\nDataset used: {dataset_name}")
    print(f"Saved outputs under: {results_dir}")


def save_bert_results(results_dir: Path, metrics_row: dict, confusion_df) -> None:
    """
    BERT sonuçlarını diske kaydeder ve mevcut metrics.csv ile birleştirir.
    Birleştirilmiş dosya metrics_with_bert.csv olarak saklanır.
    """
    import pandas as pd

    from src.modeling import plot_confusion_matrix

    results_dir.mkdir(parents=True, exist_ok=True)

    bert_metrics_df = pd.DataFrame([metrics_row])
    bert_metrics_df.to_csv(results_dir / "bert_metrics.csv", index=False)

    confusion_df.to_csv(results_dir / "BERT_confusion_matrix.csv")
    plot_confusion_matrix(confusion_df, "BERT", results_dir)

    # Klasik model sonuçları varsa BERT satırını ekle ve yeniden sırala
    combined_metrics_path = results_dir / "metrics.csv"
    if combined_metrics_path.exists():
        existing_metrics = pd.read_csv(combined_metrics_path)
        merged_metrics = pd.concat(
            [existing_metrics[existing_metrics["model"] != "BERT"], bert_metrics_df],
            ignore_index=True,
        )
        if "f1_score" in merged_metrics.columns:
            merged_metrics = merged_metrics.sort_values(
                by="f1_score",
                ascending=False,
            ).reset_index(drop=True)
        merged_metrics.to_csv(results_dir / "metrics_with_bert.csv", index=False)


def run_bert(
    splits,
    models_dir: Path,
    results_dir: Path,
    epochs: int,
    batch_size: int,
    reuse_existing: bool,
    device: str,
    max_length: int,
    learning_rate: float,
    gradient_accumulation_steps: int,
    weight_decay: float,
    warmup_ratio: float,
) -> None:
    """
    DistilBERT'i fine-tune eder (veya mevcut modeli yeniden kullanır),
    validation ve test setleri üzerinde değerlendirir.
    """
    import pandas as pd
    from sklearn.metrics import confusion_matrix

    from src.bert_model import predict_bert_with_scores, train_bert

    x_train = splits.train_df["text"].tolist()
    y_train = splits.train_df["label"].tolist()
    x_val = splits.val_df["text"].tolist()
    y_val = splits.val_df["label"].tolist()
    x_test = splits.test_df["text"].tolist()
    y_test = splits.test_df["label"].tolist()

    bert_dir = models_dir / "bert"
    best_model_dir = bert_dir / "best"

    if reuse_existing and best_model_dir.exists():
        print(f"\nKayitli BERT modeli yeniden kullaniliyor: {best_model_dir}")
    else:
        train_bert(
            x_train,
            y_train,
            x_val,
            y_val,
            bert_dir,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            max_length=max_length,
            learning_rate=learning_rate,
            gradient_accumulation_steps=gradient_accumulation_steps,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
        )

    print("\nTest seti değerlendiriliyor...")
    val_preds, val_scores = predict_bert_with_scores(
        x_val,
        best_model_dir,
        device=device,
        max_length=max_length,
    )
    preds, spam_scores = predict_bert_with_scores(
        x_test,
        best_model_dir,
        device=device,
        max_length=max_length,
    )

    y_true = pd.Series(y_test)
    y_pred = pd.Series(preds)
    val_metrics = compute_classification_metrics(y_val, val_preds, val_scores)
    test_metrics = compute_classification_metrics(y_test, preds, spam_scores)

    metrics_row = {
        "model": "BERT",
        "val_accuracy": val_metrics["accuracy"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1_score": val_metrics["f1_score"],
        "val_roc_auc": val_metrics["roc_auc"],
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1_score": test_metrics["f1_score"],
        "roc_auc": test_metrics["roc_auc"],
    }
    confusion_df = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=["ham", "spam"]),
        index=["actual_ham", "actual_spam"],
        columns=["pred_ham", "pred_spam"],
    )
    save_bert_results(results_dir, metrics_row, confusion_df)

    print("\n=== BERT Sonuçları ===")
    print(f"Validation F1: {metrics_row['val_f1_score']:.4f}")
    print(f"Accuracy:  {metrics_row['accuracy']:.4f}")
    print(f"Precision: {metrics_row['precision']:.4f}")
    print(f"Recall:    {metrics_row['recall']:.4f}")
    print(f"F1:        {metrics_row['f1_score']:.4f}")
    print(f"ROC AUC:   {metrics_row['roc_auc']:.4f}")
    print(f"Saved outputs under: {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bert", action="store_true", help="BERT modelini eğit")
    parser.add_argument(
        "--reuse-bert",
        action="store_true",
        help="Kaydedilmis BERT modelini yeniden egitmeden kullan",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="BERT icin kullanilacak cihaz",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    data_path = find_dataset_path(project_root / "data" / "raw")
    results_dir = project_root / "results"
    models_dir = project_root / "models"

    # 1) Veriyi yükle ve temizle
    df = load_dataset(data_path)
    # 2) Gruba dayalı stratified split: train / val / test
    splits = create_dataset_splits(df)
    # 3) Split özetini ve leakage raporunu kaydet
    save_evaluation_artifacts(results_dir, splits)

    if args.bert:
        try:
            run_bert(
                splits,
                models_dir,
                results_dir,
                args.epochs,
                args.batch_size,
                args.reuse_bert,
                args.device,
                args.max_length,
                args.learning_rate,
                args.gradient_accumulation_steps,
                args.weight_decay,
                args.warmup_ratio,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        run_classical(splits, results_dir, data_path.name)


if __name__ == "__main__":
    main()
