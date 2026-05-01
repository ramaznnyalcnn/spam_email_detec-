"""
Cascade Siniflandirici: Klasik model + BERT ikinci tur

Akis:
  1. XGBoost (veya secilen model) her email icin tahmin + guven skoru uretir
  2. Guven esik degerinin altindaki "belirsiz" emailler BERT'e yonlendirilir
  3. Farkli esik degerleri karsilastirilir

Kullanim:
    .venv/bin/python3 cascade_eval.py
    .venv/bin/python3 cascade_eval.py --first-model LinearSVC
    .venv/bin/python3 cascade_eval.py --thresholds 0.6 0.7 0.8 0.9
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit  # sigmoid
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder

from src.bert_model import predict_bert_with_scores
from src.data_utils import load_dataset
from src.evaluation import compute_classification_metrics, create_dataset_splits
from src.modeling import build_models


def get_proba(pipeline, x, model_name: str, le: LabelEncoder) -> np.ndarray:
    """Her model icin [0,1] spam olasiligi dondurur."""
    if hasattr(pipeline[-1], "predict_proba"):
        proba = pipeline.predict_proba(x)
        if model_name == "XGBoost":
            return proba[:, 1]
        return proba[:, list(pipeline[-1].classes_).index("spam")]
    else:
        # LinearSVC / decision_function -> sigmoid ile [0,1] araligina donustur
        scores = pipeline.decision_function(x)
        return expit(scores)


def cascade_predict(
    x_ext: pd.Series,
    first_pipeline,
    first_name: str,
    le: LabelEncoder,
    bert_dir: Path,
    threshold: float,
    device: str,
    max_length: int,
) -> tuple[list[str], dict]:
    """
    Guven < threshold olan ornekler BERT'e gonder.
    Dondurur: (tahminler, istatistikler)
    """
    texts = x_ext.tolist()
    n = len(texts)

    spam_proba = get_proba(first_pipeline, x_ext, first_name, le)

    # Belirsizlik: olasiligin 0.5'e uzakligi
    confidence = np.abs(spam_proba - 0.5) * 2   # [0, 1] — 1 = cok emin
    uncertain_mask = confidence < threshold

    # Ilk model tahminleri
    raw = first_pipeline.predict(x_ext)
    preds = list(le.inverse_transform(raw) if first_name == "XGBoost" else raw)

    n_uncertain = uncertain_mask.sum()
    preds_arr = np.array(preds)

    if n_uncertain > 0 and bert_dir.exists():
        uncertain_texts = [texts[i] for i in range(n) if uncertain_mask[i]]
        bert_preds, _ = predict_bert_with_scores(
            uncertain_texts, bert_dir, device=device, max_length=max_length
        )
        j = 0
        for i in range(n):
            if uncertain_mask[i]:
                preds_arr[i] = bert_preds[j]
                j += 1

    stats = {
        "n_total": n,
        "n_uncertain": int(n_uncertain),
        "pct_to_bert": round(100 * n_uncertain / n, 1),
    }
    return list(preds_arr), stats


def evaluate_threshold(
    x_ext: pd.Series,
    y_ext: pd.Series,
    first_pipeline,
    first_name: str,
    le: LabelEncoder,
    bert_dir: Path,
    threshold: float,
    device: str,
    max_length: int,
) -> dict:
    preds, stats = cascade_predict(
        x_ext, first_pipeline, first_name, le,
        bert_dir, threshold, device, max_length
    )
    m = compute_classification_metrics(y_ext.tolist(), preds, None)
    return {
        "threshold": threshold,
        "n_to_bert": stats["n_uncertain"],
        "pct_to_bert": stats["pct_to_bert"],
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1_score": m["f1_score"],
    }


def run_on_dataset(
    train_csv: Path,
    external_csv: Path,
    first_name: str,
    thresholds: list[float],
    bert_dir: Path,
    device: str,
    max_length: int,
    label: str,
) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Ilk model: {first_name}")
    print(f"{'='*60}")

    train_df = load_dataset(train_csv)
    splits = create_dataset_splits(train_df)
    ext_df = load_dataset(external_csv)
    print(f"  Train={len(splits.train_df)}  Test(dis)={len(ext_df)}")

    le = LabelEncoder().fit(["ham", "spam"])
    models = build_models()
    pipeline = models[first_name]
    fit_labels = le.transform(splits.train_df["label"]) if first_name == "XGBoost" else splits.train_df["label"]
    print(f"  {first_name} egitiliyor...")
    pipeline.fit(splits.train_df["text"], fit_labels)

    # Sadece klasik model (baseline)
    raw_preds = pipeline.predict(ext_df["text"])
    baseline_preds = le.inverse_transform(raw_preds) if first_name == "XGBoost" else raw_preds
    baseline_m = compute_classification_metrics(ext_df["label"].tolist(), baseline_preds, None)

    # Sadece BERT (baseline)
    if bert_dir.exists():
        print("  BERT baseline hesaplaniyor...")
        bert_preds, _ = predict_bert_with_scores(
            ext_df["text"].tolist(), bert_dir, device=device, max_length=max_length
        )
        bert_m = compute_classification_metrics(ext_df["label"].tolist(), bert_preds, None)
    else:
        bert_m = {"accuracy": 0, "precision": 0, "recall": 0, "f1_score": 0}

    rows = []
    # Sadece klasik
    rows.append({"threshold": "klasik only", "n_to_bert": 0, "pct_to_bert": 0.0,
                 "accuracy": baseline_m["accuracy"], "precision": baseline_m["precision"],
                 "recall": baseline_m["recall"], "f1_score": baseline_m["f1_score"]})
    # Sadece BERT
    rows.append({"threshold": "bert only", "n_to_bert": len(ext_df), "pct_to_bert": 100.0,
                 "accuracy": bert_m["accuracy"], "precision": bert_m["precision"],
                 "recall": bert_m["recall"], "f1_score": bert_m["f1_score"]})

    # Cascade
    for thr in thresholds:
        print(f"  Cascade eşik={thr} test ediliyor...")
        r = evaluate_threshold(
            ext_df["text"], ext_df["label"],
            pipeline, first_name, le, bert_dir,
            thr, device, max_length
        )
        rows.append(r)

    df = pd.DataFrame(rows)
    print(f"\n  {'Eşik':<14} {'BERT%':>6} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print(f"  {'-'*52}")
    for _, r in df.iterrows():
        thr_s = str(r["threshold"])
        print(f"  {thr_s:<14} {r['pct_to_bert']:>5.1f}% {r['accuracy']:>7.4f} {r['precision']:>7.4f} {r['recall']:>7.4f} {r['f1_score']:>7.4f}")

    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-model", default="XGBoost",
                        choices=["XGBoost", "LinearSVC", "LogisticRegression", "MultinomialNB", "RandomForest"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    train_csv  = root / "data" / "raw" / "train_combined.csv"
    ls_csv     = root / "data" / "raw" / "lingspam.csv"
    sa2002_csv = root / "data" / "raw" / "spamassassin_2002.csv"
    bert_dir   = root / "models" / "bert" / "best"
    out_dir    = root / "results" / "cascade"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_ls = run_on_dataset(
        train_csv, ls_csv, args.first_model, args.thresholds,
        bert_dir, args.device, args.max_length,
        label="Ling-Spam (bağımsız test)"
    )

    df_sa = run_on_dataset(
        train_csv, sa2002_csv, args.first_model, args.thresholds,
        bert_dir, args.device, args.max_length,
        label="SpamAssassin 2002 (bağımsız test)"
    )

    df_ls["dataset"] = "Ling-Spam"
    df_sa["dataset"] = "SpamAssassin_2002"
    combined = pd.concat([df_ls, df_sa], ignore_index=True)
    combined.to_csv(out_dir / f"cascade_{args.first_model}.csv", index=False)

    print(f"\n\nSonuclar: {out_dir}")


if __name__ == "__main__":
    main()
