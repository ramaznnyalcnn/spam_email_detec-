"""
BERT Hyperparameter Arama

Farkli yapilandirmalarda DistilBERT egitir, dogrulama F1'ine gore en iyisini secer
ve iki bagimsiz test seti uzerinde degerlendirir.

Egitim : data/raw/train_combined.csv  (Enron yarisi + SpamAssassin)
Test 1 : data/raw/lingspam.csv        (Ling-Spam — hic gorulmedi)
Test 2 : data/raw/enron_second_half.csv (Enron 2. yarisi — hic gorulmedi)

Kullanim:
    .venv/bin/python3 bert_search.py
    .venv/bin/python3 bert_search.py --device cpu
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from src.bert_model import predict_bert_with_scores, train_bert
from src.data_utils import load_dataset
from src.evaluation import compute_classification_metrics, create_dataset_splits

# ---------------------------------------------------------------------------
# Denenecek konfigurasyonlar
# Her biri farkli bir ogrenim hizi / regularizasyon / baglam uzunlugu dener
# ---------------------------------------------------------------------------
CONFIGS: list[dict] = [
    {
        "name": "A_regularized",
        "desc": "Dusuk lr + guclu regularizasyon + 128 token",
        "learning_rate": 2e-5,
        "epochs": 3,
        "max_length": 128,
        "weight_decay": 0.10,
        "warmup_ratio": 0.10,
        "batch_size": 16,
        "gradient_accumulation_steps": 4,
    },
    {
        "name": "B_standard",
        "desc": "Orta lr + hafif regularizasyon + 128 token",
        "learning_rate": 3e-5,
        "epochs": 3,
        "max_length": 128,
        "weight_decay": 0.01,
        "warmup_ratio": 0.10,
        "batch_size": 16,
        "gradient_accumulation_steps": 4,
    },
    {
        "name": "C_long_context",
        "desc": "Dusuk lr + uzun baglam (256 token) + guclu warmup",
        "learning_rate": 2e-5,
        "epochs": 3,
        "max_length": 256,
        "weight_decay": 0.05,
        "warmup_ratio": 0.20,
        "batch_size": 8,
        "gradient_accumulation_steps": 8,
    },
]


def evaluate_on(best_model_dir: Path, texts: list[str], labels: list[str],
                device: str, max_length: int) -> dict:
    preds, scores = predict_bert_with_scores(
        texts, best_model_dir, device=device, max_length=max_length
    )
    return compute_classification_metrics(labels, preds, scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Egitimi atla, sadece kaydedilmis modelleri karsilastir"
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    train_csv   = project_root / "data" / "raw" / "train_combined.csv"
    test1_csv   = project_root / "data" / "raw" / "lingspam.csv"
    test2_csv   = project_root / "data" / "raw" / "enron_second_half.csv"
    search_root = project_root / "models" / "bert_search"
    results_dir = project_root / "results" / "bert_search"
    results_dir.mkdir(parents=True, exist_ok=True)

    for p in [train_csv, test1_csv, test2_csv]:
        if not p.exists():
            raise SystemExit(f"Dosya bulunamadi: {p}")

    print("Egitim verisi yukleniyor...")
    train_df = load_dataset(train_csv)
    splits   = create_dataset_splits(train_df)
    x_train  = splits.train_df["text"].tolist()
    y_train  = splits.train_df["label"].tolist()
    x_val    = splits.val_df["text"].tolist()
    y_val    = splits.val_df["label"].tolist()
    print(f"  Train={len(x_train)}  Val={len(x_val)}")

    print("Test setleri yukleniyor...")
    t1 = load_dataset(test1_csv)
    t2 = load_dataset(test2_csv)
    print(f"  Ling-Spam: {len(t1)}  Enron-2nd: {len(t2)}")

    # -------------------------------------------------------------------
    # Egitim dongusu
    # -------------------------------------------------------------------
    val_results: list[dict] = []

    for cfg in CONFIGS:
        name = cfg["name"]
        cfg_dir = search_root / name
        best_dir = cfg_dir / "best"

        print(f"\n{'='*60}")
        print(f"Config: {name}  —  {cfg['desc']}")
        print(f"{'='*60}")

        if args.skip_train and best_dir.exists():
            print("  (egitim atlaniyor, kayitli model kullaniliyor)")
        else:
            if cfg_dir.exists():
                shutil.rmtree(cfg_dir)
            train_bert(
                x_train, y_train, x_val, y_val,
                output_dir=cfg_dir,
                epochs=cfg["epochs"],
                batch_size=cfg["batch_size"],
                device=args.device,
                max_length=cfg["max_length"],
                learning_rate=cfg["learning_rate"],
                gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
                weight_decay=cfg["weight_decay"],
                warmup_ratio=cfg["warmup_ratio"],
            )

        # Dogrulama metriklerini hesapla
        val_m = evaluate_on(best_dir, x_val, y_val, args.device, cfg["max_length"])
        print(f"  Val F1={val_m['f1_score']:.4f}  Acc={val_m['accuracy']:.4f}  "
              f"P={val_m['precision']:.4f}  R={val_m['recall']:.4f}")
        val_results.append({"config": name, **{f"val_{k}": v for k, v in val_m.items()}})

    # -------------------------------------------------------------------
    # En iyi config
    # -------------------------------------------------------------------
    val_df = pd.DataFrame(val_results).sort_values("val_f1_score", ascending=False)
    best_cfg_name = val_df.iloc[0]["config"]
    best_cfg      = next(c for c in CONFIGS if c["name"] == best_cfg_name)
    best_dir      = search_root / best_cfg_name / "best"

    print(f"\n{'='*60}")
    print(f"EN IYI CONFIG: {best_cfg_name}  (Val F1={val_df.iloc[0]['val_f1_score']:.4f})")
    print(f"{'='*60}")

    # -------------------------------------------------------------------
    # Her iki test setinde degerlendir
    # -------------------------------------------------------------------
    print("\nLing-Spam uzerinde test ediliyor...")
    t1_m = evaluate_on(best_dir, t1["text"].tolist(), t1["label"].tolist(),
                       args.device, best_cfg["max_length"])

    print("Enron 2. yari uzerinde test ediliyor...")
    t2_m = evaluate_on(best_dir, t2["text"].tolist(), t2["label"].tolist(),
                       args.device, best_cfg["max_length"])

    # -------------------------------------------------------------------
    # Sonuclari kaydet
    # -------------------------------------------------------------------
    val_df.to_csv(results_dir / "bert_search_val.csv", index=False)

    cross_rows = [
        {"test_set": "LingSPam",        "config": best_cfg_name, **t1_m},
        {"test_set": "Enron_SecondHalf", "config": best_cfg_name, **t2_m},
    ]
    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(results_dir / "bert_best_cross_eval.csv", index=False)

    summary = {
        "best_config": best_cfg_name,
        "best_config_desc": best_cfg["desc"],
        "val_f1": float(val_df.iloc[0]["val_f1_score"]),
        "lingspam_f1": float(t1_m["f1_score"]),
        "enron_second_half_f1": float(t2_m["f1_score"]),
        "best_model_dir": str(best_dir),
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # En iyi modeli ana bert dizinine kopyala
    main_bert_dir = project_root / "models" / "bert" / "best"
    if main_bert_dir.exists():
        shutil.rmtree(main_bert_dir)
    shutil.copytree(best_dir, main_bert_dir)
    print(f"En iyi model kopyalandi: {main_bert_dir}")

    print("\n=== Val Karsilastirmasi ===")
    print(val_df.to_string(index=False))
    print("\n=== En Iyi Config — Cross-Dataset Test ===")
    print(cross_df[["test_set","accuracy","precision","recall","f1_score","roc_auc"]].to_string(index=False))
    print(f"\nSonuclar: {results_dir}")


if __name__ == "__main__":
    main()
