"""
Her modelin bağımsız test setlerindeki görsel çıktılarını üretir.

Çıktılar: results/visuals/
  - Her model için confusion matrix (2 test seti)
  - Her model için metrik bar chart
  - Tüm modellerin F1 karşılaştırma grafiği
  - ROC eğrileri (2 test seti)
  - Precision-Recall eğrileri
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import expit
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, ConfusionMatrixDisplay,
)
from sklearn.preprocessing import LabelEncoder

from src.bert_model import predict_bert_with_scores
from src.data_utils import load_dataset
from src.evaluation import compute_classification_metrics, create_dataset_splits
from src.modeling import build_models

# ── Stil ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
})
PALETTE = {
    "MultinomialNB":     "#4C72B0",
    "LogisticRegression":"#55A868",
    "LinearSVC":         "#C44E52",
    "RandomForest":      "#8172B2",
    "XGBoost":           "#CCB974",
    "BERT":              "#64B5CD",
    "XGBoost+BERT":      "#E07B39",
}
TEST_COLORS = {"Ling-Spam": "#2196F3", "SpamAssassin 2002": "#FF5722"}


# ── Yardımcı ────────────────────────────────────────────────────────────────

def get_scores(pipeline, x, name, le):
    if hasattr(pipeline[-1], "predict_proba"):
        p = pipeline.predict_proba(x)
        return p[:, 1] if name == "XGBoost" else p[:, list(pipeline[-1].classes_).index("spam")]
    return expit(pipeline.decision_function(x))


def predict(pipeline, x, name, le):
    raw = pipeline.predict(x)
    return list(le.inverse_transform(raw) if name == "XGBoost" else raw)


def save(fig, path: Path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Kaydedildi: {path.name}")


# ── 1. Confusion Matrix ─────────────────────────────────────────────────────

def plot_confusion(y_true, y_pred, title: str, out: Path, color: str):
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Ham", "Spam"])
    disp.plot(ax=ax, colorbar=False, cmap=plt.cm.Blues)
    ax.set_title(title, pad=10)
    for text in disp.text_.ravel():
        text.set_fontsize(14)
    fig.tight_layout()
    save(fig, out)


# ── 2. Metrik Bar Chart ─────────────────────────────────────────────────────

def plot_metrics_bar(metrics_dict: dict, title: str, out: Path, color: str):
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    keys   = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    values = [metrics_dict[k] for k in keys]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=color, alpha=0.85, edgecolor="white", linewidth=1.2)
    ax.set_ylim(0, 1.12)
    ax.set_title(title, pad=10)
    ax.set_ylabel("Skor")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out)


# ── 3. Model Başına 2-Panel (confusion + metrik) ────────────────────────────

def plot_model_panel(y_true, y_pred, scores, m, model_name, test_name, out: Path, color: str):
    fig = plt.figure(figsize=(12, 4.5))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # — Sol: Confusion matrix
    ax_cm = fig.add_subplot(gs[0])
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm,
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"],
                linewidths=0.5, linecolor="white", cbar=False)
    ax_cm.set_title("Confusion Matrix")
    ax_cm.set_xlabel("Tahmin")
    ax_cm.set_ylabel("Gerçek")

    # — Orta: Metrikler
    ax_m = fig.add_subplot(gs[1])
    keys   = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    labels = ["Acc", "Prec", "Rec", "F1", "AUC"]
    vals   = [m[k] for k in keys]
    bars = ax_m.bar(labels, vals, color=color, alpha=0.85, edgecolor="white")
    ax_m.set_ylim(0, 1.15)
    ax_m.set_title("Metrikler")
    ax_m.axhline(0.5, color="gray", linestyle="--", lw=0.8, alpha=0.5)
    for b, v in zip(bars, vals):
        ax_m.text(b.get_x() + b.get_width()/2, b.get_height()+0.02,
                  f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax_m.spines[["top","right"]].set_visible(False)

    # — Sağ: ROC eğrisi (score varsa)
    ax_r = fig.add_subplot(gs[2])
    if scores is not None:
        y_bin = (np.array(y_true) == "spam").astype(int)
        fpr, tpr, _ = roc_curve(y_bin, scores)
        roc_auc = auc(fpr, tpr)
        ax_r.plot(fpr, tpr, color=color, lw=2, label=f"AUC = {roc_auc:.3f}")
        ax_r.plot([0,1],[0,1],"k--",lw=0.8)
        ax_r.set_xlabel("False Positive Rate")
        ax_r.set_ylabel("True Positive Rate")
        ax_r.set_title("ROC Eğrisi")
        ax_r.legend(loc="lower right")
        ax_r.spines[["top","right"]].set_visible(False)
    else:
        ax_r.text(0.5, 0.5, "Skor\nmevcut değil", ha="center", va="center",
                  transform=ax_r.transAxes, color="gray")
        ax_r.set_title("ROC Eğrisi")

    fig.suptitle(f"{model_name}  —  {test_name}", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, out)


# ── 4. Karşılaştırma Grafikleri ─────────────────────────────────────────────

def plot_f1_comparison(all_results: dict, out: Path):
    """
    all_results = {
      "Ling-Spam":          {"Model1": f1, ...},
      "SpamAssassin 2002":  {"Model1": f1, ...},
    }
    """
    test_names = list(all_results.keys())
    model_names = list(next(iter(all_results.values())).keys())
    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (tname, color) in enumerate(TEST_COLORS.items()):
        if tname not in all_results:
            continue
        vals = [all_results[tname].get(m, 0) for m in model_names]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=tname, color=color, alpha=0.85)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.008,
                    f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("Tüm Modeller — Bağımsız Test Setlerinde F1 Karşılaştırması", pad=12)
    ax.legend()
    ax.axhline(0.5, color="gray", linestyle="--", lw=0.7, alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out)


def plot_roc_all(roc_data: dict, test_name: str, out: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for mname, (y_bin, scores) in roc_data.items():
        if scores is None:
            continue
        fpr, tpr, _ = roc_curve(y_bin, scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=PALETTE.get(mname, "#888"),
                label=f"{mname}  (AUC={roc_auc:.3f})")
    ax.plot([0,1],[0,1],"k--",lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Eğrileri — {test_name}", pad=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out)


def plot_pr_all(pr_data: dict, test_name: str, out: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for mname, (y_bin, scores) in pr_data.items():
        if scores is None:
            continue
        prec, rec, _ = precision_recall_curve(y_bin, scores)
        pr_auc = auc(rec, prec)
        ax.plot(rec, prec, lw=2, color=PALETTE.get(mname, "#888"),
                label=f"{mname}  (AUC={pr_auc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Eğrileri — {test_name}", pad=10)
    ax.legend(loc="lower left", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out)


def plot_heatmap(summary: dict, out: Path):
    """Tüm model x metrik ısı haritası (her test seti için)."""
    for tname, model_metrics in summary.items():
        rows = []
        for mname, m in model_metrics.items():
            rows.append({
                "Model": mname,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
            })
        df = pd.DataFrame(rows).set_index("Model")
        fig, ax = plt.subplots(figsize=(9, len(rows) * 0.8 + 1.5))
        sns.heatmap(df, annot=True, fmt=".3f", cmap="YlOrRd",
                    vmin=0.5, vmax=1.0, ax=ax,
                    linewidths=0.5, linecolor="white", cbar_kws={"shrink": 0.8})
        ax.set_title(f"Model Performans Isı Haritası — {tname}", pad=12, fontsize=13, fontweight="bold")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        fig.tight_layout()
        safe_name = tname.replace(" ", "_").replace("/", "-")
        save(fig, out.parent / f"heatmap_{safe_name}.png")


# ── ANA FONKSİYON ────────────────────────────────────────────────────────────

def main():
    root       = Path(__file__).resolve().parent
    train_csv  = root / "data" / "raw" / "train_combined.csv"
    test_sets  = {
        "Ling-Spam":         root / "data" / "raw" / "lingspam.csv",
        "SpamAssassin 2002": root / "data" / "raw" / "spamassassin_2002.csv",
    }
    bert_dir   = root / "models" / "bert" / "best"
    out_dir    = root / "results" / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Eğitim verisi yükleniyor...")
    train_df = load_dataset(train_csv)
    splits   = create_dataset_splits(train_df)
    le = LabelEncoder().fit(["ham", "spam"])

    print("Modeller eğitiliyor...")
    trained = {}
    for name, pipeline in build_models().items():
        fit_labels = le.transform(splits.train_df["label"]) if name == "XGBoost" else splits.train_df["label"]
        pipeline.fit(splits.train_df["text"], fit_labels)
        trained[name] = pipeline
        print(f"  ✓ {name}")

    # Tüm sonuçları biriktir
    f1_comparison  = {}   # {test_name: {model: f1}}
    full_summary   = {}   # {test_name: {model: metrics_dict}}

    for test_name, test_csv in test_sets.items():
        print(f"\n{'='*55}")
        print(f"  TEST: {test_name}")
        print(f"{'='*55}")

        ext_df = load_dataset(test_csv)
        x_ext  = ext_df["text"]
        y_ext  = ext_df["label"].tolist()

        f1_comparison[test_name] = {}
        full_summary[test_name]  = {}
        roc_data = {}
        pr_data  = {}
        safe_test = test_name.replace(" ", "_").replace("/", "-")

        for model_name, pipeline in trained.items():
            color = PALETTE.get(model_name, "#888888")
            preds  = predict(pipeline, x_ext, model_name, le)
            scores = get_scores(pipeline, x_ext, model_name, le)
            m      = compute_classification_metrics(y_ext, preds, scores)

            f1_comparison[test_name][model_name] = m["f1_score"]
            full_summary[test_name][model_name]  = m

            y_bin = (np.array(y_ext) == "spam").astype(int)
            roc_data[model_name] = (y_bin, scores)
            pr_data[model_name]  = (y_bin, scores)

            print(f"\n  {model_name}")
            print(f"    Acc={m['accuracy']:.3f}  Prec={m['precision']:.3f}  Rec={m['recall']:.3f}  F1={m['f1_score']:.3f}  AUC={m['roc_auc']:.3f}")

            # Panel: confusion + metrik + ROC
            plot_model_panel(
                y_ext, preds, scores, m,
                model_name, test_name,
                out_dir / f"{safe_test}_{model_name}_panel.png",
                color,
            )

        # BERT
        if bert_dir.exists():
            print(f"\n  BERT")
            bert_preds, bert_scores = predict_bert_with_scores(
                x_ext.tolist(), bert_dir, device="auto", max_length=128
            )
            bert_m = compute_classification_metrics(y_ext, bert_preds, bert_scores)
            f1_comparison[test_name]["BERT"] = bert_m["f1_score"]
            full_summary[test_name]["BERT"]  = bert_m
            print(f"    Acc={bert_m['accuracy']:.3f}  Prec={bert_m['precision']:.3f}  Rec={bert_m['recall']:.3f}  F1={bert_m['f1_score']:.3f}  AUC={bert_m['roc_auc']:.3f}")

            y_bin = (np.array(y_ext) == "spam").astype(int)
            roc_data["BERT"] = (y_bin, bert_scores)
            pr_data["BERT"]  = (y_bin, bert_scores)

            plot_model_panel(
                y_ext, bert_preds, bert_scores, bert_m,
                "BERT", test_name,
                out_dir / f"{safe_test}_BERT_panel.png",
                PALETTE["BERT"],
            )

        # ROC ve PR eğrileri (tüm modeller)
        plot_roc_all(roc_data, test_name, out_dir / f"{safe_test}_roc_all.png")
        plot_pr_all(pr_data,   test_name, out_dir / f"{safe_test}_pr_all.png")

    # Genel F1 karşılaştırma
    print("\nGenel karşılaştırma grafikleri üretiliyor...")
    plot_f1_comparison(f1_comparison, out_dir / "f1_comparison_all.png")
    plot_heatmap(full_summary, out_dir / "heatmap_placeholder.png")

    # Özet tablo
    rows = []
    for tname, models in full_summary.items():
        for mname, m in models.items():
            rows.append({"test_set": tname, "model": mname, **m})
    pd.DataFrame(rows).round(4).to_csv(out_dir / "visual_summary.csv", index=False)

    print(f"\n✓ Tüm görseller hazır: {out_dir}")
    print(f"  Toplam dosya: {len(list(out_dir.glob('*.png')))} grafik")


if __name__ == "__main__":
    main()
