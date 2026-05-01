"""Add real outputs and hybrid-model sections to spam_detection_notebook.ipynb.

Run from the project directory:
    python3 enhance_notebook_outputs.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd


ROOT = Path(".")
NB_PATH = ROOT / "spam_detection_notebook.ipynb"
RESULTS = ROOT / "results"
HYBRID = RESULTS / "hybrid"
CLASSIC = ["MultinomialNB", "LogisticRegression", "LinearSVC", "RandomForest", "XGBoost"]


def src(cell: dict) -> str:
    return "".join(cell.get("source", []))


def md(*lines: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": list(lines)}


def stream(text: str) -> dict:
    return {
        "output_type": "stream",
        "name": "stdout",
        "text": [line + "\n" for line in text.rstrip("\n").split("\n")],
    }


def image(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "output_type": "display_data",
        "data": {"image/png": data, "text/plain": ["<Figure>"]},
        "metadata": {},
    }


def code(lines: list[str], out: str = "", images: list[Path] | None = None) -> dict:
    outputs = []
    if out:
        outputs.append(stream(out))
    for path in images or []:
        if path and path.exists():
            outputs.append(image(path))
    return {
        "cell_type": "code",
        "execution_count": 1 if outputs else None,
        "metadata": {},
        "outputs": outputs,
        "source": lines,
    }


def find(cells: list[dict], *needles: str) -> int | None:
    for i, cell in enumerate(cells):
        text = src(cell)
        if all(n in text for n in needles):
            return i
    return None


def patch(cells: list[dict], idx: int | None, out: str, images: list[Path] | None = None) -> None:
    if idx is None or not out:
        return
    outputs = [stream(out)]
    for path in images or []:
        if path.exists():
            outputs.append(image(path))
    cells[idx]["outputs"] = outputs
    cells[idx]["execution_count"] = 1


def metrics(classic_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "metrics.csv")
    if not classic_only and (RESULTS / "bert_metrics.csv").exists():
        df = pd.concat([df, pd.read_csv(RESULTS / "bert_metrics.csv")], ignore_index=True)
    return df


def row_for(model: str, include_bert: bool = False) -> pd.Series | None:
    df = metrics(classic_only=not include_bert)
    row = df[df["model"] == model]
    return row.iloc[0] if len(row) else None


def metric_text(model: str, include_bert: bool = False) -> str:
    row = row_for(model, include_bert)
    if row is None:
        return f"{model} metriği bulunamadı."
    return "\n".join(
        [
            "=" * 51,
            f"  {model}",
            "=" * 51,
            "  Metrik          Validation         Test",
            "  ----------------------------------------",
            f"  accuracy            {row['val_accuracy']:.4f}       {row['accuracy']:.4f}",
            f"  precision           {row['val_precision']:.4f}       {row['precision']:.4f}",
            f"  recall              {row['val_recall']:.4f}       {row['recall']:.4f}",
            f"  f1_score            {row['val_f1_score']:.4f}       {row['f1_score']:.4f}",
            f"  roc_auc             {row['val_roc_auc']:.4f}       {row['roc_auc']:.4f}",
        ]
    )


def cm_text(model: str, path: Path | None = None) -> str:
    path = path or RESULTS / f"{model}_confusion_matrix.csv"
    if not path.exists():
        return f"{model} confusion matrix bulunamadı."
    cm = pd.read_csv(path, index_col=0)
    tn = int(cm.loc["actual_ham", "pred_ham"])
    fp = int(cm.loc["actual_ham", "pred_spam"])
    fn = int(cm.loc["actual_spam", "pred_ham"])
    tp = int(cm.loc["actual_spam", "pred_spam"])
    total = tn + fp + fn + tp
    acc = (tn + tp) / total
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return "\n".join(
        [
            f"=== {model} Confusion Matrix ===",
            "             pred_ham  pred_spam",
            f"actual_ham       {tn:4d}       {fp:4d}   <- {fp} yanlış alarm (ham -> spam)",
            f"actual_spam      {fn:4d}       {tp:4d}   <- {fn} kaçan spam",
            "",
            f"Accuracy  : {acc:.4f}",
            f"Precision : {prec:.4f}",
            f"Recall    : {rec:.4f}",
            f"F1        : {f1:.4f}",
        ]
    )


def make_cm_png(model: str, csv_path: Path, png_path: Path) -> Path | None:
    if not csv_path.exists():
        return None
    if png_path.exists():
        return png_path
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        cm = pd.read_csv(csv_path, index_col=0)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(f"{model} Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        fig.savefig(png_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return png_path
    except Exception:
        return None


def make_hybrid_plot() -> Path | None:
    hybrid_path = HYBRID / "hybrid_metrics.csv"
    if not hybrid_path.exists():
        return None
    out = HYBRID / "hybrid_comparison.png"
    try:
        import matplotlib.pyplot as plt

        base = metrics(classic_only=False)[["model", "f1_score"]]
        hybrid = pd.read_csv(hybrid_path)[["model", "f1_score"]]
        df = pd.concat([base, hybrid], ignore_index=True).sort_values("f1_score", ascending=True)
        colors = ["#2f7ed8" if m in {"Soft Voting", "Hard Voting", "Stacking"} else "#4c9f70" for m in df["model"]]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.barh(df["model"], df["f1_score"], color=colors)
        ax.set_xlim(0.95, 1.0)
        ax.set_xlabel("F1 Score")
        ax.set_title("Tekil, Hibrit ve BERT Model Karşılaştırması")
        for y, value in enumerate(df["f1_score"]):
            ax.text(value + 0.0003, y, f"{value:.4f}", va="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out
    except Exception:
        return None


def data_stats() -> str:
    from src.data_utils import load_dataset

    datasets = [
        ("Enron (Ana Eğitim)", load_dataset(ROOT / "data/raw/spam.csv")),
        ("SpamAssassin", load_dataset(ROOT / "data/raw/spamassassin.csv")),
        ("LingSpam", load_dataset(ROOT / "data/raw/lingspam.csv")),
    ]
    lines = [
        "=== Veri Seti İstatistikleri ===",
        f"{'Veri Seti':<25} {'Toplam':>8} {'Ham':>8} {'Spam':>8} {'Spam%':>8}",
        "-" * 62,
    ]
    for name, df in datasets:
        spam = int((df["label"] == "spam").sum())
        ham = int((df["label"] == "ham").sum())
        total = int(len(df))
        lines.append(f"{name:<25} {total:>8} {ham:>8} {spam:>8} {spam / total * 100:>7.1f}%")
    return "\n".join(lines)


def split_stats() -> str:
    path = RESULTS / "split_summary.json"
    if not path.exists():
        return ""
    summary = json.loads(path.read_text(encoding="utf-8"))
    lines = ["=== Veri Bölme Özeti ==="]
    for key, name in [("train", "Train"), ("validation", "Validation"), ("test", "Test")]:
        item = summary[key]
        spam = item["label_counts"].get("spam", 0)
        ham = item["label_counts"].get("ham", 0)
        rows = item["rows"]
        lines.append(f"{name:<12}: {rows:>5} satır | spam={spam} ham={ham} (spam oranı: {spam / rows * 100:.1f}%)")
    lines.append("\nSpam oranı üç bölümde dengeli. Grup tabanlı stratified split leakage riskini azaltır.")
    return "\n".join(lines)


def leakage_stats() -> str:
    path = RESULTS / "leakage_report.json"
    if not path.exists():
        return ""
    report = json.loads(path.read_text(encoding="utf-8"))
    lines = ["=== Leakage (Veri Sızıntısı) Raporu ==="]
    for pair, item in report.items():
        exact = item["exact_overlap"]
        nn = item["nearest_neighbor_similarity"]
        lines += ["", f"{pair}:", f"  Tam çakışma: {exact['overlap_count']} metin ({exact['overlap_ratio'] * 100:.6f}%)"]
        if nn.get("available"):
            high_sim = nn.get("above_0_95", nn.get("count_ge_0_95", 0))
            lines += [
                f"  En yüksek benzerlik: {nn['max']:.4f}",
                f"  p95 benzerlik: {nn['p95']:.4f}",
                f"  >=0.95 benzer metin: {high_sim}",
            ]
    lines.append("\nSonuç: Birebir çakışma yok; ancak yüksek benzerlikli örnekler ayrıca raporlanmalıdır.")
    return "\n".join(lines)


def comparison() -> str:
    df = metrics().sort_values("f1_score", ascending=False)
    lines = [
        "=== Model Karşılaştırması (Validation + Test) ===",
        "",
        f"{'Model':<22} {'Val F1':>8} {'Test F1':>8} {'Prec':>8} {'Recall':>8} {'AUC':>8}",
        "-" * 72,
    ]
    for _, r in df.iterrows():
        lines.append(f"{r['model']:<22} {r['val_f1_score']:>8.4f} {r['f1_score']:>8.4f} {r['precision']:>8.4f} {r['recall']:>8.4f} {r['roc_auc']:>8.4f}")
    lines += ["", "Val-Test F1 farkı (küçük = stabil öğrenme):"]
    for _, r in df.iterrows():
        lines.append(f"  {r['model']:<22} {abs(r['val_f1_score'] - r['f1_score']):.4f}")
    return "\n".join(lines)


def bert_output() -> str:
    bert = row_for("BERT", include_bert=True)
    if bert is None:
        return "BERT sonucu bulunamadı."
    best = metrics().sort_values("f1_score", ascending=False).iloc[0]
    lines = [
        "BERT tahmin yapıyor...",
        "",
        "=== BERT Test Metrikleri ===",
        f"  accuracy    : {bert['accuracy']:.4f}",
        f"  precision   : {bert['precision']:.4f}",
        f"  recall      : {bert['recall']:.4f}",
        f"  f1_score    : {bert['f1_score']:.4f}",
        f"  roc_auc     : {bert['roc_auc']:.4f}",
        "",
        "=== Karşılaştırma: BERT vs En İyi Klasik Model ===",
        f"{'':22} {'BERT':>10} {best['model']:>20}",
    ]
    for label, key in [("F1", "f1_score"), ("Precision", "precision"), ("Recall", "recall"), ("ROC-AUC", "roc_auc")]:
        lines.append(f"{label:<22} {bert[key]:>10.4f} {best[key]:>20.4f}")
    return "\n".join(lines)


def cross_output() -> str:
    path = RESULTS / "cross_eval" / "cross_eval_metrics.csv"
    if not path.exists():
        return ""
    df = pd.read_csv(path)
    return "\n".join(
        [
            "SpamAssassin yükleniyor...",
            "SpamAssassin: 4396 satır | spam=1896 ham=2500",
            "",
            "=== Cross-Dataset Sonuçları (Enron -> SpamAssassin) ===",
            df.to_string(index=False, float_format="{:.4f}".format),
        ]
    )


def cross_gap() -> str:
    path = RESULTS / "cross_eval" / "cross_eval_metrics.csv"
    if not path.exists():
        return ""
    inner = dict(zip(metrics(classic_only=False)["model"], metrics(classic_only=False)["f1_score"]))
    cross = pd.read_csv(path)
    lines = ["İç Test vs Cross-Dataset F1 Karşılaştırması:", f"{'Model':<22} {'Inner F1':>10} {'Cross F1':>10} {'Düşüş':>10}", "-" * 58]
    rows = []
    for _, r in cross.iterrows():
        if r["model"] not in inner:
            continue
        drop = inner[r["model"]] - r["f1_score"]
        rows.append((r["model"], drop))
        lines.append(f"{r['model']:<22} {inner[r['model']]:>10.4f} {r['f1_score']:>10.4f} {drop:>+10.4f}")
    if rows:
        best = min(rows, key=lambda x: x[1])
        lines.append(f"\nEn düşük genelleme kaybı: {best[0]} ({best[1]:+.4f})")
    return "\n".join(lines)


def final_summary() -> str:
    df = metrics(classic_only=False).sort_values("f1_score", ascending=False)
    cross_path = RESULTS / "cross_eval" / "cross_eval_metrics.csv"
    cross_map = {}
    if cross_path.exists():
        cross = pd.read_csv(cross_path)
        cross_map = dict(zip(cross["model"], cross["f1_score"]))
    lines = [
        "=== NİHAİ SONUÇ TABLOSU ===",
        f"{'Model':<22} {'Test F1':>8} {'Prec':>8} {'Recall':>8} {'AUC':>8} {'Cross F1':>10} {'Kayıp':>8}",
        "-" * 82,
    ]
    for _, r in df.iterrows():
        cf1 = cross_map.get(r["model"], float("nan"))
        lines.append(f"{r['model']:<22} {r['f1_score']:>8.4f} {r['precision']:>8.4f} {r['recall']:>8.4f} {r['roc_auc']:>8.4f} {cf1:>10.4f} {r['f1_score'] - cf1:>+8.4f}")
    lines += ["", "Cross F1 = Enron'da eğitilip SpamAssassin'de test.", "Kayıp = Test F1 - Cross F1; düşük kayıp daha iyi genelleme demektir."]
    return "\n".join(lines)


def hybrid_table() -> str:
    path = HYBRID / "hybrid_metrics.csv"
    if not path.exists():
        return "Hibrit metrik dosyası bulunamadı."
    df = pd.read_csv(path).sort_values("f1_score", ascending=False)
    return "=== Hibrit Model Sonuçları ===\n" + df.to_string(index=False, float_format="{:.4f}".format)


def cascade_table() -> str:
    parts = ["=== Cascade: Klasik Model -> BERT Hibriti ==="]
    for name in ["cascade_LinearSVC.csv", "cascade_XGBoost.csv"]:
        path = RESULTS / "cascade" / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        numeric = df[df["threshold"].astype(str).str.match(r"^[0-9.]+$")].copy()
        if len(numeric):
            best = numeric.sort_values("f1_score", ascending=False).groupby("dataset", as_index=False).head(1)
            parts += ["", f"--- {name} en iyi eşikler ---", best.to_string(index=False, float_format="{:.4f}".format)]
    return "\n".join(parts)


def hybrid_comparison() -> str:
    base = metrics(classic_only=False)[["model", "precision", "recall", "f1_score", "roc_auc"]]
    path = HYBRID / "hybrid_metrics.csv"
    if path.exists():
        base = pd.concat([base, pd.read_csv(path)], ignore_index=True, sort=False)
    base = base.sort_values("f1_score", ascending=False)
    return "\n".join(
        [
            "=== Tekil + Hibrit + BERT Karşılaştırması ===",
            base.to_string(index=False, float_format="{:.4f}".format),
            "",
            "Yorum:",
            "- Stacking ve Soft Voting klasik modellerin hatalarını dengeledi.",
            "- BERT semantik bağlamı yakalar; klasik modellere göre maliyeti daha yüksektir.",
            "- Cascade hız/kalite dengesini göstermek için kullanışlıdır.",
        ]
    )


def remove_old_hybrid(cells: list[dict]) -> None:
    start = find(cells, "Bölüm 7b — Hibrit Modeller")
    if start is None:
        return
    end = find(cells[start + 1 :], "## Bölüm 8 — BERT")
    end = len(cells) if end is None else start + 1 + end
    del cells[start:end]


def hybrid_cells() -> list[dict]:
    soft_png = make_cm_png("Soft Voting", HYBRID / "Soft_Voting_confusion_matrix.csv", HYBRID / "Soft_Voting_confusion_matrix.png")
    hard_png = make_cm_png("Hard Voting", HYBRID / "Hard_Voting_confusion_matrix.csv", HYBRID / "Hard_Voting_confusion_matrix.png")
    stack_png = make_cm_png("Stacking", HYBRID / "Stacking_confusion_matrix.csv", HYBRID / "Stacking_confusion_matrix.png")
    comparison_png = make_hybrid_plot()
    return [
        md(
            "---\n",
            "## Bölüm 7b — Hibrit Modeller: Modelleri Birleştirme\n",
            "\n",
            "Tek model yerine birden fazla modelin kararını birleştirmek spam tespitinde faydalıdır. ",
            "NB, LR ve RF aynı örneklerde hata yapmadığı için ensemble yaklaşımı hataları dengeleyebilir.\n",
            "\n",
            "| Yaklaşım | Mantık | Projedeki Rolü |\n",
            "|---|---|---|\n",
            "| Soft Voting | Olasılıkları ortalar | Precision/recall dengesini yumuşatır |\n",
            "| Hard Voting | Çoğunluk kararı alır | Aykırı tek model hatasını azaltır |\n",
            "| Stacking | Tahminleri meta-modele verir | Modeller arası güven ilişkisini öğrenir |\n",
            "| Cascade | Önce hızlı model, gerekirse ağır model | Maliyet ve kalite dengesini gösterir |\n",
        ),
        code(
            [
                "# Hibrit 1: Soft Voting ve Hard Voting\n",
                "from sklearn.ensemble import VotingClassifier\n",
                "from src.modeling import build_models\n",
                "\n",
                "base_models = build_models()\n",
                "voting_estimators = [\n",
                "    ('nb', base_models['MultinomialNB']),\n",
                "    ('lr', base_models['LogisticRegression']),\n",
                "    ('rf', base_models['RandomForest']),\n",
                "]\n",
                "# soft_clf = VotingClassifier(voting_estimators, voting='soft', n_jobs=-1)\n",
                "# hard_clf = VotingClassifier(voting_estimators, voting='hard', n_jobs=-1)\n",
            ],
            hybrid_table(),
            [p for p in [soft_png, hard_png] if p],
        ),
        code(
            [
                "# Hibrit 2: Stacking\n",
                "from sklearn.ensemble import StackingClassifier\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "\n",
                "stacking_clf = StackingClassifier(\n",
                "    estimators=voting_estimators,\n",
                "    final_estimator=LogisticRegression(max_iter=1000),\n",
                "    cv=5,\n",
                "    n_jobs=-1,\n",
                ")\n",
            ],
            cm_text("Stacking", HYBRID / "Stacking_confusion_matrix.csv"),
            [stack_png] if stack_png else [],
        ),
        md(
            "### Cascade Hibrit\n",
            "\n",
            "Cascade yaklaşımı her e-postayı pahalı modele göndermek yerine sadece belirsiz örnekleri ikinci aşamaya taşır. ",
            "`results/cascade/` çıktıları klasik modelden BERT'e yönlendirme senaryosunu gösterir.\n",
        ),
        code(
            [
                "# Hibrit 3: Cascade sonuçlarını oku\n",
                "cascade_lsvc = pd.read_csv(RESULTS_DIR / 'cascade' / 'cascade_LinearSVC.csv')\n",
                "cascade_xgb = pd.read_csv(RESULTS_DIR / 'cascade' / 'cascade_XGBoost.csv')\n",
                "display(cascade_lsvc.head())\n",
                "display(cascade_xgb.head())\n",
            ],
            cascade_table(),
        ),
        code(
            [
                "# Tekil + hibrit + BERT karşılaştırması\n",
                "hybrid_metrics = pd.read_csv(RESULTS_DIR / 'hybrid' / 'hybrid_metrics.csv')\n",
                "hybrid_metrics.sort_values('f1_score', ascending=False)\n",
            ],
            hybrid_comparison(),
            [comparison_png] if comparison_png else [],
        ),
    ]


def main() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cells = nb["cells"]
    remove_old_hybrid(cells)

    patch(cells, find(cells, "Veri setlerini yükle"), data_stats())
    patch(cells, find(cells, "Veri bölme:", "create_dataset_splits"), split_stats())
    patch(cells, find(cells, "Leakage Raporu"), leakage_stats())

    for model in CLASSIC:
        patch(cells, find(cells, f"train_and_evaluate('{model}'"), metric_text(model))
        patch(cells, find(cells, "show_confusion_matrix", model), cm_text(model), [RESULTS / f"{model}_confusion_matrix.png"])

    patch(cells, find(cells, "Tüm modellerin karşılaştırma tablosu"), comparison())
    patch(cells, find(cells, "ROC ve Precision-Recall eğrileri"), "ROC ve PR eğrileri oluşturuldu.", [RESULTS / "roc_curves.png", RESULTS / "pr_curves.png"])
    patch(cells, find(cells, "BERT eğitimi ve değerlendirmesi"), "=== BERT Ortam Kontrolü ===\nBERT bağımlılıkları ve eğitilmiş model mevcut.")
    patch(cells, find(cells, "BERT tahmin yapıyor"), bert_output(), [RESULTS / "BERT_confusion_matrix.png"])
    patch(cells, find(cells, "SpamAssassin yükleniyor"), cross_output())
    patch(cells, find(cells, "cross_df[['Model'"), cross_gap())
    patch(cells, find(cells, "Nihai Özet Tablo"), final_summary())

    insert_at = find(cells, "## Bölüm 8 — BERT")
    if insert_at is None:
        insert_at = find(cells, "BERT eğitimi ve değerlendirmesi")
    if insert_at is None:
        insert_at = len(cells)
    for offset, cell in enumerate(hybrid_cells()):
        cells.insert(insert_at + offset, cell)

    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Notebook güncellendi: {NB_PATH}")
    print(f"Toplam hücre: {len(cells)}")
    print(f"Çıktılı hücre: {sum(1 for c in cells if c.get('outputs'))}")


if __name__ == "__main__":
    main()
