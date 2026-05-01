# ============================================================
#  modeling.py — Model Oluşturma, Eğitim ve Görselleştirme
#  Görev: 5 klasik ML modelini oluşturur, eğitir, değerlendirir
#         ve sonuçları (confusion matrix, ROC, PR, feature importance) kaydeder.
# ============================================================

import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler
from sklearn.svm import LinearSVC

from src.evaluation import DatasetSplits, compute_classification_metrics

try:
    from xgboost import XGBClassifier
except ModuleNotFoundError:
    XGBClassifier = None  # XGBoost kurulu değilse modeli atla


class SpamFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Kelime içeriğine değil, e-postanın davranışsal özelliklerine bakan özellik çıkarıcı.
    TF-IDF vektörleriyle birlikte FeatureUnion içinde kullanılır.

    Neden bu özellikler?
    Spam e-postalar genellikle belirli davranışsal örüntüler sergiler:
    - Çok fazla büyük harf (dikkat çekmek için)
    - URL ve para ifadeleri (tıklat ve kazan)
    - Aciliyet dili (bugün bitecek, hemen tıkla)
    - Abonelik iptali dili (bir spam gönderici gerçekten iptal etmez)

    Tüm özellikler [0, ∞) aralığında → MultinomialNB uyumlu.
    """

    _URL_RE    = re.compile(r"https?://\S+|www\.\S+", re.I)
    _EMAIL_RE  = re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.I)
    _MONEY_RE  = re.compile(r"[\$£€]|\b\d+[,.]?\d*\s*(?:dollar|usd|gbp|eur)\b", re.I)
    _HTML_RE   = re.compile(r"<[^>]+>")
    _ALLCAPS_RE = re.compile(r"\b[A-Z]{3,}\b")
    _UNSUB_RE  = re.compile(r"unsubscribe|opt.?out|remove\s+me", re.I)
    _URGENT_RE = re.compile(r"\b(urgent|act now|limited time|expires?|today only|guaranteed)\b", re.I)
    _PUNCT_RE  = re.compile(r"[!?.,;:]")

    def fit(self, X, y=None):
        return self  # sklearn API gereği fit() kendini döndürür

    def transform(self, X):
        return np.array([self._extract(t) for t in X], dtype=np.float32)

    def _extract(self, text: str) -> list[float]:
        n = max(len(text), 1)
        low = text.lower()
        words = text.split()
        n_words = max(len(words), 1)

        # Karakter düzeyinde oranlar
        upper_ratio    = sum(1 for c in text if c.isupper()) / n
        digit_ratio    = sum(1 for c in text if c.isdigit()) / n
        punct_density  = len(self._PUNCT_RE.findall(text)) / n_words
        exclaim        = text.count("!")
        question       = text.count("?")

        # Spam sinyalleri
        url_count      = len(self._URL_RE.findall(text))
        email_count    = len(self._EMAIL_RE.findall(text))
        money_count    = len(self._MONEY_RE.findall(text))
        html_ratio     = len(self._HTML_RE.findall(text)) / n_words
        allcaps_count  = len(self._ALLCAPS_RE.findall(text))
        unsub_flag     = float(bool(self._UNSUB_RE.search(text)))
        urgent_count   = len(self._URGENT_RE.findall(text))

        # Sözcük düzeyinde özellikler
        unique_ratio   = len(set(w.lower() for w in words)) / n_words  # kelime çeşitliliği (düşükse tekrarlı spam olabilir)
        avg_word_len   = np.mean([len(w) for w in words]) if words else 0.0
        text_len_norm  = min(n / 5000.0, 1.0)  # metin uzunluğu 5000'e normalize edildi

        # Promosyon kelimeleri sayısı
        free_count     = low.count("free")
        click_count    = low.count("click")
        win_count      = low.count("win") + low.count("winner") + low.count("prize")
        offer_count    = low.count("offer") + low.count("deal") + low.count("discount")

        return [
            upper_ratio, digit_ratio, punct_density, exclaim, question,
            url_count, email_count, money_count, html_ratio, allcaps_count,
            unsub_flag, urgent_count, unique_ratio, avg_word_len, text_len_norm,
            free_count, click_count, win_count, offer_count,
        ]


def _tfidf(max_features: int | None = None, ngram: tuple = (1, 2)) -> TfidfVectorizer:
    """
    TF-IDF vektörleştirici.
    sublinear_tf=True → log(1+tf) kullanır, sık geçen kelimelere aşırı ağırlık vermez.
    """
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=ngram,
        min_df=2,
        max_df=0.95,
        max_features=max_features,
        sublinear_tf=True,
    )


def _union(ngram: tuple = (1, 2), max_features: int | None = None) -> FeatureUnion:
    """TF-IDF özelliklerini ve davranışsal özellikleri birleştirir."""
    return FeatureUnion([
        ("tfidf", _tfidf(max_features=max_features, ngram=ngram)),
        ("hand",  SpamFeatureExtractor()),
    ])


def build_models() -> dict[str, Pipeline]:
    """
    5 farklı sınıflandırıcıdan oluşan model sözlüğünü döndürür.

    Tasarım notları:
    - MultinomialNB: yalnızca TF-IDF alır (negatif değer kabul etmez, davranışsal özellik uyumlu değil)
    - Doğrusal modeller: TF-IDF + davranışsal, MaxAbsScaler ile normalize edilir
    - Ağaç modelleri: TF-IDF + davranışsal (ağaçlar ölçeklemeden bağımsızdır)
    - class_weight='balanced': dengesiz veri setlerinde her iki sınıfa eşit önem verir
    """
    models = {
        "MultinomialNB": Pipeline([
            ("tfidf", _tfidf(ngram=(1, 2))),
            ("model", MultinomialNB(alpha=0.1)),
        ]),
        "LogisticRegression": Pipeline([
            ("features", _union(ngram=(1, 2))),
            ("scaler",   MaxAbsScaler()),
            ("model",    LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)),
        ]),
        "LinearSVC": Pipeline([
            ("features", _union(ngram=(1, 2))),
            ("scaler",   MaxAbsScaler()),
            ("model",    LinearSVC(class_weight="balanced", C=0.5, max_iter=2000)),
        ]),
        "RandomForest": Pipeline([
            ("features", _union(ngram=(1, 1), max_features=5_000)),
            ("model",    RandomForestClassifier(
                n_estimators=300, max_depth=30,
                class_weight="balanced", n_jobs=-1, random_state=42,
            )),
        ]),
    }

    # XGBoost kurulu değilse atla
    if XGBClassifier is not None:
        models["XGBoost"] = Pipeline([
            ("features", _union(ngram=(1, 1), max_features=5_000)),
            ("model",    XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                use_label_encoder=False, eval_metric="logloss",
                scale_pos_weight=1,
                random_state=42, n_jobs=-1,
            )),
        ])

    return models


def evaluate_models(
    splits: DatasetSplits,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict, dict, dict[str, Pipeline]]:
    """
    Tüm modelleri eğitir ve hem validation hem test seti üzerinde değerlendirir.
    Dönen değerler: metrik tablosu, confusion matrix'ler, ROC/PR verileri, eğitilmiş pipeline'lar.
    """
    x_train = splits.train_df["text"]
    y_train = splits.train_df["label"]
    x_val = splits.val_df["text"]
    y_val = splits.val_df["label"]
    x_test = splits.test_df["text"]
    y_test = splits.test_df["label"]

    rows = []
    confusion_matrices = {}
    _roc_data: dict = {}
    _pr_data: dict = {}
    trained_pipelines: dict[str, Pipeline] = {}

    # XGBoost sayısal etiket ister (ham=0, spam=1); diğerleri string etiket kabul eder
    le = LabelEncoder().fit(["ham", "spam"])

    for model_name, pipeline in build_models().items():
        fit_labels = le.transform(y_train) if model_name == "XGBoost" else y_train
        pipeline.fit(x_train, fit_labels)
        trained_pipelines[model_name] = pipeline

        raw_val_preds = pipeline.predict(x_val)
        raw_preds = pipeline.predict(x_test)
        val_predictions = le.inverse_transform(raw_val_preds) if model_name == "XGBoost" else raw_val_preds
        predictions = le.inverse_transform(raw_preds) if model_name == "XGBoost" else raw_preds

        # Olasılık skoru olmayan modeller (LinearSVC) için decision_function kullan
        if hasattr(pipeline[-1], "predict_proba"):
            val_proba = pipeline.predict_proba(x_val)
            proba = pipeline.predict_proba(x_test)
            if model_name == "XGBoost":
                val_scores = val_proba[:, 1]
                scores = proba[:, 1]
            else:
                val_scores = val_proba[:, list(pipeline[-1].classes_).index("spam")]
                scores = proba[:, list(pipeline[-1].classes_).index("spam")]
        else:
            val_scores = pipeline.decision_function(x_val)
            scores = pipeline.decision_function(x_test)

        val_metrics = compute_classification_metrics(y_val, val_predictions, val_scores)
        test_metrics = compute_classification_metrics(y_test, predictions, scores)

        rows.append(
            {
                "model": model_name,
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
        )

        # ROC ve PR eğrisi için ikili (0/1) etiket gerekir
        y_test_bin = (y_test == "spam").astype(int)
        _roc_data[model_name] = (y_test_bin, scores)
        _pr_data[model_name] = (y_test_bin, scores)

        confusion_matrices[model_name] = pd.DataFrame(
            confusion_matrix(y_test, predictions, labels=["ham", "spam"]),
            index=["actual_ham", "actual_spam"],
            columns=["pred_ham", "pred_spam"],
        )

    # F1 skoruna göre sırala (en yüksek önce)
    metrics_df = pd.DataFrame(rows).sort_values(by="f1_score", ascending=False).reset_index(drop=True)
    return metrics_df, confusion_matrices, _roc_data, _pr_data, trained_pipelines


def save_results(
    metrics_df: pd.DataFrame,
    confusion_matrices: dict[str, pd.DataFrame],
    results_dir: Path,
    roc_data: dict | None = None,
    pr_data: dict | None = None,
    pipelines: dict | None = None,
) -> None:
    """Tüm sonuçları (CSV, PNG, modeller) diske kaydeder."""
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)

    for model_name, matrix_df in confusion_matrices.items():
        matrix_df.to_csv(results_dir / f"{model_name}_confusion_matrix.csv")
        plot_confusion_matrix(matrix_df, model_name, results_dir)

    if roc_data:
        plot_roc_curves(roc_data, results_dir)
    if pr_data:
        plot_pr_curves(pr_data, results_dir)
    if pipelines:
        plot_feature_importance(pipelines, results_dir)
        _save_best_model(pipelines, metrics_df, results_dir.parent / "models")


def _save_best_model(pipelines: dict, metrics_df: pd.DataFrame, models_dir: Path) -> None:
    """Validation F1'e göre en iyi modeli .joblib formatında kaydeder (uygulama tarafından yüklenir)."""
    selection_column = "val_f1_score" if "val_f1_score" in metrics_df.columns else "f1_score"
    best_name = metrics_df.sort_values(by=selection_column, ascending=False).iloc[0]["model"]
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / f"{best_name}.joblib"
    joblib.dump(pipelines[best_name], out_path)
    print(f"Best model saved: {out_path}")


# SpamFeatureExtractor'ın ürettiği özelliklerin sıralı isimleri
# Görselleştirme ve raporlamada kullanılır
_HAND_FEATURE_NAMES = [
    "upper_ratio", "digit_ratio", "punct_density", "exclaim", "question",
    "url_count", "email_count", "money_count", "html_ratio", "allcaps_count",
    "unsub_flag", "urgent_count", "unique_ratio", "avg_word_len", "text_len_norm",
    "free_count", "click_count", "win_count", "offer_count",
]


def _get_feature_names(pipeline: Pipeline) -> list[str] | None:
    """Pipeline'dan özellik isimlerini çıkarır (TF-IDF kelime listesi + davranışsal özellik isimleri)."""
    steps = pipeline.named_steps
    if "tfidf" in steps:
        return list(steps["tfidf"].get_feature_names_out())
    if "features" in steps:
        union = steps["features"]
        names: list[str] = []
        for name, trans in union.transformer_list:
            if hasattr(trans, "get_feature_names_out"):
                names.extend(trans.get_feature_names_out())
            else:
                names.extend(_HAND_FEATURE_NAMES)
        return names
    return None


def plot_feature_importance(pipelines: dict, results_dir: Path, top_n: int = 20) -> None:
    """
    Doğrusal modeller (LogisticRegression, LinearSVC, MultinomialNB) için
    en önemli spam ve ham sinyallerini gösteren yatay bar grafikleri çizer.
    Pozitif katsayı → spam sinyali (kırmızı), negatif → ham sinyali (mavi).
    """
    for model_name, pipeline in pipelines.items():
        classifier = pipeline.named_steps["model"]
        feature_names = _get_feature_names(pipeline)
        if feature_names is None:
            continue

        if hasattr(classifier, "coef_"):
            coefs = classifier.coef_.ravel()
        elif hasattr(classifier, "feature_log_prob_"):
            # NaiveBayes için: spam log-olasılığı - ham log-olasılığı = ayırt edici güç
            coefs = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        else:
            continue  # RandomForest ve XGBoost bu görselleştirmeyi desteklemez

        n = min(len(coefs), len(feature_names))
        series = pd.Series(coefs[:n], index=feature_names[:n])
        top_spam = series.nlargest(top_n)
        top_ham  = series.nsmallest(top_n)
        combined = pd.concat([top_spam, top_ham.iloc[::-1]])

        fig, ax = plt.subplots(figsize=(8, 10))
        colors = ["#d73027" if v > 0 else "#4575b4" for v in combined.values]
        ax.barh(combined.index, combined.values, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{model_name} — Top {top_n} Spam / Ham Features")
        ax.set_xlabel("Coefficient (red=spam, blue=ham)")
        plt.tight_layout()
        plt.savefig(results_dir / f"{model_name}_feature_importance.png", dpi=200)
        plt.close()


def plot_roc_curves(roc_data: dict, results_dir: Path) -> None:
    """Tüm modellerin ROC eğrilerini tek grafikte karşılaştırır. Diagonal çizgi = rastgele tahmin."""
    plt.figure(figsize=(7, 5))
    for model_name, (y_bin, scores) in roc_data.items():
        fpr, tpr, _ = roc_curve(y_bin, scores)
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc_score:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(results_dir / "roc_curves.png", dpi=200)
    plt.close()


def plot_pr_curves(pr_data: dict, results_dir: Path) -> None:
    """Precision-Recall eğrilerini çizer. Dengesiz veri setlerinde ROC'dan daha bilgilendirici."""
    plt.figure(figsize=(7, 5))
    for model_name, (y_bin, scores) in pr_data.items():
        precision, recall, _ = precision_recall_curve(y_bin, scores)
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f"{model_name} (AUC={pr_auc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(results_dir / "pr_curves.png", dpi=200)
    plt.close()


def plot_confusion_matrix(matrix_df: pd.DataFrame, model_name: str, results_dir: Path) -> None:
    """
    Confusion matrix ısı haritası:
    - Satırlar: gerçek etiket (actual_ham, actual_spam)
    - Sütunlar: tahmin edilen etiket (pred_ham, pred_spam)
    """
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix_df, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(results_dir / f"{model_name}_confusion_matrix.png", dpi=200)
    plt.close()
