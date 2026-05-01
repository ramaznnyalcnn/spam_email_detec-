# ============================================================
#  evaluation.py — Metrik Hesaplama ve Veri Bölme
#  Görev: Veriyi train/val/test olarak güvenli biçimde ayırır,
#         performans metriklerini hesaplar, leakage raporu üretir.
# ============================================================

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors


# URL, e-posta adresi ve sayıları anonim sembollere çeviren regex'ler.
# Bu sayede "yalnızca rakamlar farklı" iki metin aynı grup olarak ele alınır.
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.I)
_NUMBER_RE = re.compile(r"\b\d+\b")


@dataclass
class DatasetSplits:
    """Train, validasyon ve test bölümlerini bir arada tutar."""
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def create_dataset_splits(
    df: pd.DataFrame,
    random_state: int = 42,
) -> DatasetSplits:
    """
    Veriyi %80 train+val / %20 test olarak ayırır, sonra train'i tekrar
    %80 train / %20 val şeklinde böler.

    StratifiedGroupKFold kullanılır — benzer metinler aynı bölüme düşer,
    bu şekilde test setine eğitimde görülmüş metinler sızmaz (leakage önlemi).
    """
    groups = df["text"].map(_group_signature)
    train_val_idx, test_idx = _first_grouped_split(df, groups, random_state)
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    train_val_groups = train_val_df["text"].map(_group_signature)
    train_idx, val_idx = _second_grouped_split(train_val_df, train_val_groups, random_state)
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    return DatasetSplits(
        train_df=train_df.reset_index(drop=True),
        val_df=val_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
    )


def compute_classification_metrics(
    y_true,
    y_pred,
    scores=None,
) -> dict[str, float]:
    """
    Temel sınıflandırma metriklerini hesaplar.
    pos_label='spam' → metrikler spam sınıfı üzerinden hesaplanır.
    scores verilirse ROC-AUC da hesaplanır.
    """
    y_true_series = pd.Series(y_true)
    y_pred_series = pd.Series(y_pred)

    metrics = {
        "accuracy": round(accuracy_score(y_true_series, y_pred_series), 4),
        "precision": round(
            precision_score(y_true_series, y_pred_series, pos_label="spam", zero_division=0),
            4,
        ),
        "recall": round(
            recall_score(y_true_series, y_pred_series, pos_label="spam", zero_division=0),
            4,
        ),
        "f1_score": round(
            f1_score(y_true_series, y_pred_series, pos_label="spam", zero_division=0),
            4,
        ),
    }

    # ROC-AUC için ham etiketleri 0/1'e çevirmek gerekir
    if scores is not None:
        y_bin = (y_true_series == "spam").astype(int)
        metrics["roc_auc"] = round(roc_auc_score(y_bin, scores), 4)

    return metrics


def save_evaluation_artifacts(results_dir: Path, splits: DatasetSplits) -> tuple[dict, dict]:
    """Split özetini ve leakage raporunu JSON olarak diske kaydeder."""
    results_dir.mkdir(parents=True, exist_ok=True)

    split_summary = build_split_summary(splits)
    leakage_report = build_leakage_report(splits)

    (results_dir / "split_summary.json").write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (results_dir / "leakage_report.json").write_text(
        json.dumps(leakage_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return split_summary, leakage_report


def build_split_summary(splits: DatasetSplits) -> dict:
    """Her bölümdeki satır sayısını, benzersiz grup sayısını ve etiket dağılımını döner."""
    return {
        "train": _summarize_split(splits.train_df),
        "validation": _summarize_split(splits.val_df),
        "test": _summarize_split(splits.test_df),
    }


def build_leakage_report(splits: DatasetSplits) -> dict:
    """
    Train, validation ve test arasındaki tam metin çakışmalarını ve
    yakın benzerlik oranlarını hesaplar.
    Yüksek çakışma → modelin ezberleme riski yüksek demektir.
    """
    train_texts = splits.train_df["text"].tolist()
    val_texts = splits.val_df["text"].tolist()
    test_texts = splits.test_df["text"].tolist()

    return {
        "train_vs_validation": _build_pairwise_report(train_texts, val_texts),
        "train_vs_test": _build_pairwise_report(train_texts, test_texts),
        "validation_vs_test": _build_pairwise_report(val_texts, test_texts),
    }


def _summarize_split(df: pd.DataFrame) -> dict:
    label_counts = df["label"].value_counts().to_dict()
    return {
        "rows": int(len(df)),
        "unique_groups": int(df["text"].map(_group_signature).nunique()),
        "label_counts": {str(key): int(value) for key, value in label_counts.items()},
    }


def _build_pairwise_report(reference_texts: list[str], target_texts: list[str]) -> dict:
    exact_overlap = _exact_overlap_report(reference_texts, target_texts)
    nearest_similarity = _nearest_neighbor_similarity_report(reference_texts, target_texts)
    return {
        "exact_overlap": exact_overlap,
        "nearest_neighbor_similarity": nearest_similarity,
    }


def _exact_overlap_report(reference_texts: list[str], target_texts: list[str]) -> dict:
    """Normalize edilmiş metinlerde birebir aynı olanların sayısını ve oranını verir."""
    normalized_reference = {_normalize_text(text) for text in reference_texts}
    normalized_target = {_normalize_text(text) for text in target_texts}
    overlap = normalized_reference & normalized_target

    denominator = max(len(normalized_target), 1)
    return {
        "overlap_count": int(len(overlap)),
        "overlap_ratio": round(len(overlap) / denominator, 6),
    }


def _nearest_neighbor_similarity_report(
    reference_texts: list[str],
    target_texts: list[str],
    top_k: int = 5,
) -> dict:
    """
    TF-IDF vektörleri üzerinde cosine benzerliğiyle en yakın komşuyu bulur.
    Tam eşleşme olmasa bile içerik açısından çok benzer metinleri tespit eder.
    """
    if not reference_texts or not target_texts:
        return {
            "available": False,
            "reason": "empty_split",
        }

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=20_000,
    )

    try:
        reference_matrix = vectorizer.fit_transform(reference_texts)
        target_matrix = vectorizer.transform(target_texts)
    except ValueError as exc:
        return {
            "available": False,
            "reason": str(exc),
        }

    # Cosine mesafesi = 1 - cosine benzerliği, bu yüzden distances = 0 → mükemmel benzerlik
    neighbors = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    neighbors.fit(reference_matrix)
    distances, indices = neighbors.kneighbors(target_matrix)

    similarities = 1.0 - distances[:, 0]
    summary = {
        "available": True,
        "p50": round(float(np.quantile(similarities, 0.50)), 4),
        "p95": round(float(np.quantile(similarities, 0.95)), 4),
        "max": round(float(np.max(similarities)), 4),
        "count_ge_0_80": int(np.sum(similarities >= 0.80)),
        "count_ge_0_90": int(np.sum(similarities >= 0.90)),
        "count_ge_0_95": int(np.sum(similarities >= 0.95)),
        "top_examples": [],
    }

    # En yüksek benzerliğe sahip top_k örneği raporla
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    for target_idx in top_indices:
        reference_idx = int(indices[target_idx, 0])
        summary["top_examples"].append(
            {
                "similarity": round(float(similarities[target_idx]), 4),
                "target_preview": _preview_text(target_texts[target_idx]),
                "reference_preview": _preview_text(reference_texts[reference_idx]),
            }
        )

    return summary


def _normalize_text(text: str) -> str:
    """Büyük/küçük harf ve fazla boşlukları giderir — tam eşleşme karşılaştırması için."""
    return _WHITESPACE_RE.sub(" ", str(text).strip().lower())


def _preview_text(text: str, limit: int = 140) -> str:
    """Uzun metni 140 karakterle sınırlayarak önizleme döndürür."""
    normalized = _WHITESPACE_RE.sub(" ", str(text).strip())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _group_signature(text: str) -> str:
    """
    Metindeki URL, e-posta ve sayıları anonim sembollere çevirir.
    Bu imza, birbiriyle çok benzer (ama aynı olmayan) metinleri aynı gruba sokar.
    StratifiedGroupKFold bu grupları bölme sırasında birlikte tutar.
    """
    normalized = _normalize_text(text)
    normalized = _URL_RE.sub(" URL ", normalized)
    normalized = _EMAIL_RE.sub(" EMAIL ", normalized)
    normalized = _NUMBER_RE.sub(" NUM ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def _first_grouped_split(df: pd.DataFrame, groups: pd.Series, random_state: int):
    """Veriyi %80 train+val / %20 test olarak böler (n_splits=5 → 1 fold test)."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df["label"], groups))
    return train_idx, test_idx


def _second_grouped_split(df: pd.DataFrame, groups: pd.Series, random_state: int):
    """Train+val'ı %80 train / %20 val olarak böler."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state + 1)
    train_idx, val_idx = next(splitter.split(df, df["label"], groups))
    return train_idx, val_idx
