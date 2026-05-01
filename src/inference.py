# ============================================================
#  inference.py — Model Yükleme ve Tek Metin Tahmini
#  Görev: Streamlit arayüzü için kayıtlı modelleri listeler,
#         verilen e-posta metnini seçili modelle analiz eder
#         ve hangi spam sinyallerinin tetiklendiğini açıklar.
# ============================================================

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import joblib

from src.bert_model import DEFAULT_MAX_LEN, predict_bert_with_scores
from src.modeling import SpamFeatureExtractor


@dataclass(frozen=True)
class ModelDescriptor:
    """Bir modelin konumunu ve tipini tanımlayan değişmez veri sınıfı."""
    key: str       # Benzersiz tanımlayıcı: 'classical:LinearSVC' veya 'bert:bert'
    name: str      # Arayüzde gösterilecek ad
    kind: str      # 'classical' veya 'bert'
    path: Path     # Dosya yolu (.joblib veya 'best' klasörü)


@dataclass(frozen=True)
class PredictionResult:
    """Bir tahmin işleminin tüm çıktılarını bir arada tutan değişmez veri sınıfı."""
    model_name: str
    model_kind: str
    label: str              # 'spam' veya 'ham'
    spam_probability: float # [0.0, 1.0] aralığında spam olasılığı
    confidence: float       # max(spam_prob, 1 - spam_prob) — kararın kesinliği
    raw_score: float | None # Modelin ham skoru (logit veya olasılık)


# SpamFeatureExtractor'ın ürettiği 19 özelliğin isimleri (sıra önemli!)
_SIGNAL_NAMES = [
    "upper_ratio",
    "digit_ratio",
    "punct_density",
    "exclaim",
    "question",
    "url_count",
    "email_count",
    "money_count",
    "html_ratio",
    "allcaps_count",
    "unsub_flag",
    "urgent_count",
    "unique_ratio",
    "avg_word_len",
    "text_len_norm",
    "free_count",
    "click_count",
    "win_count",
    "offer_count",
]


def list_available_models(models_dir: Path) -> list[ModelDescriptor]:
    """
    models/ klasöründeki tüm kullanılabilir modelleri bulur ve döndürür.
    - *.joblib dosyaları → klasik ML modelleri
    - **/best/config.json → eğitilmiş BERT modelleri
    """
    models: list[ModelDescriptor] = []

    # Klasik modeller: joblib ile kaydedilmiş sklearn Pipeline'ları
    for model_path in sorted(models_dir.glob("*.joblib")):
        models.append(
            ModelDescriptor(
                key=f"classical:{model_path.stem}",
                name=model_path.stem,
                kind="classical",
                path=model_path,
            )
        )

    # BERT modelleri: HuggingFace formatında 'best/' klasörü
    seen_paths = set()
    for best_dir in sorted(models_dir.glob("**/best")):
        if not best_dir.is_dir() or not (best_dir / "config.json").exists():
            continue
        resolved = best_dir.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)

        parent_name = best_dir.parent.name
        display_name = "BERT" if parent_name == "bert" else f"BERT ({parent_name})"
        models.append(
            ModelDescriptor(
                key=f"bert:{parent_name}",
                name=display_name,
                kind="bert",
                path=best_dir,
            )
        )

    return models


def predict_text(
    text: str,
    descriptor: ModelDescriptor,
    device: str = "auto",
    max_length: int = DEFAULT_MAX_LEN,
) -> PredictionResult:
    """Model tipine göre doğru tahmin fonksiyonunu seçer ve çalıştırır."""
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Analiz icin bos olmayan bir e-posta metni gerekli.")

    if descriptor.kind == "classical":
        return _predict_with_classical(cleaned_text, descriptor)
    if descriptor.kind == "bert":
        return _predict_with_bert(cleaned_text, descriptor, device=device, max_length=max_length)

    raise ValueError(f"Bilinmeyen model tipi: {descriptor.kind}")


def extract_text_signals(text: str) -> dict[str, float]:
    """
    Metnin 19 davranışsal sinyalini hesaplar.
    Arayüzde 'Tetiklenen Sinyaller' bölümünde gösterilir.
    """
    values = SpamFeatureExtractor().transform([text]).tolist()[0]
    return {
        name: round(float(value), 4)
        for name, value in zip(_SIGNAL_NAMES, values, strict=True)
    }


def summarize_spam_indicators(signals: dict[str, float]) -> list[str]:
    """
    Sinyal değerlerine bakarak insan tarafından okunabilir açıklamalar üretir.
    Arayüzdeki 'pill' bileşenlerinde gösterilir.
    """
    notes: list[str] = []

    if signals["url_count"] > 0:
        notes.append(f"{int(signals['url_count'])} URL bulundu")
    if signals["money_count"] > 0:
        notes.append(f"{int(signals['money_count'])} para ifadesi bulundu")
    if signals["urgent_count"] > 0:
        notes.append(f"{int(signals['urgent_count'])} aciliyet ifadesi bulundu")
    if signals["unsub_flag"] > 0:
        notes.append("unsubscribe/opt-out ifadesi bulundu")
    if signals["allcaps_count"] > 0:
        notes.append(f"{int(signals['allcaps_count'])} tumu buyuk kelime bulundu")
    if signals["free_count"] > 0 or signals["win_count"] > 0 or signals["offer_count"] > 0:
        notes.append("promosyon diline benzer anahtar kelimeler bulundu")
    if signals["upper_ratio"] >= 0.2:
        notes.append("buyuk harf orani yuksek")

    if not notes:
        notes.append("bariz spam sinyali tespit edilmedi")

    return notes


def _predict_with_classical(text: str, descriptor: ModelDescriptor) -> PredictionResult:
    """
    sklearn Pipeline'ını yükler ve tahmin yapar.
    predict_proba desteği varsa olasılık, yoksa decision_function → sigmoid kullanılır.
    """
    pipeline = joblib.load(descriptor.path)
    label = str(pipeline.predict([text])[0])

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba([text])[0]
        classes = list(pipeline[-1].classes_)
        spam_probability = float(probabilities[classes.index("spam")])
        raw_score = spam_probability
    elif hasattr(pipeline, "decision_function"):
        raw_score = float(pipeline.decision_function([text])[0])
        # LinearSVC olasılık üretmez; ham skoru [0,1] aralığına çevirmek için sigmoid
        spam_probability = _sigmoid(raw_score)
    else:
        raw_score = None
        spam_probability = 1.0 if label == "spam" else 0.0

    confidence = max(spam_probability, 1.0 - spam_probability)

    return PredictionResult(
        model_name=descriptor.name,
        model_kind=descriptor.kind,
        label=label,
        spam_probability=round(spam_probability, 4),
        confidence=round(confidence, 4),
        raw_score=None if raw_score is None else round(raw_score, 4),
    )


def _predict_with_bert(
    text: str,
    descriptor: ModelDescriptor,
    device: str,
    max_length: int,
) -> PredictionResult:
    """HuggingFace BERT modelini yükler ve softmax olasılığı döndürür."""
    predictions, probabilities = predict_bert_with_scores(
        [text],
        descriptor.path,
        device=device,
        max_length=max_length,
    )
    spam_probability = float(probabilities[0])
    label = str(predictions[0])
    confidence = max(spam_probability, 1.0 - spam_probability)

    return PredictionResult(
        model_name=descriptor.name,
        model_kind=descriptor.kind,
        label=label,
        spam_probability=round(spam_probability, 4),
        confidence=round(confidence, 4),
        raw_score=round(spam_probability, 4),
    )


def _sigmoid(value: float) -> float:
    """
    Sayısal stabiliteli sigmoid: e^x / (1 + e^x) yerine iki kola ayrılmış formül.
    Büyük pozitif/negatif değerlerde taşmayı önler.
    """
    if value >= 0:
        exp_value = math.exp(-value)
        return 1.0 / (1.0 + exp_value)
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)
