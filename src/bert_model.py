# ============================================================
#  bert_model.py — DistilBERT Tabanlı Spam Sınıflandırıcı
#  Görev: Transformer mimarisini kullanarak e-postaları bağlamsal
#         olarak analiz eder. Klasik TF-IDF modellerinden daha
#         derin anlam çıkarımı yapar.
#
#  Model: distilbert-base-uncased
#  — BERT'in %40 daha küçük, %60 daha hızlı hafifletilmiş versiyonu.
#    Doğruluk kaybı minimal (~%3), eğitim süresi çok kısa.
# ============================================================

from __future__ import annotations

from pathlib import Path

import numpy as np

# Transformer kütüphaneleri kurulu değilse sessizce devam et;
# BERT gerektiren işlevler çağrıldığında hata mesajı gösterilir.
try:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )
    BERT_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    torch = None
    Dataset = object
    AutoModelForSequenceClassification = None
    AutoTokenizer = None
    DataCollatorWithPadding = None
    Trainer = None
    TrainingArguments = None
    BERT_IMPORT_ERROR = exc

# Sabitler
BERT_MODEL_NAME = "distilbert-base-uncased"
LABEL2ID = {"ham": 0, "spam": 1}   # Model çıkışı → etiket dönüşümü
ID2LABEL = {0: "ham", 1: "spam"}
DEFAULT_MAX_LEN = 128               # Token dizisi bu uzunlukta kesilir/pad edilir
DEFAULT_DEVICE = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
CPU_PREDICT_BATCH_SIZE = 32
CUDA_PREDICT_BATCH_SIZE = 16       # GPU bellekte taşmayı önlemek için CPU'dan küçük tutulur


def require_bert_dependencies() -> None:
    """Transformer paketi kurulmamışsa anlamlı hata mesajı fırlatır."""
    if BERT_IMPORT_ERROR is None:
        return

    raise RuntimeError(
        "BERT icin gerekli paketler eksik. "
        "Once `pip install -r requirements.txt` komutunu calistir; GPU kullanacaksan "
        "README icindeki torch notlarini izle."
    ) from BERT_IMPORT_ERROR


def resolve_device(device: str = "auto") -> str:
    """'auto' seçilirse CUDA varsa GPU'ya, yoksa CPU'ya yönlendirir."""
    require_bert_dependencies()

    if device == "auto":
        return DEFAULT_DEVICE
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA istendi ama bu ortamda kullanilabilir degil.")
    return device


def check_environment() -> dict:
    """GPU ve transformer bağımlılıklarının durumunu döndürür (ortam kontrolü)."""
    if BERT_IMPORT_ERROR is not None:
        return {
            "deps_ok": False,
            "device": "unavailable",
            "missing_dependency": str(BERT_IMPORT_ERROR),
        }

    return {
        "deps_ok": True,
        "cuda_available": torch.cuda.is_available(),
        "device": DEFAULT_DEVICE,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "torch_version": torch.__version__,
    }


class SpamDataset(Dataset):
    """
    HuggingFace Trainer için PyTorch Dataset sarmalayıcısı.
    Metinleri tokenizer ile kodlar ve etiketleri sayısal ID'ye çevirir.
    """
    def __init__(self, texts: list[str], labels: list[str], tokenizer, max_length: int):
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = [LABEL2ID[l] for l in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(value[idx], dtype=torch.long) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _compute_metrics(eval_pred):
    """Trainer'ın her epoch sonunda çağırdığı metrik fonksiyonu (accuracy + F1)."""
    from sklearn.metrics import accuracy_score, f1_score
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": round(accuracy_score(labels, preds), 4),
        "f1": round(f1_score(labels, preds), 4),
    }


def train_bert(
    train_texts: list[str],
    train_labels: list[str],
    eval_texts: list[str],
    eval_labels: list[str],
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 16,
    device: str = "auto",
    max_length: int = DEFAULT_MAX_LEN,
    learning_rate: float = 5e-5,
    gradient_accumulation_steps: int = 4,
    weight_decay: float = 0.0,
    warmup_ratio: float = 0.0,
) -> None:
    """
    DistilBERT modelini ince-ayar (fine-tune) yapar.

    Önemli eğitim seçimleri:
    - gradient_checkpointing: GPU bellekten kazanç sağlar, hız düşer
    - bf16/fp16: yarı duyarlıklı eğitim — GPU'da bellek ve hız avantajı
    - cosine lr_scheduler: öğrenme hızını kademeli azaltır, daha iyi yakınsama
    - load_best_model_at_end: en iyi validation F1 checkpoint'i saklar
    """
    active_device = resolve_device(device)
    use_bf16 = active_device == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = active_device == "cuda" and not use_bf16

    print(f"Device: {active_device}")
    print(f"Eğitim: {len(train_texts)} | Eval: {len(eval_texts)}")
    print(
        "Ayarlar:",
        {
            "max_length": max_length,
            "batch_size": batch_size,
            "grad_accum": gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "bf16": use_bf16,
            "fp16": use_fp16,
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(active_device)
    if active_device == "cuda":
        model.gradient_checkpointing_enable()

    train_dataset = SpamDataset(train_texts, train_labels, tokenizer, max_length=max_length)
    eval_dataset = SpamDataset(eval_texts, eval_labels, tokenizer, max_length=max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8 if active_device == "cuda" else None)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(batch_size * 2, 8),
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=active_device == "cuda",
        dataloader_pin_memory=active_device == "cuda",
        dataloader_num_workers=2,
        save_total_limit=2,    # Diskde en fazla 2 checkpoint sakla
        seed=42,
        use_cpu=active_device == "cpu",
        logging_steps=100,
        report_to="none",      # WandB vb. loglama servisleri kapalı
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))
    print(f"Model kaydedildi: {output_dir / 'best'}")


def predict_bert(texts: list[str], model_dir: Path) -> list[str]:
    """Yalnızca etiket listesi döndüren basit tahmin fonksiyonu."""
    predictions, _ = predict_bert_with_scores(texts, model_dir)
    return predictions


def _run_prediction(
    texts: list[str],
    model_dir: Path,
    active_device: str,
    max_length: int,
) -> tuple[list[str], list[float]]:
    """
    Modeli yükler ve metinleri batch'ler halinde işler.
    torch.no_grad() ile gradient hesabını kapatır → bellek ve hız avantajı.
    """
    require_bert_dependencies()

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(active_device)
    model.eval()

    all_predictions: list[str] = []
    all_probabilities: list[float] = []
    batch_size = CUDA_PREDICT_BATCH_SIZE if active_device == "cuda" else CPU_PREDICT_BATCH_SIZE

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        encodings = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(active_device)

        with torch.no_grad():
            logits = model(**encodings).logits

        # Softmax → olasılık; argmax → en yüksek olasılıklı sınıf
        probabilities = torch.softmax(logits, dim=-1)[:, LABEL2ID["spam"]].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

        all_predictions.extend(ID2LABEL[p] for p in preds)
        all_probabilities.extend(probabilities.tolist())

    return all_predictions, all_probabilities


def predict_bert_with_scores(
    texts: list[str],
    model_dir: Path,
    device: str = "auto",
    max_length: int = DEFAULT_MAX_LEN,
) -> tuple[list[str], list[float]]:
    """
    Tahmin yapar ve spam olasılık skorlarını birlikte döndürür.
    GPU bellek taşması durumunda otomatik olarak CPU'ya geçer.
    """
    active_device = resolve_device(device)

    try:
        return _run_prediction(texts, model_dir, active_device, max_length)
    except RuntimeError as exc:
        oom = "out of memory" in str(exc).lower()
        if active_device == "cuda" and oom:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("CUDA belleği yetmedi, CPU ile tekrar deneniyor...")
            return _run_prediction(texts, model_dir, "cpu", max_length)
        raise


if __name__ == "__main__":
    # Ortam kontrolü: python src/bert_model.py çalıştırarak GPU/bağımlılık durumunu görebilirsin
    env = check_environment()
    print("=== BERT Ortam Kontrolü ===")
    for k, v in env.items():
        print(f"  {k}: {v}")
