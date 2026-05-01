# ============================================================
#  data_utils.py — Veri Yükleme ve Ön İşleme
#  Görev: Ham CSV dosyasını okuyup modele hazır DataFrame'e dönüştürür.
#  Tüm veri setleri bu modülden geçer: Enron, SpamAssassin, LingSpam...
# ============================================================

from pathlib import Path

import pandas as pd


# Farklı veri setlerinde etiket sütunları farklı isimlendirilmiş olabilir.
# Bu sözlük, hepsini standart "spam" / "ham" formatına çevirir.
LABEL_ALIASES = {
    "spam": "spam",
    "ham": "ham",
    "not spam": "ham",
    "non-spam": "ham",
    "nonspam": "ham",
    "legitimate": "ham",
}


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """CSV dosyasını okur, sütun adlarını normalize eder ve temizler."""
    df = pd.read_csv(csv_path)
    df = normalize_columns(df)
    df = clean_dataset(df)
    return df


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Farklı veri setlerindeki sütun adı farklılıklarını giderir.
    Örnek: 'Spam/Ham' → 'label', 'body' → 'text', 'Subject'+'Message' → birleşik 'text'
    """
    rename_map = {}

    # Sütun adını küçük harf + boşluksuz hale getirerek eşleştir
    for column in df.columns:
        normalized = column.strip().lower()
        if normalized in {"label", "labels", "category", "class", "target"}:
            rename_map[column] = "label"
        elif normalized in {"spam/ham", "spam_ham", "spamham"}:
            rename_map[column] = "label"
        elif normalized in {"text", "email", "body", "content"}:
            rename_map[column] = "text"
        elif normalized == "message":
            rename_map[column] = "message"
        elif normalized == "subject":
            rename_map[column] = "subject"

    df = df.rename(columns=rename_map)

    # Etiket sütunu bulunamazsa devam edemeyiz
    if "label" not in df.columns:
        raise ValueError(
            "CSV must contain label information. "
            "Supported aliases include: label, class, category, target, Spam/Ham."
        )

    # Konu + Mesaj varsa birleştir; yalnızca biri varsa onu kullan
    if "subject" in df.columns and "message" in df.columns:
        df["text"] = build_email_text(df["subject"], df["message"])
    elif "text" in df.columns and "subject" in df.columns:
        df["text"] = build_email_text(df["subject"], df["text"])
    elif "text" not in df.columns:
        if "message" in df.columns:
            df["text"] = df["message"].fillna("").astype(str).str.strip()
        elif "subject" in df.columns:
            df["text"] = df["subject"].fillna("").astype(str).str.strip()
        else:
            raise ValueError(
                "CSV must contain text information. "
                "Supported aliases include: text, message, email, body, content, or Subject + Message."
            )
    elif "subject" in df.columns and "text" in df.columns:
        df["text"] = build_email_text(df["subject"], df["text"])

    # Yalnızca label ve text sütunlarını döndür — temiz ve standart
    return df[["label", "text"]].copy()


def build_email_text(subject_series: pd.Series, message_series: pd.Series) -> pd.Series:
    """Konu ve mesaj gövdesini 'Konu\nMesaj' formatında birleştirir."""
    subject = subject_series.fillna("").astype(str).str.strip()
    message = message_series.fillna("").astype(str).str.strip()
    combined = (subject + "\n" + message).str.strip()
    return combined


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Veri setini temizler:
    - Etiketleri standartlaştırır (LABEL_ALIASES üzerinden)
    - Bilinmeyen etiketleri ve boş metinleri atar
    - Tekrar eden metinleri kaldırır (veri sızıntısını önlemek için önemli!)
    """
    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda value: LABEL_ALIASES.get(value, value))
    )
    df["text"] = df["text"].astype(str).str.strip()

    # Yalnızca geçerli etiketleri tut
    df = df[df["label"].isin({"spam", "ham"})]
    # Boş metin içeren satırları çıkar
    df = df[df["text"] != ""]
    # Aynı metni birden fazla kez görmemek için tekrarları sil
    df = df.drop_duplicates(subset=["text"])
    return df.reset_index(drop=True)
