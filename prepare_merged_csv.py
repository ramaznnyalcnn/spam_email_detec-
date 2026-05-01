"""
Enron + SpamAssassin veri setlerini birlestirip temizler.
Cikti: data/raw/merged.csv

Kullanim:
    python3 prepare_merged_csv.py
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from src.data_utils import load_dataset


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", " EMAIL ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    enron_path = project_root / "data" / "raw" / "spam.csv"
    sa_path    = project_root / "data" / "raw" / "spamassassin.csv"

    if not enron_path.exists():
        raise SystemExit(f"Bulunamadi: {enron_path}")
    if not sa_path.exists():
        raise SystemExit(f"Bulunamadi: {sa_path}\nOnce: python3 prepare_spamassassin_csv.py")

    print("Enron yukleniyor...")
    enron_df = load_dataset(enron_path)
    enron_df["source"] = "enron"
    print(f"  {len(enron_df)} email (spam={( enron_df.label=='spam').sum()}, ham={(enron_df.label=='ham').sum()})")

    print("SpamAssassin yukleniyor...")
    sa_df = load_dataset(sa_path)
    sa_df["source"] = "spamassassin"
    print(f"  {len(sa_df)} email (spam={(sa_df.label=='spam').sum()}, ham={(sa_df.label=='ham').sum()})")

    merged = pd.concat([enron_df, sa_df], ignore_index=True)
    before = len(merged)

    # Normalize edilmis metne gore deduplicate
    merged["_norm"] = merged["text"].apply(normalize_text)
    merged = merged.drop_duplicates(subset=["_norm"]).drop(columns=["_norm"])
    merged = merged[merged["text"].str.len() >= 20].reset_index(drop=True)

    after = len(merged)
    print(f"\nBirlestirme: {before} -> {after} email ({before - after} duplikat kaldirildi)")

    spam_n = (merged.label == "spam").sum()
    ham_n  = (merged.label == "ham").sum()
    enron_n = (merged.source == "enron").sum()
    sa_n    = (merged.source == "spamassassin").sum()
    print(f"Spam: {spam_n}  Ham: {ham_n}")
    print(f"Enron: {enron_n}  SpamAssassin: {sa_n}")

    out_path = project_root / "data" / "raw" / "merged.csv"
    merged[["label", "text"]].to_csv(out_path, index=False)
    print(f"\nKaydedildi: {out_path}")


if __name__ == "__main__":
    main()
