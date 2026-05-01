"""
Enron veri setini yarisina indirir (spam/ham orani korunur).
Cikti: data/raw/enron_half.csv

Kullanim:
    python3 prepare_enron_half_csv.py
"""
from __future__ import annotations

from pathlib import Path
from src.data_utils import load_dataset


def main() -> None:
    project_root = Path(__file__).resolve().parent
    src = project_root / "data" / "raw" / "spam_enron_backup.csv"
    if not src.exists():
        src = project_root / "data" / "raw" / "spam.csv"
    if not src.exists():
        raise SystemExit(f"Enron CSV bulunamadi: {src}")

    df = load_dataset(src)
    spam_n, ham_n = (df["label"] == "spam").sum(), (df["label"] == "ham").sum()
    print(f"Tam Enron: {len(df)} email  (spam={spam_n}, ham={ham_n})")

    half = (
        df.groupby("label", group_keys=False)
          .apply(lambda g: g.sample(frac=0.5, random_state=42))
          .reset_index(drop=True)
    )
    s2, h2 = (half["label"] == "spam").sum(), (half["label"] == "ham").sum()
    print(f"Yarisi:    {len(half)} email  (spam={s2}, ham={h2})")

    out = project_root / "data" / "raw" / "enron_half.csv"
    half.to_csv(out, index=False)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
