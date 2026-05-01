"""
Ling-Spam veri setini indirir ve data/raw/lingspam.csv olarak kaydeder.
3. bagimsiz test seti olarak kullanilir (egitimde hic gorunmez).

Kullanim:
    python3 prepare_lingspam_csv.py
"""
from __future__ import annotations

import csv
import subprocess
import tarfile
from pathlib import Path

URL = "http://www.aueb.gr/users/ion/data/lingspam_public.tar.gz"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  Zaten mevcut: {dest.name}")
        return
    print(f"  Indiriliyor: {dest.name}")
    subprocess.run(["curl", "-L", "--insecure", "-o", str(dest), url], check=True)


def collect_rows(extract_root: Path) -> list[dict[str, str]]:
    # bare/ klasorunu kullan (ham islenmemis metin)
    # Yapi: lingspam_public/bare/part1..10/spmsgXXX.txt (spam) veya msgXXX.txt (ham)
    rows: list[dict[str, str]] = []
    bare_root = extract_root / "lingspam_public" / "bare"

    if not bare_root.exists():
        # Alternatif yapi dene
        for candidate in extract_root.rglob("part1"):
            bare_root = candidate.parent
            break

    for part_dir in sorted(bare_root.iterdir()):
        if not part_dir.is_dir():
            continue
        for file_path in sorted(part_dir.iterdir()):
            if not file_path.is_file() or file_path.suffix != ".txt":
                continue
            text = file_path.read_text(encoding="latin-1", errors="ignore").strip()
            if not text:
                continue
            # spmsg -> spam, msg -> ham
            label = "spam" if file_path.name.startswith("spmsg") else "ham"
            rows.append({"label": label, "text": text})
    return rows


def write_csv(rows: list[dict[str, str]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "text"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    cache_dir = project_root / "data" / "lingspam_raw"
    cache_dir.mkdir(parents=True, exist_ok=True)

    archive = cache_dir / "lingspam_public.tar.gz"
    download(URL, archive)

    print("  Cikartiliyor...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(cache_dir)

    rows = collect_rows(cache_dir)
    if not rows:
        raise SystemExit("Email bulunamadi. Arsiv yapisi beklenenden farkli olabilir.")

    spam_n = sum(1 for r in rows if r["label"] == "spam")
    ham_n  = sum(1 for r in rows if r["label"] == "ham")
    print(f"Toplam: {len(rows)} email  (spam={spam_n}, ham={ham_n})")

    out = project_root / "data" / "raw" / "lingspam.csv"
    write_csv(rows, out)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
