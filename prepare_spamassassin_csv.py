"""
SpamAssassin Public Corpus'u otomatik indirir ve data/raw/spamassassin.csv olarak kaydeder.

Kullanim:
    python3 prepare_spamassassin_csv.py
    python3 prepare_spamassassin_csv.py --hard-ham   # hard_ham klasorunu de dahil et
    python3 prepare_spamassassin_csv.py --dir /path/to/already/extracted
"""
from __future__ import annotations

import argparse
import csv
import email
import email.policy
import tarfile
import urllib.request
from pathlib import Path

CORPUS_FILES = {
    "easy_ham": "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
    "spam":     "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",
    "spam_2":   "https://spamassassin.apache.org/old/publiccorpus/20030228_spam_2.tar.bz2",
    "hard_ham": "https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2",
}

FOLDER_LABELS: dict[str, str] = {
    "easy_ham": "ham",
    "hard_ham": "ham",
    "spam":     "spam",
    "spam_2":   "spam",
}


def download_and_extract(url: str, dest_dir: Path) -> None:
    archive_name = url.split("/")[-1]
    archive_path = dest_dir / archive_name
    if not archive_path.exists():
        print(f"  Indiriliyor: {archive_name}")
        urllib.request.urlretrieve(url, archive_path)
    else:
        print(f"  Zaten mevcut: {archive_name}")
    print(f"  Cikartiliyor: {archive_name}")
    with tarfile.open(archive_path, "r:bz2") as tar:
        tar.extractall(dest_dir)


def parse_email_text(raw: bytes) -> str:
    try:
        msg = email.message_from_bytes(raw, policy=email.policy.compat32)
        subject = msg.get("Subject", "") or ""
        body_parts: list[str] = []
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        body_parts.append(payload.decode("latin-1", errors="ignore"))
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                body_parts.append(payload.decode("latin-1", errors="ignore"))
        body = "\n".join(body_parts).strip()
        text = (subject.strip() + "\n" + body).strip()
        return text
    except Exception:
        return raw.decode("latin-1", errors="ignore").strip()


def collect_from_folder(folder: Path, label: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for file_path in sorted(folder.rglob("*")):
        if not file_path.is_file():
            continue
        # SpamAssassin klasorlerinde cmds dosyasi bulunur, atla
        if file_path.name == "cmds":
            continue
        raw = file_path.read_bytes()
        text = parse_email_text(raw)
        if text:
            rows.append({"label": label, "text": text})
    return rows


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "text"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Onceden cikarilan SpamAssassin klasoru (belirtilmezse otomatik indirilir)",
    )
    parser.add_argument(
        "--hard-ham",
        action="store_true",
        help="hard_ham klasorunu ham orneklerine dahil et",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    cache_dir = project_root / "data" / "spamassassin_raw"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.dir:
        extract_root = Path(args.dir).expanduser().resolve()
    else:
        folders_to_fetch = ["easy_ham", "spam", "spam_2"]
        if args.hard_ham:
            folders_to_fetch.append("hard_ham")
        for key in folders_to_fetch:
            print(f"\n[{key}]")
            download_and_extract(CORPUS_FILES[key], cache_dir)
        extract_root = cache_dir

    active_folders: dict[str, str] = {
        "easy_ham": "ham",
        "spam":     "spam",
        "spam_2":   "spam",
    }
    if args.hard_ham:
        active_folders["hard_ham"] = "ham"

    all_rows: list[dict[str, str]] = []
    for folder_name, label in active_folders.items():
        folder_path = extract_root / folder_name
        if not folder_path.exists():
            print(f"Klasor bulunamadi, atlaniyor: {folder_path}")
            continue
        rows = collect_from_folder(folder_path, label)
        print(f"{folder_name}: {len(rows)} email ({label})")
        all_rows.extend(rows)

    if not all_rows:
        raise SystemExit("Hicbir email bulunamadi.")

    spam_count = sum(1 for r in all_rows if r["label"] == "spam")
    ham_count = sum(1 for r in all_rows if r["label"] == "ham")
    print(f"\nToplam: {len(all_rows)} email  (spam={spam_count}, ham={ham_count})")

    output_path = project_root / "data" / "raw" / "spamassassin.csv"
    write_csv(all_rows, output_path)
    print(f"Kaydedildi: {output_path}")


if __name__ == "__main__":
    main()
