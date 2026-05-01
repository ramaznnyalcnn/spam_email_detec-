from __future__ import annotations

import csv
import sys
from pathlib import Path


def read_email_text(file_path: Path) -> str:
    return file_path.read_text(encoding="latin-1", errors="ignore").strip()


def collect_rows(split_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for label in ("ham", "spam"):
        label_dir = split_root / label
        if not label_dir.exists():
            continue

        for file_path in sorted(label_dir.rglob("*")):
            if file_path.is_file():
                text = read_email_text(file_path)
                if text:
                    rows.append({"label": label, "text": text})

    return rows


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["label", "text"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python3 prepare_enron_csv.py /path/to/extracted/enron_split\n"
            "Example: python3 prepare_enron_csv.py /path/to/enron1"
        )

    split_root = Path(sys.argv[1]).expanduser().resolve()
    if not split_root.exists():
        raise SystemExit(f"Input folder not found: {split_root}")

    rows = collect_rows(split_root)
    if not rows:
        raise SystemExit(
            "No email files found. Expected a folder containing 'ham/' and 'spam/' subfolders."
        )

    project_root = Path(__file__).resolve().parent
    output_path = project_root / "data" / "raw" / "spam.csv"
    write_csv(rows, output_path)

    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
