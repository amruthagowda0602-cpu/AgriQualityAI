
import csv
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent / "four_class_dataset"

with open(base / "labels.csv", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

for split in ["train", "val", "test"]:
    csv_names = [
        row["filename"] for row in rows
        if row["split"] == split
    ]

    image_files = [
        p.name for p in (base / split).rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    missing = set(csv_names) - set(image_files)
    extra = set(image_files) - set(csv_names)

    print("\n", split.upper())
    print("CSV entries:", len(csv_names))
    print("Actual images:", len(image_files))
    print("Missing images:", len(missing))
    print("Extra images:", len(extra))
    print("Duplicate CSV filenames:", len(csv_names) - len(set(csv_names)))

print("\nCheck completed.")
