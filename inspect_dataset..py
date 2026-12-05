
import csv
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent / "four_class_dataset"

with open(base / "labels.csv", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    rows = list(reader)
    print("CSV COLUMNS:", reader.fieldnames)
    print("\nFIRST 5 ROWS:")
    for row in rows[:5]:
        print(row)

print("\nCLASS COUNTS:")
if "class" in rows[0]:
    print(Counter(row["class"] for row in rows))

print("\nIMAGE COUNTS:")
for split in ["train", "valid", "test"]:
    images = list((base / split).rglob("*.jpg"))
    print(split, ":", len(images), "images")
    print("Examples:", [image.name for image in images[:3]])
