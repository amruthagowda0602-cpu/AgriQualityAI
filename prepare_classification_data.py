
import csv
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "four_class_dataset"
OUTPUT_DIR = BASE_DIR / "onion_classification"

CLASS_MAPPING = {
    "normal": "HEALTHY",
    "molded": "DAMAGED",
    "rotten": "ROTTEN",
    "sprouted": "SPROUTED"
}

for split in ["train", "valid", "test"]:
    for class_name in CLASS_MAPPING.values():
        folder = OUTPUT_DIR / split / class_name
        folder.mkdir(parents=True, exist_ok=True)

with open(DATASET_DIR / "labels.csv", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

copied = 0
skipped = 0

for split in ["train", "valid", "test"]:
    image_lookup = {}

    for image in (DATASET_DIR / split).rglob("*"):
        if image.is_file() and image.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            image_lookup[image.name] = image

    for row in rows:
        if row["split"].lower() != split:
            continue

        filename = row["filename"]
        original_class = row["class"].lower()

        if original_class not in CLASS_MAPPING:
            skipped += 1
            continue

        source = image_lookup.get(filename)

        if source is None:
            skipped += 1
            continue

        destination_class = CLASS_MAPPING[original_class]
        destination = OUTPUT_DIR / split / destination_class / filename

        shutil.copy2(source, destination)
        copied += 1

print("Dataset preparation completed!")
print("Images copied:", copied)
print("Images skipped:", skipped)

for split in ["train", "valid", "test"]:
    print("\n", split.upper())

    for class_name in CLASS_MAPPING.values():
        folder = OUTPUT_DIR / split / class_name
        count = len(list(folder.glob("*")))
        print(class_name, ":", count)
valid_folder = OUTPUT_DIR / "valid"
val_folder = OUTPUT_DIR / "val"

if valid_folder.exists() and not val_folder.exists():
    valid_folder.rename(val_folder)

print("Validation folder renamed to val!")