
from pathlib import Path
from collections import Counter

DATASET = Path(r"C:\Users\geeth\PycharmProjects\AgriQualityAI\onion_only_dataset")

for split in ["train", "valid", "test"]:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = list(image_dir.glob("*"))
    images = [p for p in images if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]

    labels = list(label_dir.glob("*.txt"))

    missing = []
    invalid = []
    class_counts = Counter()
    total_boxes = 0

    for image in images:
        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            missing.append(image.name)
            continue

        for line_number, line in enumerate(label.read_text().splitlines(), 1):
            parts = line.split()

            if len(parts) != 5:
                invalid.append(f"{label.name}: line {line_number}")
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if class_id not in [0, 1]:
                    invalid.append(f"{label.name}: invalid class")
                    continue

                if not all(0 <= value <= 1 for value in [x, y, w, h]):
                    invalid.append(f"{label.name}: invalid coordinates")
                    continue

                if w <= 0 or h <= 0 or x - w / 2 < 0 or y - h / 2 < 0 or x + w / 2 > 1 or y + h / 2 > 1:
                    invalid.append(f"{label.name}: invalid box")
                    continue

                class_counts[class_id] += 1
                total_boxes += 1

            except ValueError:
                invalid.append(f"{label.name}: invalid values")

    print(f"\n--- {split.upper()} ---")
    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Total onion boxes:", total_boxes)
    print("Defected onions:", class_counts[0])
    print("Fresh onions:", class_counts[1])
    print("Images without labels:", len(missing))
    print("Invalid labels:", len(invalid))

    if missing:
        print("Missing examples:", missing[:5])

    if invalid:
        print("Invalid examples:", invalid[:5])
