from pathlib import Path
import shutil

source = Path("VegQual_dataset/VegQual/VegMining")
target = Path("onion_only_dataset")

classes = {"4": 0, "10": 1}
names = ["DEFECTED_ONION", "FRESH_ONION"]
extensions = [".jpg", ".jpeg", ".png", ".webp"]

total = 0

for split in ["train", "valid", "test"]:
    image_dir = source / split / "images"
    label_dir = source / split / "labels"

    out_images = target / split / "images"
    out_labels = target / split / "labels"

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    for label_file in label_dir.glob("*.txt"):
        selected = []

        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and parts[0] in classes:
                parts[0] = str(classes[parts[0]])
                selected.append(" ".join(parts))

        if not selected:
            continue

        image_file = next(
            (image_dir / (label_file.stem + ext)
             for ext in extensions
             if (image_dir / (label_file.stem + ext)).exists()),
            None
        )

        if image_file is None:
            continue

        shutil.copy2(image_file, out_images / image_file.name)
        (out_labels / (image_file.stem + ".txt")).write_text(
            "\n".join(selected) + "\n"
        )
        total += 1

yaml_text = """path: ../onion_only_dataset
train: train/images
val: valid/images
test: test/images

nc: 2
names: ['DEFECTED_ONION', 'FRESH_ONION']
"""

(target / "data.yaml").write_text(yaml_text)

print("PREPARATION COMPLETE")
print("Images copied:", total)
for split in ["train", "valid", "test"]:
    print(split, "images:", len(list((target / split / "images").glob("*"))))
