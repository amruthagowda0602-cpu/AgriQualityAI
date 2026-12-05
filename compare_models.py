
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "onion_classification" / "test"

models = {
    "ORIGINAL": YOLO(str(
        BASE_DIR / "classification_runs" / "onion_four_class" / "weights" / "best.pt"
    )),
    "NEW": YOLO(str(
        BASE_DIR / "classification_runs" / "onion_four_class_realworld_v2" / "weights" / "best.pt"
    ))
}

classes = ["HEALTHY", "DAMAGED", "ROTTEN", "SPROUTED"]
extensions = {".jpg", ".jpeg", ".png"}

for model_name, model in models.items():
    print("\n==========", model_name, "==========")

    total_correct = 0
    total_images = 0

    for actual in classes:
        folder = DATASET / actual
        images = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]

        correct = 0
        wrong = 0

        for image_path in images:
            result = model.predict(
                source=str(image_path),
                imgsz=160,
                verbose=False
            )[0]

            predicted = model.names[int(result.probs.top1)]

            if predicted == actual:
                correct += 1
            else:
                wrong += 1
                print(
                    f"WRONG: Actual={actual}, "
                    f"Predicted={predicted}, "
                    f"File={image_path.name}"
                )

        total = len(images)
        accuracy = correct / total * 100 if total else 0

        total_correct += correct
        total_images += total

        print(
            f"{actual}: {correct}/{total} correct "
            f"({accuracy:.2f}%)"
        )

    overall = (
        total_correct / total_images * 100
        if total_images else 0
    )

    print(f"\nOVERALL ACCURACY: {overall:.2f}%")
    print(f"TOTAL: {total_correct}/{total_images}")
