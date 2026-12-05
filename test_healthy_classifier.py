
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

model_path = BASE_DIR / "classification_runs" / "onion_four_class" / "weights" / "best.pt"
image_folder = BASE_DIR / "onion_classification" / "test" / "HEALTHY"

model = YOLO(str(model_path))

images = list(image_folder.glob("*.*"))[:10]

for image in images:
    results = model.predict(str(image), imgsz=160, verbose=False)

    predicted = model.names[results[0].probs.top1]
    confidence = float(results[0].probs.top1conf) * 100

    print(
        image.name,
        "| Actual: HEALTHY",
        "| Predicted:", predicted,
        "| Confidence:", round(confidence, 2), "%"
    )
