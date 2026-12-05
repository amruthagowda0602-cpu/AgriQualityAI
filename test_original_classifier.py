
import os
import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "classification_runs",
    "onion_four_class",
    "weights",
    "best.pt"
)

CROP_DIR = os.path.join(BASE_DIR, "onion_crops")

model = YOLO(MODEL_PATH)

counts = {
    "HEALTHY": 0,
    "DAMAGED": 0,
    "ROTTEN": 0,
    "SPROUTED": 0
}

files = sorted(
    [f for f in os.listdir(CROP_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
)

print("\nORIGINAL CLASSIFIER - LARGER CROP TEST")
print("--------------------------------------")

for filename in files:
    path = os.path.join(CROP_DIR, filename)
    crop = cv2.imread(path)

    if crop is None:
        continue

    result = model.predict(
        source=crop,
        imgsz=224,
        verbose=False
    )[0]

    index = int(result.probs.top1)
    quality = model.names[index]
    confidence = float(result.probs.top1conf) * 100

    counts[quality] += 1

    print(f"{filename}: {quality} ({confidence:.2f}%)")

print("\nFINAL COUNTS")
for quality, count in counts.items():
    print(f"{quality}: {count}")

print("TOTAL:", sum(counts.values()))
