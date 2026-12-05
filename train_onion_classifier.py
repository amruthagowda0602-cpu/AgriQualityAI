
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "onion_classification"

model = YOLO("yolo11n-cls.pt")

model.train(
    data=str(DATASET_DIR),
    epochs=30,
    imgsz=160,
    batch=4,
    device="cpu",
    workers=0,
    project=str(BASE_DIR / "classification_runs"),
    name="onion_four_class_realworld_v2",
    exist_ok=True
)
