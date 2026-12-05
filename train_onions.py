
from ultralytics import YOLO
from pathlib import Path

print("Loading pretrained YOLO model...")

model = YOLO("yolo26n.pt")

print("Starting CPU training...")

model.train(
    data=str(Path("onion_only_dataset/data.yaml").resolve()),
    epochs=30,
    imgsz=320,
    batch=1,
    workers=0,
    device="cpu",
    cache=False,
    amp=False,
    patience=10,
    project="runs/onion",
    name="two_class_model",
    exist_ok=True
)

print("Training completed!")
print("New model:", "runs/onion/two_class_model/weights/best.pt")
