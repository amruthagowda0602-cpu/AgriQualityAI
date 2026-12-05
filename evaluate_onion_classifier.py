
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "classification_runs"
    / "onion_four_class"
    / "weights"
    / "best.pt"
)

DATASET_DIR = BASE_DIR / "onion_classification"

model = YOLO(str(MODEL_PATH))

results = model.val(
    data=str(DATASET_DIR),
    split="test",
    imgsz=160,
    batch=4,
    device="cpu",
    workers=0
)

print("\nFOUR-CLASS TEST RESULTS")
print(results.results_dict)
