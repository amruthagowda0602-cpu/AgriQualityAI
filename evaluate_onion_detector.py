
from pathlib import Path
from ultralytics import YOLO

DATASET = Path(r"C:\Users\geeth\PycharmProjects\AgriQualityAI\onion_only_dataset")

MODEL_PATH = Path(
    r"C:\Users\geeth\runs\detect\runs\detect\onion_2class\weights\best.pt"
)

DATA_YAML = DATASET / "data.yaml"

model = YOLO(str(MODEL_PATH))

print("MODEL CLASSES:", model.names)
print("Starting test evaluation...")

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=4,
    conf=0.001,
    iou=0.6,
    plots=True,
    project="detection_evaluation",
    name="original_detector"
)

print("\n========== DETECTION RESULTS ==========")
print("Precision:", round(metrics.box.mp, 4))
print("Recall:", round(metrics.box.mr, 4))
print("mAP50:", round(metrics.box.map50, 4))
print("mAP50-95:", round(metrics.box.map, 4))


print("\n========== PER-CLASS RESULTS ==========")

for index, class_id in enumerate(metrics.box.ap_class_index):
    class_name = model.names[int(class_id)]

    print(
        class_name,
        "mAP50-95:",
        round(float(metrics.box.maps[int(class_id)]), 4)
    )

print("\nEvaluation completed.")
print("Results saved in detection_evaluation/original_detector")

