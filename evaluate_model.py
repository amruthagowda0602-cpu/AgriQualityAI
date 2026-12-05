
import os
import glob
import json
import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = r"C:\Users\geeth\runs\detect\runs\detect\onion_2class\weights\best.pt"
IMAGE_DIR = os.path.join(BASE_DIR, "onion_only_dataset", "test", "images")
LABEL_DIR = os.path.join(BASE_DIR, "onion_only_dataset", "test", "labels")

model = YOLO(MODEL_PATH)

print("MODEL CLASSES:", model.names)

if model.names[0] != "DEFECTED_ONION" or model.names[1] != "FRESH_ONION":
    raise ValueError("The best.pt model does not match the current two-class dataset.")

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

TP = 0
FP = 0
FN = 0
correct_classes = 0
matched_objects = 0
total_ground_truth = 0
total_predictions = 0

image_files = glob.glob(os.path.join(IMAGE_DIR, "*"))

for image_path in image_files:

    image = cv2.imread(image_path)

    if image is None:
        continue

    height, width = image.shape[:2]

    label_path = os.path.join(
        LABEL_DIR,
        os.path.splitext(os.path.basename(image_path))[0] + ".txt"
    )

    if not os.path.exists(label_path):
        print("Missing label:", label_path)
        continue

    ground_truth = []

    with open(label_path, "r") as file:
        for line in file:
            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            if class_id not in [0, 1]:
                raise ValueError("Unexpected ground-truth class: " + str(class_id))

            x_center, y_center, box_width, box_height = map(float, values[1:])

            x1 = (x_center - box_width / 2) * width
            y1 = (y_center - box_height / 2) * height
            x2 = (x_center + box_width / 2) * width
            y2 = (y_center + box_height / 2) * height

            ground_truth.append({
                "class": class_id,
                "box": [x1, y1, x2, y2]
            })

    results = model.predict(
        source=image,
        conf=0.15,
        iou=0.45,
        imgsz=640,
        max_det=300,
        verbose=False
    )[0]

    predicted_objects = []

    for box in results.boxes:
        class_id = int(box.cls[0])

        predicted_objects.append({
            "class": class_id,
            "box": box.xyxy[0].tolist()
        })

    total_ground_truth += len(ground_truth)
    total_predictions += len(predicted_objects)

    matches = []

    for pred_index, prediction in enumerate(predicted_objects):
        for gt_index, actual in enumerate(ground_truth):

            overlap = calculate_iou(
                prediction["box"],
                actual["box"]
            )

            if overlap >= 0.50:
                matches.append((overlap, pred_index, gt_index))

    matches.sort(reverse=True)

    used_predictions = set()
    used_ground_truth = set()

    for overlap, pred_index, gt_index in matches:

        if pred_index in used_predictions or gt_index in used_ground_truth:
            continue

        used_predictions.add(pred_index)
        used_ground_truth.add(gt_index)
        matched_objects += 1

        predicted_class = predicted_objects[pred_index]["class"]
        actual_class = ground_truth[gt_index]["class"]

        if predicted_class == actual_class:
            correct_classes += 1

            if actual_class == 0:
                TP += 1
        else:
            if actual_class == 0:
                FN += 1
            if predicted_class == 0:
                FP += 1

    for index, actual in enumerate(ground_truth):
        if index not in used_ground_truth and actual["class"] == 0:
            FN += 1

    for index, prediction in enumerate(predicted_objects):
        if index not in used_predictions and prediction["class"] == 0:
            FP += 1

precision = TP / (TP + FP) * 100 if TP + FP else 0
recall = TP / (TP + FN) * 100 if TP + FN else 0

f1_score = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

class_accuracy = (
    correct_classes / matched_objects * 100
    if matched_objects else 0
)

metrics = {
    "class_accuracy": round(class_accuracy, 2),
    "precision": round(precision, 2),
    "recall": round(recall, 2),
    "f1_score": round(f1_score, 2),
    "test_objects": total_ground_truth,
    "total_predictions": total_predictions,
    "true_positives": TP,
    "false_positives": FP,
    "false_negatives": FN,
    "iou_threshold": 0.50
}

print("\n========== MODEL PERFORMANCE ==========")
print("Class accuracy:", metrics["class_accuracy"], "%")
print("Precision:", metrics["precision"], "%")
print("Recall:", metrics["recall"], "%")
print("F1-score:", metrics["f1_score"], "%")
print("Test objects:", total_ground_truth)
print("Total predictions:", total_predictions)
print("True positives:", TP)
print("False positives:", FP)
print("False negatives:", FN)
print("=======================================\n")

output_path = os.path.join(BASE_DIR, "model_metrics.json")

with open(output_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("Performance results saved to:", output_path)
