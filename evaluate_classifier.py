
import os
import glob
import json
import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "classification_runs",
    "onion_four_class_realworld_v2",
    "weights",
    "best.pt"
)

TEST_DIR = os.path.join(
    BASE_DIR,
    "onion_classification",
    "test"
)

model = YOLO(MODEL_PATH)

class_names = model.names
num_classes = len(class_names)

print("MODEL CLASSES:", class_names)

image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]

confusion = [
    [0 for _ in range(num_classes)]
    for _ in range(num_classes)
]

total_images = 0
correct_predictions = 0

for class_folder in os.listdir(TEST_DIR):

    folder_path = os.path.join(TEST_DIR, class_folder)

    if not os.path.isdir(folder_path):
        continue

    actual_name = class_folder.upper()

    actual_class = next(
        (
            index for index, name in class_names.items()
            if name.upper() == actual_name
        ),
        None
    )

    if actual_class is None:
        print("Skipping unknown class:", class_folder)
        continue

    image_files = []

    for extension in image_extensions:
        image_files.extend(
            glob.glob(os.path.join(folder_path, extension))
        )

    for image_path in image_files:

        image = cv2.imread(image_path)

        if image is None:
            continue

        result = model.predict(
            source=image,
            imgsz=160,
            verbose=False
        )[0]

        predicted_class = int(result.probs.top1)

        confusion[actual_class][predicted_class] += 1
        total_images += 1

        if predicted_class == actual_class:
            correct_predictions += 1

accuracy = (
    correct_predictions / total_images * 100
    if total_images else 0
)

class_metrics = {}

precisions = []
recalls = []
f1_scores = []

for index, class_name in class_names.items():

    true_positive = confusion[index][index]

    false_positive = sum(
        confusion[row][index]
        for row in range(num_classes)
        if row != index
    )

    false_negative = sum(confusion[index]) - true_positive

    precision = (
        true_positive / (true_positive + false_positive) * 100
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative) * 100
        if true_positive + false_negative else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)

    class_metrics[class_name] = {
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1_score": round(f1, 2),
        "support": sum(confusion[index])
    }

macro_precision = sum(precisions) / num_classes
macro_recall = sum(recalls) / num_classes
macro_f1 = sum(f1_scores) / num_classes

metrics = {
    "model": "YOLO11n Four-Class Onion Classification",
    "accuracy": round(accuracy, 2),
    "precision_macro": round(macro_precision, 2),
    "recall_macro": round(macro_recall, 2),
    "f1_score_macro": round(macro_f1, 2),
    "total_test_images": total_images,
    "correct_predictions": correct_predictions,
    "incorrect_predictions": total_images - correct_predictions,
    "classes": class_metrics,
    "confusion_matrix": confusion
}

print("\n========== FOUR-CLASS CLASSIFICATION PERFORMANCE ==========")
print("Accuracy:", metrics["accuracy"], "%")
print("Macro Precision:", metrics["precision_macro"], "%")
print("Macro Recall:", metrics["recall_macro"], "%")
print("Macro F1 Score:", metrics["f1_score_macro"], "%")
print("Total Test Images:", total_images)
print("Correct Predictions:", correct_predictions)
print("Incorrect Predictions:", total_images - correct_predictions)

print("\nCLASS-WISE RESULTS:")

for name, values in class_metrics.items():
    print(name, values)

print("\nCONFUSION MATRIX:")
for row in confusion:
    print(row)

output_path = os.path.join(BASE_DIR, "classifier_metrics.json")

with open(output_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nResults saved to:", output_path)
