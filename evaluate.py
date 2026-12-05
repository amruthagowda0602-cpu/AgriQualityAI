
from ultralytics import YOLO

model = YOLO("best.pt")

results = model.val(
    data="data.yaml",
    split="test",
    plots=True
)

print("Precision:", results.box.mp)
print("Recall:", results.box.mr)
print("mAP50:", results.box.map50)
print("mAP50-95:", results.box.map)

precision = results.box.mp
recall = results.box.mr

if precision + recall > 0:
    f1_score = 2 * (precision * recall) / (precision + recall)
else:
    f1_score = 0

print("F1-score:", f1_score)
