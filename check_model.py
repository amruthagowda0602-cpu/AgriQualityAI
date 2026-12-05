
from ultralytics import YOLO
import yaml

model = YOLO("best.pt")

print("MODEL CLASSES:")
print(model.names)

with open("onion_only_dataset/data.yaml", "r") as file:
    data = yaml.safe_load(file)

print("\nDATASET CLASSES:")
print(data["names"])
print("\nTEST IMAGES PATH:")
print(data["test"])
