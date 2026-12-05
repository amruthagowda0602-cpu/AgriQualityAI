
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE, "onion_classification")

for root, dirs, files in os.walk(DATASET):
    dirs.sort()
    images = [
        f for f in files
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if images:
        print(root, ":", len(images), "images")
