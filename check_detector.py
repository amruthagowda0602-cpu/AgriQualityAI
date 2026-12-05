
from ultralytics import YOLO

model = YOLO(
    r"C:\Users\geeth\runs\detect\runs\detect\onion_2class\weights\best.pt"
)

image_path = (
    r"C:\Users\geeth\PycharmProjects\AgriQualityAI"
    r"\onion_classification\test\ROTTEN"
    r"\datasets_002215_istockphoto-1331802704-612x612_jpg.rf.6231d64331676b5b587d36.jpg"
)

results = model.predict(
    source=image_path,
    imgsz=640,
    conf=0.25,
    verbose=False
)

for result in results:
    if result.boxes is None or len(result.boxes) == 0:
        print("NO ONION DETECTED")
        continue

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0]) * 100

        print(
            "DETECTION:",
            model.names[class_id],
            f"{confidence:.2f}%"
        )
