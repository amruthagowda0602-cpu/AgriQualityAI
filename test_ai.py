from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model("uploads/test.jpg", save=True)

print("AI detection completed successfully.")