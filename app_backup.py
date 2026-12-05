from flask import Flask, render_template, request, send_from_directory, jsonify
from ultralytics import YOLO
import os
import cv2
import json
import base64
import numpy as np
import uuid
import sqlite3
from datetime import datetime
from werkzeug.utils import secure_filename
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from flask import make_response
from io import BytesIO

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")
DATABASE_PATH = os.path.join(BASE_DIR, "agriquality_history.db")

MODEL_PATH = r"C:\Users\geeth\runs\detect\runs\detect\onion_2class\weights\best.pt"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = YOLO(MODEL_PATH)
person_model = YOLO("yolov8n.pt")

print("MODEL CLASSES:", model.names)
print("MODEL TASK:", model.task)
print("AgriQuality AI model loaded successfully!")


def initialize_database():
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                filename TEXT,
                fresh INTEGER,
                defected INTEGER,
                total INTEGER
            )
        """)

        existing_columns = {
            row[1]
            for row in cursor.execute(
                "PRAGMA table_info(assessments)"
            ).fetchall()
        }

        additional_columns = {
            "farmer_name": "TEXT DEFAULT ''",
            "farmer_id": "TEXT DEFAULT ''",
            "procurement_center": "TEXT DEFAULT ''",
            "batch_id": "TEXT DEFAULT ''"
        }

        for column_name, column_type in additional_columns.items():
            if column_name not in existing_columns:
                cursor.execute(
                    f"ALTER TABLE assessments ADD COLUMN {column_name} {column_type}"
                )


initialize_database()


def analyze_onion_image(image):
    results = model.predict(
        source=image,
        conf=0.25,
        iou=0.35,
        imgsz=640,
        max_det=300,
        verbose=False
    )

    person_results = person_model.predict(
        source=image,
        classes=[0],
        conf=0.35,
        imgsz=416,
        verbose=False
    )

    person_boxes = []

    if person_results[0].boxes is not None:
        for person_box in person_results[0].boxes:
            person_boxes.append(person_box.xyxy[0].tolist())

    result = results[0]
    detections = []
    counts = {
        "FRESH_ONION": 0,
        "DEFECTED_ONION": 0
    }

    annotated_image = image.copy()

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            coordinates = box.xyxy[0].tolist()

            x1, y1, x2, y2 = map(int, coordinates)

            onion_width = max(x2 - x1, 1)
            onion_height = max(y2 - y1, 1)
            onion_area = onion_width * onion_height

            onion_center_x = (x1 + x2) / 2
            onion_center_y = (y1 + y2) / 2

            is_person_detection = False

            for px1, py1, px2, py2 in person_boxes:
                if (
                    px1 <= onion_center_x <= px2
                    and py1 <= onion_center_y <= py2
                ):
                    is_person_detection = True
                    break

                ix1 = max(x1, int(px1))
                iy1 = max(y1, int(py1))
                ix2 = min(x2, int(px2))
                iy2 = min(y2, int(py2))

                intersection_width = max(ix2 - ix1, 0)
                intersection_height = max(iy2 - iy1, 0)
                intersection_area = intersection_width * intersection_height
                overlap_ratio = intersection_area / onion_area

                if overlap_ratio > 0.25:
                    is_person_detection = True
                    break

            if is_person_detection:
                continue

            detections.append({
                "class": class_name,
                "confidence": round(confidence * 100, 2),
                "box": coordinates
            })

            if class_name in counts:
                counts[class_name] += 1

            if class_name == "FRESH_ONION":
                color = (0, 200, 0)
            else:
                color = (0, 0, 255)

            cv2.rectangle(
                annotated_image,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = f"{class_name} {confidence:.2f}"

            cv2.putText(
                annotated_image,
                label,
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1
            )

    total = len(detections)

    success, encoded_image = cv2.imencode(
        ".jpg",
        annotated_image
    )

    if not success:
        raise RuntimeError("Unable to encode the detection image.")

    image_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    return {
        "detections": detections,
        "counts": counts,
        "total": total,
        "annotated_image": image_base64
    }


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/analyze")
def analyze():
    return render_template("analys"
                           e.html")


@app.route("/officer")
def officer():
    return render_template("officer.html")


@app.route("/farmer")
def farmer():
    farmer_id = request.args.get("farmer_id", "").strip()

    assessments = []
    searched = False
    total_fresh = 0
    total_defected = 0

    if farmer_id:
        searched = True

        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                id,
                farmer_name,
                farmer_id,
                procurement_center,
                batch_id,
                filename,
                date,
                fresh,
                defected,
                total
            FROM assessments
            WHERE farmer_id = ?
            ORDER BY id DESC
        """, (farmer_id,)).fetchall()

        connection.close()

        assessments = [dict(row) for row in rows]

        total_fresh = sum(item["fresh"] for item in assessments)
        total_defected = sum(item["defected"] for item in assessments)

    return render_template(
        "farmer.html",
        farmer_id=farmer_id,
        assessments=assessments,
        searched=searched,
        total_fresh=total_fresh,
        total_defected=total_defected
    )

@app.route("/farmer/download/<farmer_id>/<int:assessment_id>")
def download_farmer_report(farmer_id, assessment_id):
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    record = connection.execute("""
        SELECT *
        FROM assessments
        WHERE farmer_id = ? AND id = ?
    """, (farmer_id, assessment_id)).fetchone()

    connection.close()

    if record is None:
        return "Assessment record not found.", 404

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    pdf.setTitle("AgriQuality AI Assessment Report")

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, 800, "AgriQuality AI")

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, 765, "Onion Quality Assessment Report")

    pdf.setFont("Helvetica", 11)

    details = [
        f"Farmer Name: {record['farmer_name'] or '-'}",
        f"Farmer ID: {record['farmer_id'] or '-'}",
        f"Procurement Center: {record['procurement_center'] or '-'}",
        f"Batch Number: {record['batch_id'] or '-'}",
        f"Assessment Date: {record['date']}",
        "",
        f"Total Onions: {record['total']}",
        f"Fresh Onions: {record['fresh']}",
        f"Defected Onions: {record['defected']}"
    ]

    y = 720

    for line in details:
        pdf.drawString(50, y, line)
        y -= 28

    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(50, 80, "Generated by AgriQuality AI - AI-Based Onion Quality Assessment System")

    pdf.save()
    buffer.seek(0)

    response = make_response(buffer.getvalue())
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = (
        f"attachment; filename=onion_report_{assessment_id}.pdf"
    )

    return response


@app.route("/government")
def government():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    summary = connection.execute("""
        SELECT
            COUNT(*) AS total_assessments,
            COUNT(DISTINCT NULLIF(farmer_id, '')) AS total_farmers,
            COALESCE(SUM(total), 0) AS total_onions,
            COALESCE(SUM(fresh), 0) AS total_fresh,
            COALESCE(SUM(defected), 0) AS total_defected
        FROM assessments
    """).fetchone()

    records = connection.execute("""
        SELECT
            farmer_name,
            farmer_id,
            procurement_center,
            batch_id,
            date,
            total,
            fresh,
            defected
        FROM assessments
        ORDER BY id DESC
    """).fetchall()

    center_summary = connection.execute("""
        SELECT
            procurement_center,
            COUNT(*) AS total_assessments,
            COALESCE(SUM(total), 0) AS total_onions,
            COALESCE(SUM(fresh), 0) AS total_fresh,
            COALESCE(SUM(defected), 0) AS total_defected
        FROM assessments
        WHERE procurement_center IS NOT NULL
          AND TRIM(procurement_center) != ''
        GROUP BY procurement_center
        ORDER BY total_onions DESC
    """).fetchall()

    connection.close()

    return render_template(
        "government.html",
        summary=dict(summary),
        records=[dict(row) for row in records],
        center_summary=[dict(row) for row in center_summary]
    )




@app.route("/performance")
def performance():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as file:
            metrics = json.load(file)
    else:
        metrics = None

    return render_template(
        "performance.html",
        metrics=metrics
    )


@app.route("/api/health")
def api_health():
    return jsonify({
        "status": "success",
        "message": "AgriQuality AI Flask backend is running.",
        "model_classes": model.names
    })


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    image_file = request.files.get("image")

    if image_file is None or image_file.filename == "":
        return jsonify({
            "status": "error",
            "message": "Please upload an onion image."
        }), 400

    filename = secure_filename(image_file.filename)

    if not filename:
        return jsonify({
            "status": "error",
            "message": "Invalid image filename."
        }), 400

    image_bytes = image_file.read()

    original_image = cv2.imdecode(
        np.frombuffer(image_bytes, np.uint8),
        cv2.IMREAD_COLOR
    )

    if original_image is None:
        return jsonify({
            "status": "error",
            "message": "Unable to read the uploaded image."
        }), 400

    try:
        analysis = analyze_onion_image(original_image)

        original_filename = uuid.uuid4().hex[:8] + "_" + filename
        original_path = os.path.join(UPLOAD_FOLDER, original_filename)
        cv2.imwrite(original_path, original_image)

        output_filename = "detected_" + original_filename
        output_path = os.path.join(UPLOAD_FOLDER, output_filename)

        annotated_image = base64.b64decode(
            analysis["annotated_image"]
        )

        with open(output_path, "wb") as file:
            file.write(annotated_image)

        if analysis["total"] == 0:
            message = "No onions detected. Please try another image."
        else:
            message = str(analysis["total"]) + " onion detections found."

        return jsonify({
            "status": "success",
            "message": message,
            "filename": original_filename,
            "image_path": "/uploads/" + original_filename,
            "detection_image": "/uploads/" + output_filename,
            "detections": analysis["detections"],
            "counts": analysis["counts"],
            "total": analysis["total"],
            "annotated_image": analysis["annotated_image"]
        })

    except Exception as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500


@app.route("/result", methods=["POST"])
def result():
    image_file = request.files.get("image")
    produce = request.form.get("produce", "Onion")

    farmer_name = request.form.get("farmer_name", "").strip()
    farmer_id = request.form.get("farmer_id", "").strip()
    procurement_center = request.form.get("procurement_center", "").strip()
    batch_id = request.form.get("batch_id", "").strip()

    if image_file is None or image_file.filename == "":
        return "Please upload an onion image."

    if produce.lower() != "onion":
        return "Currently, only onion quality assessment is supported."

    filename = secure_filename(image_file.filename)

    if not filename:
        return "Invalid image filename."

    image_bytes = image_file.read()

    original_image = cv2.imdecode(
        np.frombuffer(image_bytes, np.uint8),
        cv2.IMREAD_COLOR
    )

    if original_image is None:
        return "Unable to read the uploaded image."

    try:
        analysis = analyze_onion_image(original_image)

        original_filename = uuid.uuid4().hex[:8] + "_" + filename
        image_path = os.path.join(UPLOAD_FOLDER, original_filename)
        cv2.imwrite(image_path, original_image)

        output_filename = "detected_" + original_filename
        output_path = os.path.join(UPLOAD_FOLDER, output_filename)

        annotated_image = base64.b64decode(
            analysis["annotated_image"]
        )

        with open(output_path, "wb") as file:
            file.write(annotated_image)

        assessment_date = datetime.now().strftime("%d-%m-%Y %H:%M")

        with sqlite3.connect(DATABASE_PATH) as connection:
            cursor = connection.cursor()

            cursor.execute("""
                INSERT INTO assessments (
                    date,
                    filename,
                    fresh,
                    defected,
                    total,
                    farmer_name,
                    farmer_id,
                    procurement_center,
                    batch_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                assessment_date,
                original_filename,
                analysis["counts"]["FRESH_ONION"],
                analysis["counts"]["DEFECTED_ONION"],
                analysis["total"],
                farmer_name,
                farmer_id,
                procurement_center,
                batch_id
            ))

        if analysis["total"] == 0:
            message = "No onions detected. Please try another image."
        else:
            message = str(analysis["total"]) + " onion detections found."

        return render_template(
            "result.html",
            produce=produce,
            image_path="/uploads/" + original_filename,
            detection_image="/uploads/" + output_filename,
            detections=analysis["detections"],
            counts=analysis["counts"],
            total=analysis["total"],
            message=message,
            farmer_name=farmer_name,
            farmer_id=farmer_id,
            procurement_center=procurement_center,
            batch_id=batch_id,
            assessment_date=assessment_date
        )

    except Exception as error:
        return "Image analysis failed: " + str(error)


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
