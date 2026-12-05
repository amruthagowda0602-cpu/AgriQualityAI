
import os
import sys
import cv2
import json
import base64
import uuid
import sqlite3
import secrets
import getpass
import numpy as np

from datetime import datetime, timedelta
from io import BytesIO
from functools import wraps

from flask import (
    Flask, render_template, request, send_from_directory,
    jsonify, make_response, redirect, url_for, session, abort
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")
DATABASE_PATH = os.path.join(BASE_DIR, "agriquality_history.db")

DETECTION_MODEL_PATH = r"C:\Users\geeth\runs\detect\runs\detect\onion_2class\weights\best.pt"

ORIGINAL_CLASSIFIER_PATH = os.path.join(
    BASE_DIR, "classification_runs",
    "onion_four_class", "weights", "best.pt"
)

V2_CLASSIFIER_PATH = os.path.join(
    BASE_DIR, "classification_runs",
    "onion_four_class_realworld_v2", "weights", "best.pt"
)

CONFIDENCE_THRESHOLD = 65.0
QUALITY_CLASSES = ["HEALTHY", "DAMAGED", "ROTTEN", "SPROUTED"]

MAX_IMAGE_SIZE = 10 * 1024 * 1024
PIN_MAX_ATTEMPTS = 5
PIN_LOCK_MINUTES = 15

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config.update(
    SECRET_KEY=os.environ.get(
        "AGRI_SECRET_KEY",
        "local-development-key-change-before-deployment"
    ),
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    MAX_CONTENT_LENGTH=MAX_IMAGE_SIZE,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get(
        "AGRI_HTTPS", "false"
    ).lower() == "true",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=2)
)


def get_db():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_db() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                filename TEXT,
                fresh INTEGER DEFAULT 0,
                defected INTEGER DEFAULT 0,
                total INTEGER DEFAULT 0
            )
        """)

        existing_columns = {
            row["name"] for row in connection.execute(
                "PRAGMA table_info(assessments)"
            ).fetchall()
        }

        additional_columns = {
            "farmer_name": "TEXT DEFAULT ''",
            "farmer_id": "TEXT DEFAULT ''",
            "procurement_center": "TEXT DEFAULT ''",
            "batch_id": "TEXT DEFAULT ''",
            "healthy": "INTEGER DEFAULT 0",
            "damaged": "INTEGER DEFAULT 0",
            "rotten": "INTEGER DEFAULT 0",
            "sprouted": "INTEGER DEFAULT 0",
            "needs_inspection": "INTEGER DEFAULT 0",
            "annotated_filename": "TEXT DEFAULT ''"
        }

        for name, column_type in additional_columns.items():
            if name not in existing_columns:
                connection.execute(
                    f"ALTER TABLE assessments ADD COLUMN {name} {column_type}"
                )

        connection.execute("""
            CREATE TABLE IF NOT EXISTS farmers (
                farmer_id TEXT PRIMARY KEY,
                farmer_name TEXT NOT NULL,
                mobile TEXT NOT NULL UNIQUE,
                active INTEGER DEFAULT 1,
                created_at TEXT
            )
        """)

        farmer_columns = {
            row["name"] for row in connection.execute(
                "PRAGMA table_info(farmers)"
            ).fetchall()
        }

        farmer_additional_columns = {
            "pin_hash": "TEXT DEFAULT ''",
            "failed_attempts": "INTEGER DEFAULT 0",
            "locked_until": "TEXT DEFAULT ''"
        }

        for name, column_type in farmer_additional_columns.items():
            if name not in farmer_columns:
                connection.execute(
                    f"ALTER TABLE farmers ADD COLUMN {name} {column_type}"
                )

        connection.execute("""
            CREATE TABLE IF NOT EXISTS officers (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                active INTEGER DEFAULT 1,
                created_at TEXT
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS farmer_otps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mobile TEXT NOT NULL,
                purpose TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                payload TEXT,
                expires_at TEXT NOT NULL,
                attempts INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)


initialize_database()


def create_officer_account():
    print("\nCreate an AgriQuality AI officer account")
    username = input("Officer username: ").strip()

    if not username:
        print("Username cannot be empty.")
        return

    password = getpass.getpass("Officer password: ")
    confirm_password = getpass.getpass("Confirm password: ")

    if len(password) < 8:
        print("Password must contain at least 8 characters.")
        return

    if password != confirm_password:
        print("Passwords do not match.")
        return

    with get_db() as connection:
        existing = connection.execute(
            "SELECT username FROM officers WHERE username = ?",
            (username,)
        ).fetchone()

        if existing:
            print("That officer username already exists.")
            return

        connection.execute("""
            INSERT INTO officers (username, password_hash, created_at)
            VALUES (?, ?, ?)
        """, (
            username,
            generate_password_hash(password),
            datetime.now().isoformat()
        ))

    print("Officer account created successfully.")


if len(sys.argv) > 1 and sys.argv[1] == "create-officer":
    create_officer_account()
    sys.exit(0)


if not os.path.exists(DETECTION_MODEL_PATH):
    raise FileNotFoundError("Model not found: " + DETECTION_MODEL_PATH)

for model_path in [ORIGINAL_CLASSIFIER_PATH, V2_CLASSIFIER_PATH]:
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found: " + model_path)


detector = YOLO(DETECTION_MODEL_PATH)
original_classifier = YOLO(ORIGINAL_CLASSIFIER_PATH)
v2_classifier = YOLO(V2_CLASSIFIER_PATH)
person_model = YOLO("yolov8n.pt")

print("DETECTION MODEL:", detector.names)
print("ORIGINAL CLASSIFIER:", original_classifier.names)
print("V2 CLASSIFIER:", v2_classifier.names)
print("AgriQuality AI models loaded successfully!")


def create_csrf_token():
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)
    return session["_csrf_token"]


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": create_csrf_token}


@app.before_request
def protect_post_requests():
    if request.method == "POST":
        submitted_token = (
            request.headers.get("X-CSRF-Token")
            or request.form.get("csrf_token")
        )

        stored_token = session.get("_csrf_token")

        if (
            not submitted_token
            or not stored_token
            or not secrets.compare_digest(
                submitted_token, stored_token
            )
        ):
            return (
                "Invalid or missing security token. "
                "Refresh the page and try again.",
                400
            )


def login_required(role):
    def decorator(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            if session.get("role") != role:
                if request.path.startswith("/api/"):
                    return jsonify({
                        "status": "error",
                        "message": "Login required."
                    }), 401

                if role == "officer":
                    return redirect(url_for("officer"))

                return redirect(url_for("farmer"))

            return function(*args, **kwargs)
        return wrapper
    return decorator


def get_farmer(farmer_id):
    with get_db() as connection:
        return connection.execute("""
            SELECT *
            FROM farmers
            WHERE farmer_id = ? AND active = 1
        """, (farmer_id,)).fetchone()


def classify_with_model(model, crop):
    if crop is None or crop.size == 0:
        return "UNKNOWN", 0.0

    result = model.predict(
        source=crop,
        imgsz=160,
        verbose=False
    )[0]

    if result.probs is None:
        return "UNKNOWN", 0.0

    class_id = int(result.probs.top1)
    confidence = float(result.probs.top1conf) * 100
    class_name = str(model.names[class_id]).upper()

    if class_name not in QUALITY_CLASSES:
        return "UNKNOWN", round(confidence, 2)

    return class_name, round(confidence, 2)


def classify_onion(crop, detector_class):
    original_quality, original_confidence = classify_with_model(
        original_classifier, crop
    )

    v2_quality, v2_confidence = classify_with_model(
        v2_classifier, crop
    )

    inspection_required = (
        v2_quality == "UNKNOWN"
        or v2_confidence < CONFIDENCE_THRESHOLD
        or detector_class == "DEFECTED_ONION"
    )

    final_quality = (
        "NEEDS_INSPECTION" if inspection_required else v2_quality
    )

    return {
        "quality": final_quality,
        "original_quality": original_quality,
        "original_confidence": original_confidence,
        "v2_quality": v2_quality,
        "v2_confidence": v2_confidence,
        "agreement": original_quality == v2_quality,
        "inspection_required": inspection_required
    }

def analyze_onion_image(image):
    if image is None or image.size == 0:
        raise ValueError("Invalid image.")

    height, width = image.shape[:2]

    if width > 1600 or height > 1600:
        scale = min(1600 / width, 1600 / height)
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale))
        )

    detection_results = detector.predict(
        source=image,
        conf=0.25,
        iou=0.35,
        imgsz=640,
        max_det=300,
        verbose=False
    )[0]

    person_results = person_model.predict(
        source=image,
        conf=0.35,
        imgsz=640,
        classes=[0],
        verbose=False
    )[0]

    person_boxes = []

    if person_results.boxes is not None:
        for box in person_results.boxes:
            person_boxes.append(
                box.xyxy[0].cpu().numpy().astype(int)
            )

    annotated = image.copy()
    predictions = []

    counts = {
        "HEALTHY": 0,
        "DAMAGED": 0,
        "ROTTEN": 0,
        "SPROUTED": 0,
        "NEEDS_INSPECTION": 0
    }

    if detection_results.boxes is not None:
        for box in detection_results.boxes:
            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().numpy().astype(int)
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image.shape[1], x2)
            y2 = min(image.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            overlaps_person = False

            for person_box in person_boxes:
                px1, py1, px2, py2 = person_box

                if (
                    px1 <= center_x <= px2
                    and py1 <= center_y <= py2
                ):
                    overlaps_person = True
                    break

            if overlaps_person:
                continue

            detector_class_id = int(box.cls[0])
            detector_class = str(
                detector.names[detector_class_id]
            ).upper()

            detector_confidence = float(box.conf[0]) * 100

            crop = image[y1:y2, x1:x2]

            classification = classify_onion(
                crop, detector_class
            )

            quality = classification["quality"]

            if quality not in counts:
                quality = "NEEDS_INSPECTION"

            counts[quality] += 1

            color_map = {
                "HEALTHY": (0, 200, 0),
                "DAMAGED": (0, 165, 255),
                "ROTTEN": (0, 0, 255),
                "SPROUTED": (255, 0, 255),
                "NEEDS_INSPECTION": (0, 255, 255)
            }

            color = color_map.get(
                quality, (255, 255, 255)
            )

            label = f"{quality} {classification['v2_confidence']:.1f}%"

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

            predictions.append({
                "quality": quality,
                "detector_class": detector_class,
                "detector_confidence": round(
                    detector_confidence, 2
                ),
                "classifier_confidence": classification[
                    "v2_confidence"
                ],
                "original_quality": classification[
                    "original_quality"
                ],
                "original_confidence": classification[
                    "original_confidence"
                ],
                "v2_quality": classification["v2_quality"],
                "v2_confidence": classification[
                    "v2_confidence"
                ],
                "agreement": classification["agreement"],
                "inspection_required": classification[
                    "inspection_required"
                ],
                "box": [int(x1), int(y1), int(x2), int(y2)]
            })

    total = sum(counts.values())

    healthy = counts["HEALTHY"]
    damaged = counts["DAMAGED"]
    rotten = counts["ROTTEN"]
    sprouted = counts["SPROUTED"]
    needs_inspection = counts["NEEDS_INSPECTION"]

    fresh = healthy
    defected = damaged + rotten + sprouted

    encoded_image = cv2.imencode(
        ".jpg", annotated
    )[1].tobytes()

    annotated_base64 = base64.b64encode(
        encoded_image
    ).decode("utf-8")

    return {
        "total": total,
        "fresh": fresh,
        "defected": defected,
        "healthy": healthy,
        "damaged": damaged,
        "rotten": rotten,
        "sprouted": sprouted,
        "needs_inspection": needs_inspection,
        "counts": counts,
        "predictions": predictions,
        "annotated_image": annotated_base64,
        "annotated": annotated
    }


def process_uploaded_image(file_storage):
    if not file_storage or not file_storage.filename:
        raise ValueError("Please select or capture an image.")

    filename = secure_filename(file_storage.filename)

    allowed_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    extension = os.path.splitext(filename)[1].lower()

    if extension not in allowed_extensions:
        raise ValueError(
            "Please upload a JPG, JPEG, PNG, BMP or WEBP image."
        )

    image_bytes = file_storage.read()

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise ValueError("Image size must be 10 MB or less.")

    image_array = np.frombuffer(
        image_bytes, dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array, cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Could not read the uploaded image.")

    return image


def save_images(original_image, annotated_image):
    image_id = uuid.uuid4().hex

    original_filename = f"{image_id}_original.jpg"
    annotated_filename = f"{image_id}_annotated.jpg"

    original_path = os.path.join(
        UPLOAD_FOLDER, original_filename
    )

    annotated_path = os.path.join(
        UPLOAD_FOLDER, annotated_filename
    )

    cv2.imwrite(original_path, original_image)
    cv2.imwrite(annotated_path, annotated_image)

    return original_filename, annotated_filename


def save_assessment(
    farmer_name,
    farmer_id,
    procurement_center,
    batch_id,
    result,
    original_filename,
    annotated_filename
):
    date_value = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with get_db() as connection:
        cursor = connection.execute("""
            INSERT INTO assessments (
                date,
                filename,
                fresh,
                defected,
                total,
                farmer_name,
                farmer_id,
                procurement_center,
                batch_id,
                healthy,
                damaged,
                rotten,
                sprouted,
                needs_inspection,
                annotated_filename
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            date_value,
            original_filename,
            result["fresh"],
            result["defected"],
            result["total"],
            farmer_name,
            farmer_id,
            procurement_center,
            batch_id,
            result["healthy"],
            result["damaged"],
            result["rotten"],
            result["sprouted"],
            result["needs_inspection"],
            annotated_filename
        ))

        assessment_id = cursor.lastrowid

    return assessment_id


def get_assessment(assessment_id):
    with get_db() as connection:
        return connection.execute("""
            SELECT *
            FROM assessments
            WHERE id = ?
        """, (assessment_id,)).fetchone()


def create_assessment_pdf(assessment):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    page_width, page_height = A4

    pdf.setTitle("AgriQuality AI Assessment Report")

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(
        50, page_height - 55,
        "AgriQuality AI"
    )

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(
        50, page_height - 85,
        "Onion Quality Assessment Report"
    )

    pdf.setFont("Helvetica", 11)

    details = [
        ("Assessment ID", assessment["id"]),
        ("Date", assessment["date"] or ""),
        ("Farmer Name", assessment["farmer_name"] or ""),
        ("Farmer ID", assessment["farmer_id"] or ""),
        ("Procurement Center", assessment["procurement_center"] or ""),
        ("Batch ID", assessment["batch_id"] or ""),
        ("Total Onions", assessment["total"] or 0),
        ("Healthy", assessment["healthy"] or 0),
        ("Damaged", assessment["damaged"] or 0),
        ("Rotten", assessment["rotten"] or 0),
        ("Sprouted", assessment["sprouted"] or 0),
        ("Needs Inspection", assessment["needs_inspection"] or 0),
        ("Fresh", assessment["fresh"] or 0),
        ("Defected", assessment["defected"] or 0)
    ]

    y = page_height - 125

    for label, value in details:
        pdf.drawString(
            55, y, f"{label}: {value}"
        )
        y -= 23

    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(
        50, 45,
        "Generated by AgriQuality AI Onion Quality Assessment System"
    )

    pdf.save()
    buffer.seek(0)

    return buffer

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/officer", methods=["GET"])
def officer():
    if session.get("role") == "officer":
        return render_template(
            "officer.html",
            login_required=False,
            username=session.get("username")
        )

    return render_template(
        "officer.html",
        login_required=True
    )


@app.route("/officer/login", methods=["POST"])
def officer_login():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    with get_db() as connection:
        officer_account = connection.execute("""
            SELECT *
            FROM officers
            WHERE username = ? AND active = 1
        """, (username,)).fetchone()

    if (
        not officer_account
        or not check_password_hash(
            officer_account["password_hash"], password
        )
    ):
        return render_template(
            "officer.html",
            login_required=True,
            error="Invalid username or password."
        ), 401

    session.clear()
    session["role"] = "officer"
    session["username"] = username
    session.permanent = True

    return redirect(url_for("officer"))


@app.route("/officer/logout", methods=["POST"])
@login_required("officer")
def officer_logout():
    session.clear()
    return redirect(url_for("officer"))


@app.route("/officer/farmers", methods=["POST"])
@login_required("officer")
def officer_farmers():
    farmer_id = request.form.get("farmer_id", "").strip()
    farmer_name = request.form.get("farmer_name", "").strip()
    mobile = request.form.get("mobile", "").strip()
    pin = request.form.get("pin", "").strip()

    error = None

    if not farmer_id or not farmer_name or not mobile or not pin:
        error = "Please fill in all farmer details."

    elif not pin.isdigit() or len(pin) != 6:
        error = "Farmer PIN must contain exactly 6 digits."

    elif not mobile.isdigit() or len(mobile) != 10:
        error = "Enter a valid 10-digit mobile number."

    if error:
        return render_template(
            "officer.html",
            login_required=False,
            username=session.get("username"),
            farmer_message=error,
            farmer_message_type="error"
        )

    with get_db() as connection:
        duplicate_mobile = connection.execute("""
            SELECT farmer_id
            FROM farmers
            WHERE mobile = ? AND farmer_id != ?
        """, (mobile, farmer_id)).fetchone()

        if duplicate_mobile:
            return render_template(
                "officer.html",
                login_required=False,
                username=session.get("username"),
                farmer_message="This mobile number is already registered.",
                farmer_message_type="error"
            )

        existing_farmer = connection.execute("""
            SELECT farmer_id
            FROM farmers
            WHERE farmer_id = ?
        """, (farmer_id,)).fetchone()

        pin_hash = generate_password_hash(pin)

        if existing_farmer:
            connection.execute("""
                UPDATE farmers
                SET farmer_name = ?,
                    mobile = ?,
                    pin_hash = ?,
                    active = 1,
                    failed_attempts = 0,
                    locked_until = ''
                WHERE farmer_id = ?
            """, (
                farmer_name,
                mobile,
                pin_hash,
                farmer_id
            ))

            message = "Farmer details and PIN updated successfully."

        else:
            connection.execute("""
                INSERT INTO farmers (
                    farmer_id,
                    farmer_name,
                    mobile,
                    pin_hash,
                    active,
                    failed_attempts,
                    locked_until,
                    created_at
                )
                VALUES (?, ?, ?, ?, 1, 0, '', ?)
            """, (
                farmer_id,
                farmer_name,
                mobile,
                pin_hash,
                datetime.now().isoformat()
            ))

            message = "Farmer registered successfully."

    return render_template(
        "officer.html",
        login_required=False,
        username=session.get("username"),
        farmer_message=message,
        farmer_message_type="success",
        created_farmer_id=farmer_id
    )


@app.route("/analyze", methods=["GET"])
@login_required("officer")
def analyze():
    return render_template("analyse.html")


@app.route("/farmer", methods=["GET"])
def farmer():
    if session.get("role") != "farmer":
        return render_template(
            "farmer.html",
            logged_in=False,
            error=None
        )

    farmer_id = session.get("farmer_id")
    farmer_record = get_farmer(farmer_id)

    if not farmer_record:
        session.clear()
        return redirect(url_for("farmer"))

    with get_db() as connection:
        assessments = connection.execute("""
            SELECT *
            FROM assessments
            WHERE farmer_id = ?
            ORDER BY id DESC
        """, (farmer_id,)).fetchall()

    total_onions = sum(
        int(row["total"] or 0) for row in assessments
    )

    total_fresh = sum(
        int(row["fresh"] or 0) for row in assessments
    )

    total_defected = sum(
        int(row["defected"] or 0) for row in assessments
    )

    total_inspection = sum(
        int(row["needs_inspection"] or 0)
        for row in assessments
    )

    return render_template(
        "farmer.html",
        logged_in=True,
        farmer=farmer_record,
        farmer_name=farmer_record["farmer_name"],
        farmer_id=farmer_record["farmer_id"],
        mobile=farmer_record["mobile"],
        assessments=assessments,
        total_onions=total_onions,
        total_fresh=total_fresh,
        total_defected=total_defected,
        total_inspection=total_inspection
    )


@app.route("/farmer/login", methods=["POST"])
def farmer_login():
    farmer_id = request.form.get("farmer_id", "").strip()
    pin = request.form.get("pin", "").strip()

    if not farmer_id or not pin:
        return render_template(
            "farmer.html",
            logged_in=False,
            error="Enter your Farmer ID and PIN."
        )

    if not pin.isdigit() or len(pin) != 6:
        return render_template(
            "farmer.html",
            logged_in=False,
            error="PIN must contain exactly 6 digits."
        )

    farmer_record = get_farmer(farmer_id)

    if not farmer_record:
        return render_template(
            "farmer.html",
            logged_in=False,
            error="Invalid Farmer ID or PIN."
        )

    locked_until = farmer_record["locked_until"] or ""

    if locked_until:
        try:
            lock_time = datetime.fromisoformat(locked_until)

            if datetime.now() < lock_time:
                remaining = max(
                    1,
                    int(
                        (lock_time - datetime.now()).total_seconds()
                        / 60
                    ) + 1
                )

                return render_template(
                    "farmer.html",
                    logged_in=False,
                    error=(
                        f"Too many incorrect attempts. "
                        f"Try again after {remaining} minutes."
                    )
                )
        except ValueError:
            pass

    pin_hash = farmer_record["pin_hash"] or ""

    if not pin_hash:
        return render_template(
            "farmer.html",
            logged_in=False,
            error=(
                "Your PIN has not been set. "
                "Please contact the procurement officer."
            )
        )

    if not check_password_hash(pin_hash, pin):
        attempts = int(farmer_record["failed_attempts"] or 0) + 1

        if attempts >= PIN_MAX_ATTEMPTS:
            lock_time = (
                datetime.now()
                + timedelta(minutes=PIN_LOCK_MINUTES)
            ).isoformat()

            with get_db() as connection:
                connection.execute("""
                    UPDATE farmers
                    SET failed_attempts = 0,
                        locked_until = ?
                    WHERE farmer_id = ?
                """, (lock_time, farmer_id))

            error = (
                "Too many incorrect attempts. "
                "Your login is locked for 15 minutes."
            )

        else:
            with get_db() as connection:
                connection.execute("""
                    UPDATE farmers
                    SET failed_attempts = ?
                    WHERE farmer_id = ?
                """, (attempts, farmer_id))

            error = "Invalid Farmer ID or PIN."

        return render_template(
            "farmer.html",
            logged_in=False,
            error=error
        )

    with get_db() as connection:
        connection.execute("""
            UPDATE farmers
            SET failed_attempts = 0,
                locked_until = ''
            WHERE farmer_id = ?
        """, (farmer_id,))

    session.clear()
    session["role"] = "farmer"
    session["farmer_id"] = farmer_id
    session.permanent = True

    return redirect(url_for("farmer"))


@app.route("/farmer/logout", methods=["POST"])
@login_required("farmer")
def farmer_logout():
    session.clear()
    return redirect(url_for("farmer"))


@app.route("/farmer/download/<int:assessment_id>")
@login_required("farmer")
def farmer_download(assessment_id):
    assessment = get_assessment(assessment_id)

    if (
        not assessment
        or assessment["farmer_id"] != session.get("farmer_id")
    ):
        abort(404)

    pdf_buffer = create_assessment_pdf(assessment)

    response = make_response(pdf_buffer.getvalue())
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = (
        f"attachment; filename=AgriQuality_Report_{assessment_id}.pdf"
    )

    return response

@app.route("/officer/records")
@login_required("officer")
def officer_records():
    conn = get_db()
    assessments = conn.execute(
        "SELECT * FROM assessments ORDER BY id DESC"
    ).fetchall()
    conn.close()

    return render_template(
        "records.html",
        assessments=assessments
    )
@app.route("/performance")
@login_required("officer")
def performance():
    metrics = {}
    classifier_metrics = {}

    metrics_path = os.path.join(BASE_DIR, "model_metrics.json")
    classifier_metrics_path = os.path.join(
        BASE_DIR,
        "classifier_metrics.json"
    )

    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as file:
            metrics = json.load(file)

    if os.path.exists(classifier_metrics_path):
        with open(classifier_metrics_path, "r") as file:
            classifier_metrics = json.load(file)

    return render_template(
        "performance.html",
        metrics=metrics,
        classifier_metrics=classifier_metrics
    )


@app.route("/api/health")
def api_health():
    return jsonify({
        "status": "healthy",
        "detection_classes": detector.names,
        "quality_classes": QUALITY_CLASSES
    })


@app.route("/api/analyze", methods=["POST"])
@login_required("officer")
def api_analyze():
    try:
        uploaded_file = request.files.get("image")

        image = process_uploaded_image(uploaded_file)
        result = analyze_onion_image(image)

        return jsonify({
            "status": "success",
            "total": result["total"],
            "fresh": result["fresh"],
            "defected": result["defected"],
            "healthy": result["healthy"],
            "damaged": result["damaged"],
            "rotten": result["rotten"],
            "sprouted": result["sprouted"],
            "needs_inspection": result["needs_inspection"],
            "counts": result["counts"],
            "predictions": result["predictions"],
            "annotated_image": result["annotated_image"]
        })

    except ValueError as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:
        app.logger.exception("Image analysis failed")
        return jsonify({
            "status": "error",
            "message": "Image analysis failed. Please try again."
        }), 500


@app.route("/result", methods=["POST"])
@login_required("officer")
def result():
    try:
        farmer_id = request.form.get("farmer_id", "").strip()
        procurement_center = request.form.get(
            "procurement_center", ""
        ).strip()
        batch_id = request.form.get("batch_id", "").strip()

        farmer_record = get_farmer(farmer_id)

        if not farmer_record:
            return (
                "Farmer ID is not registered or is inactive. "
                "Please register the farmer first.",
                400
            )

        uploaded_file = request.files.get("image")

        image = process_uploaded_image(uploaded_file)
        analysis = analyze_onion_image(image)

        original_filename, annotated_filename = save_images(
            image,
            analysis["annotated"]
        )

        assessment_id = save_assessment(
            farmer_record["farmer_name"],
            farmer_id,
            procurement_center,
            batch_id,
            analysis,
            original_filename,
            annotated_filename
        )

        return render_template(
            "result.html",
            result=analysis,
            assessment=analysis,
            assessment_id=assessment_id,
            message="Assessment completed successfully!",
            farmer_name=farmer_record["farmer_name"],
            farmer_id=farmer_id,
            procurement_center=procurement_center,
            batch_id=batch_id,
            assessment_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total=analysis["total"],
            counts=analysis["counts"],
            inspection_required_count=analysis["needs_inspection"],
            detection_image=url_for(
                "uploaded_file",
                filename=annotated_filename
            ),
            detections=analysis["predictions"],
            original_filename=original_filename,
            annotated_filename=annotated_filename
        )
    except ValueError as error:
        return str(error), 400

    except Exception:
        app.logger.exception("Assessment failed")
        return "Assessment failed. Please try again.", 500


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    if session.get("role") not in ("officer", "farmer"):
        abort(403)

    if session.get("role") == "farmer":
        farmer_id = session.get("farmer_id")

        with get_db() as connection:
            owned_file = connection.execute("""
                SELECT id
                FROM assessments
                WHERE farmer_id = ?
                AND (
                    filename = ?
                    OR annotated_filename = ?
                )
            """, (
                farmer_id,
                filename,
                filename
            )).fetchone()

        if not owned_file:
            abort(403)

    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )


@app.errorhandler(413)
def file_too_large(error):
    return "Image size must be 10 MB or less.", 413


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
