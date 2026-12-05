import streamlit as st
import requests
from PIL import Image
import numpy as np
import sqlite3
import pandas as pd
import os
import base64
from datetime import datetime
from io import BytesIO

API_URL = "http://127.0.0.1:5000/api/analyze"
DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "agriquality_history.db"
)

st.set_page_config(
    page_title="AgriQuality AI",
    page_icon="🧅",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #f5f7f2;
}
[data-testid="stSidebar"] {
    background-color: #183b2b;
}
[data-testid="stSidebar"] * {
    color: white;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #183b2b;
}
.subtitle {
    color: #68766b;
    font-size: 16px;
}
.section-title {
    font-size: 24px;
    font-weight: 700;
    color: #183b2b;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e1e8df;
}
.stButton button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


def initialize_database():
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            filename TEXT NOT NULL,
            fresh INTEGER NOT NULL,
            defected INTEGER NOT NULL,
            total INTEGER NOT NULL,
            farmer_name TEXT DEFAULT '',
            farmer_id TEXT DEFAULT '',
            procurement_center TEXT DEFAULT '',
            batch_id TEXT DEFAULT ''
        )
    """)

    existing_columns = {
        row[1] for row in connection.execute(
            "PRAGMA table_info(assessments)"
        ).fetchall()
    }

    new_columns = {
        "farmer_name": "TEXT DEFAULT ''",
        "farmer_id": "TEXT DEFAULT ''",
        "procurement_center": "TEXT DEFAULT ''",
        "batch_id": "TEXT DEFAULT ''"
    }

    for column, data_type in new_columns.items():
        if column not in existing_columns:
            connection.execute(
                f"ALTER TABLE assessments ADD COLUMN {column} {data_type}"
            )

    connection.commit()
    connection.close()


def save_assessment(assessment):
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        INSERT INTO assessments (
            date, filename, fresh, defected, total,
            farmer_name, farmer_id, procurement_center, batch_id
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        assessment["date"],
        assessment["filename"],
        assessment["fresh"],
        assessment["defected"],
        assessment["total"],
        assessment.get("farmer_name", ""),
        assessment.get("farmer_id", ""),
        assessment.get("procurement_center", ""),
        assessment.get("batch_id", "")
    ))

    connection.commit()
    connection.close()


def load_assessments():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    rows = connection.execute("""
        SELECT
            id, date, filename, fresh, defected, total,
            farmer_name, farmer_id, procurement_center, batch_id
        FROM assessments
        ORDER BY id DESC
    """).fetchall()

    connection.close()
    return [dict(row) for row in rows]


def clear_database():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("DELETE FROM assessments")
    connection.commit()
    connection.close()


def navigate_to(page_name):
    st.session_state.navigation = page_name


def get_counts(response_data):
    counts = response_data.get("counts", {})

    fresh = int(counts.get("FRESH_ONION", 0))
    defected = int(counts.get("DEFECTED_ONION", 0))

    if fresh == 0 and defected == 0:
        detections = response_data.get("detections", [])

        for detection in detections:
            class_name = str(
                detection.get(
                    "class_name",
                    detection.get("class", detection.get("name", ""))
                )
            ).upper()

            if class_name == "FRESH_ONION":
                fresh += 1
            elif class_name == "DEFECTED_ONION":
                defected += 1

    return fresh, defected


initialize_database()

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

if "navigation" not in st.session_state:
    st.session_state.navigation = "Dashboard"

st.session_state.history = load_assessments()


with st.sidebar:
    st.markdown("## 🧅 AgriQuality AI")
    st.caption("Onion Quality Assessment")
    st.divider()

    st.radio(
        "Navigation",
        [
            "Dashboard",
            "New Assessment",
            "Assessment History",
            "Quality Reports",
            "About Project"
        ],
        key="navigation"
    )

    st.divider()
    st.caption("AI-Based Onion Quality Detection")
    st.caption("Freshness • Defect Detection")


page = st.session_state.navigation


if page == "Dashboard":
    st.markdown(
        '<div class="main-title">Welcome to AgriQuality AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">AI-powered onion quality assessment and digital grading support.</div>',
        unsafe_allow_html=True
    )

    total_assessments = len(st.session_state.history)
    total_fresh = sum(int(item["fresh"]) for item in st.session_state.history)
    total_defected = sum(int(item["defected"]) for item in st.session_state.history)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Assessments", total_assessments)
    col2.metric("Fresh Onions Detected", total_fresh)
    col3.metric("Defected Onions Detected", total_defected)

    st.write("")
    st.markdown(
        '<div class="section-title">Quality Assessment</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Upload an onion image and let the AI model identify fresh and defective onions."
    )

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("### 🧅 New Assessment")
        st.write("Analyze a single onion or multiple onions in one image.")
        st.button(
            "Start New Assessment",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("New Assessment",)
        )

    with col2:
        st.markdown("### 📊 Assessment History")
        st.write("View the results of your previous image assessments.")
        st.button(
            "View History",
            use_container_width=True,
            on_click=navigate_to,
            args=("Assessment History",)
        )

    st.info(
        "Current model classes: FRESH_ONION and DEFECTED_ONION. "
        "The model does not provide official Grade A, Grade B, or Grade C certification."
    )


elif page == "New Assessment":
    st.markdown(
        '<div class="main-title">New Quality Assessment</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Upload an onion image to analyze its quality.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an onion image",
        type=["jpg", "jpeg", "png"],
        key="onion_upload"
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image_array = np.array(image)

        st.markdown("### Uploaded Image")
        st.image(image_array, use_container_width=True)

        if st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True
        ):
            try:
                with st.spinner("Sending image to Flask AI backend..."):
                    response = requests.post(
                        API_URL,
                        files={
                            "image": (
                                uploaded_file.name,
                                image_bytes,
                                uploaded_file.type
                            )
                        },
                        timeout=180
                    )

                try:
                    response_data = response.json()
                except ValueError:
                    st.error("Flask returned an invalid response. Check Terminal 1.")
                    st.stop()

                if response.status_code != 200:
                    st.error(
                        response_data.get(
                            "message",
                            "Image analysis failed."
                        )
                    )
                    st.stop()

                if response_data.get("status") != "success":
                    st.error(
                        response_data.get(
                            "message",
                            "Unable to analyze the image."
                        )
                    )
                    st.stop()

                fresh_count, defected_count = get_counts(response_data)
                total_count = int(
                    response_data.get(
                        "total",
                        fresh_count + defected_count
                    )
                )

                annotated_image_value = response_data.get("annotated_image")

                if not annotated_image_value:
                    st.error("The Flask response did not include an annotated image.")
                    st.stop()

                annotated_bytes = base64.b64decode(annotated_image_value)
                annotated_image = Image.open(
                    BytesIO(annotated_bytes)
                ).convert("RGB")

                annotated_array = np.array(annotated_image)

                assessment = {
                    "date": datetime.now().strftime("%d-%m-%Y %H:%M"),
                    "filename": uploaded_file.name,
                    "fresh": fresh_count,
                    "defected": defected_count,
                    "total": total_count,
                    "farmer_name": "",
                    "farmer_id": "",
                    "procurement_center": "",
                    "batch_id": ""
                }

                save_assessment(assessment)
                st.session_state.history = load_assessments()

                st.session_state.latest_result = {
                    "image": annotated_array,
                    "assessment": assessment,
                    "message": response_data.get("message", "")
                }

                st.success("Image analysis completed and saved to history.")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to Flask. Make sure app.py is running "
                    "in the other PyCharm terminal."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "The analysis took too long. Please try again."
                )

            except Exception as error:
                st.error("Image analysis failed.")
                st.code(str(error))

        latest_result = st.session_state.latest_result

        if (
            latest_result is not None
            and latest_result["assessment"]["filename"] == uploaded_file.name
        ):
            assessment = latest_result["assessment"]

            st.write("")
            st.markdown("### Detection Result")

            st.image(
                latest_result["image"],
                caption="AI Detection Output",
                use_container_width=True
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Onions", assessment["total"])
            col2.metric("Fresh Onions", assessment["fresh"])
            col3.metric("Defected Onions", assessment["defected"])

            if assessment["total"] == 0:
                st.warning(
                    "No onions were detected. Please try another image."
                )
            elif assessment["defected"] > 0:
                st.warning(
                    "Defected onions were detected in the image."
                )
            else:
                st.success(
                    "The detected onions were classified as fresh."
                )

            st.caption(
                "Predictions are based on the current trained model "
                "and may require further validation."
            )

    else:
        st.info("Upload an image to begin the quality assessment.")


elif page == "Assessment History":
    st.markdown(
        '<div class="main-title">Assessment History</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Officer Portal and Streamlit assessment records.</div>',
        unsafe_allow_html=True
    )

    if st.button("Refresh History"):
        st.session_state.history = load_assessments()
        st.rerun()

    history = st.session_state.history

    if not history:
        st.info("No assessments have been completed yet.")
    else:
        history_data = []

        for item in history:
            history_data.append({
                "Farmer Name": item.get("farmer_name", "") or "-",
                "Farmer ID": item.get("farmer_id", "") or "-",
                "Procurement Center": item.get("procurement_center", "") or "-",
                "Batch Number": item.get("batch_id", "") or "-",
                "Image Name": item["filename"],
                "Assessment Date": item["date"],
                "Total Onions": item["total"],
                "Fresh Onions": item["fresh"],
                "Defected Onions": item["defected"]
            })

        history_df = pd.DataFrame(history_data)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.write("")

        if st.button("Clear Assessment History"):
            clear_database()
            st.session_state.history = []
            st.session_state.latest_result = None
            st.rerun()


elif page == "Quality Reports":
    st.markdown(
        '<div class="main-title">Quality Reports</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Summary of onion quality assessments.</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.history

    total_assessments = len(history)
    total_fresh = sum(int(item["fresh"]) for item in history)
    total_defected = sum(int(item["defected"]) for item in history)
    total_onions = total_fresh + total_defected

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Assessments", total_assessments)
    col2.metric("Total Onions", total_onions)
    col3.metric("Fresh Onions", total_fresh)
    col4.metric("Defected Onions", total_defected)

    st.write("")
    st.markdown("### Onion Quality Distribution")

    if total_onions > 0:
        chart_data = pd.DataFrame({
            "Category": ["Fresh Onions", "Defected Onions"],
            "Count": [total_fresh, total_defected]
        })

        st.bar_chart(
            chart_data,
            x="Category",
            y="Count"
        )

        fresh_percentage = total_fresh / total_onions * 100
        defected_percentage = total_defected / total_onions * 100

        col1, col2 = st.columns(2)
        col1.metric(
            "Fresh Onion Percentage",
            f"{fresh_percentage:.2f}%"
        )
        col2.metric(
            "Defected Onion Percentage",
            f"{defected_percentage:.2f}%"
        )
    else:
        st.info("Complete an assessment to generate quality reports.")

    st.write("")
    st.markdown("### Download Assessment Report")

    if history:
        report_data = []

        for item in history:
            report_data.append({
                "Farmer Name": item.get("farmer_name", ""),
                "Farmer ID": item.get("farmer_id", ""),
                "Procurement Center": item.get("procurement_center", ""),
                "Batch Number": item.get("batch_id", ""),
                "Image Name": item["filename"],
                "Assessment Date": item["date"],
                "Total Onions": item["total"],
                "Fresh Onions": item["fresh"],
                "Defected Onions": item["defected"]
            })

        report_df = pd.DataFrame(report_data)
        csv_data = report_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Report as CSV",
            data=csv_data,
            file_name="AgriQualityAI_Report.csv",
            mime="text/csv"
        )
    else:
        st.info("No assessment history available to download.")


elif page == "About Project":
    st.markdown(
        '<div class="main-title">About AgriQuality AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    AgriQuality AI is an AI-based onion quality assessment system.

    The system uses a trained YOLO object detection model to detect onions
    and classify them into two categories:
    """)

    st.markdown("""
    - **FRESH_ONION** – Onion classified as fresh by the model
    - **DEFECTED_ONION** – Onion classified as defective by the model
    """)

    st.write("""
    The system is designed to support agricultural quality assessment
    by reducing manual inspection effort.

    This project is a prototype. Its predictions should be validated
    before using them for commercial grading or quality certification.
    """)
