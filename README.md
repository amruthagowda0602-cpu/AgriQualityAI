# AgriQualityAI

**AI-Based Onion Quality Assessment System using Deep Learning and YOLO.**

## Project Overview

AgriQualityAI is an AI-powered system designed to assess onion quality using computer vision and deep learning techniques.

It detects fresh and defective onions and classifies onion quality into four categories.

## Main Features

- Fresh and defective onion detection
- Four-class onion quality classification
- Healthy, Damaged, Rotten and Sprouted categories
- Farmer Portal
- Officer Portal
- Government Portal
- Image upload and camera-based assessment
- Assessment history
- PDF report generation
- Model performance dashboard

## Technologies Used

- Python
- Flask
- YOLO
- PyTorch
- OpenCV
- NumPy
- SQLite
- HTML, CSS and JavaScript

## Datasets and Models

The repository contains:

- Onion detection dataset
- Four-class onion classification dataset
- VegQual dataset
- Real-world onion images
- Trained deep learning models
- Dataset ZIP files stored using Git LFS

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/amruthagowda0602-cpu/AgriQualityAI.git
cd AgriQualityAI
```

### 2. Install Git LFS

Download Git LFS from https://git-lfs.com/

Then run:

```bash
git lfs install
git lfs pull
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

Open your browser:

http://127.0.0.1:5000/

## Project Structure

- `app.py` – Main Flask application
- `templates/` – HTML templates
- `static/` – CSS, JavaScript and images
- `onion_only_dataset/` – Onion detection dataset
- `onion_classification/` – Four-class classification dataset
- `four_class_dataset/` – Classification dataset source
- `VegQual_dataset/` – VegQual dataset
- `real_world_crops/` – Real-world onion images
- `classification_runs/` – Classification training outputs
- `requirements.txt` – Python dependencies

## GitHub Repository

https://github.com/amruthagowda0602-cpu/AgriQualityAI
