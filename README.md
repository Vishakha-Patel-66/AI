# 🥗 AI Fruit Quality & Nutrition Analyzer

## 📌 Overview
This project is an AI-powered web application that detects fruits using YOLOv8, analyzes their freshness, and provides detailed nutritional insights along with health recommendations.

It helps users make better food choices and reduce food waste.

---

## 🚀 Features
- 🍎 Real-time Fruit Detection using YOLOv8
- 📊 Freshness Score with visualization (Gauge Chart)
- 🥗 Nutrition Analysis (per 100g)
- 🩺 Disease-based Diet Recommendations
- 📈 Interactive Charts using Plotly
- 📄 PDF Report Generation

---

## 🛠️ Technologies Used
- Python
- Streamlit
- OpenCV
- YOLOv8 (Ultralytics)
- Pandas
- NumPy
- Plotly
- ReportLab

---


---



## Requirements

Make sure the following files are in the same folder:

app.py

quality_model.keras

yolov8n.pt

class_names.txt

requirements.txt

You must have Python 3.9 or above installed.

## ▶️ How to Run the Project

Open Terminal / CMD inside the project folder.

(Optional) Create a virtual environment:

python -m venv venv


Activate the environment:

Windows:

venv\Scripts\activate


Mac/Linux:

source venv/bin/activate


### 1️⃣ Install dependencies

pip install -r requirements.txt


Run the Streamlit app:

streamlit run app.py


A browser window will open automatically.
Allow camera permissions, click Take Picture, and the app will:
Detect fruits
Predict their quality and give the freshness score with its nutrition , diet & diseases Recommendations.
Display confidence and shelf-life information


## 🎯 Project Objective
The main objective of this project is to:
- Detect fruits using AI
- Analyze freshness automatically
- Provide nutritional and health insights
- Help users make healthy diet decisions


## Common Issues

Model not found
Ensure the .keras, .pt, and .txt files are in the same folder as app.py.

Camera not working
Use Chrome and ensure camera access is allowed.

Package errors
Install YOLO manually:

pip install ultralytics

### Make sure you have the following versions

streamlit

tensorflow==2.15.0

keras==3.0.5

opencv-python-headless==4.8.1.78

numpy

Pillow

ultralytics


Slow performance:
YOLO may take a few seconds depending on your hardware.
