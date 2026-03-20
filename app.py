import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go 
from ultralytics import YOLO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Spacer, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from datetime import datetime
import io
import os

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="AI Fruit Quality Detector",
    layout="centered"
)
# --------------------------------------------------
# UI STYLE (Professional Dark Blue Theme)
# --------------------------------------------------
st.markdown("""
<style>

/* Main App Background */
.stApp {
    background: linear-gradient(135deg,#0f172a,#1e293b);
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background-color:#111827;
}

/* Sidebar Text */
section[data-testid="stSidebar"] *{
    color:#e5e7eb;
}

/* Sidebar radio buttons */
div[role="radiogroup"] label{
    background-color:#1f2937;
    padding:8px;
    border-radius:8px;
    margin-bottom:6px;
}

/* Buttons */
.stButton>button{
    background-color:#2563eb;
    color:white;
    border-radius:8px;
    height:3em;
    border:none;
}

.stButton>button:hover{
    background-color:#1d4ed8;
}

/* Metric Cards */
div[data-testid="metric-container"]{
    background-color:#1e293b;
    border-radius:10px;
    padding:15px;
    border:1px solid #334155;
}

/* Hero Card */
.hero-card{
    background:#1e293b;
    padding:40px;
    border-radius:16px;
    text-align:center;
    border:1px solid #334155;
    box-shadow:0px 8px 20px rgba(0,0,0,0.4);
    margin-bottom:30px;
}

/* Hero Title */
.hero-title{
font-size:34px;
font-weight:600;
color:#f1f5f9;
}

/* Hero Subtitle */
.hero-subtitle{
    color:#94a3b8;
    font-size:18px;
    margin-top:10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# --------------------------------------------------
# DATA & CONSTANTS
# --------------------------------------------------
REAL_FRUITS = {"apple", "banana", "orange", "mango", "papaya", "lemon", "pineapple", "grape", "pear", "kiwi", "watermelon"}

FRUIT_FACTS = {
    "Apple": "Apples are high in fiber and Vitamin C, great for heart health.",
    "Banana": "Rich in potassium, bananas are perfect for quick energy.",
    "Orange": "Oranges provide over 100% of your daily Vitamin C needs.",
    "Papaya": "Contains papain, an enzyme that aids digestion.",
    "Mango": "Mangoes are packed with over 20 different vitamins.",
    "Lemon": "Lemons are highly acidic but alkalizing for the body, great for detox."
}

NUTRITION = {
    "Apple": {"Calories": 52, "Carbs": 14, "Fiber": 2.4, "Vit C": 4.6, "Sugar": 10},
    "Banana": {"Calories": 89, "Carbs": 23, "Fiber": 2.6, "Vit C": 8.7, "Sugar": 12},
    "Orange": {"Calories": 47, "Carbs": 12, "Fiber": 2.4, "Vit C": 53, "Sugar": 9},
    "Papaya": {"Calories": 43, "Carbs": 11, "Fiber": 1.7, "Vit C": 61, "Sugar": 8},
    "Mango": {"Calories": 60, "Carbs": 15, "Fiber": 1.6, "Vit C": 36, "Sugar": 14},
    "Lemon": {"Calories": 29, "Carbs": 9, "Fiber": 2.8, "Vit C": 53, "Sugar": 2.5}
}

DISEASE_DIET = {
    "Diabetes": {"Recommended": ["Apple", "Orange", "Papaya"], "Avoid": ["Mango", "Grapes", "Pineapple"], "Reason": "Avoid high-sugar fruits."},
    "Hypertension (High BP)": {"Recommended": ["Banana", "Lemon", "Watermelon"], "Avoid": ["Canned Fruits"], "Reason": "Potassium lowers BP."},
    "Anemia (Low Iron)": {"Recommended": ["Lemon", "Orange", "Mango"], "Avoid": ["Excessive Tea"], "Reason": "Vit C helps iron absorption."},
    "Weight Loss": {"Recommended": ["Apple", "Watermelon", "Lemon"], "Avoid": ["Banana", "Mango"], "Reason": "Focus on low calorie density."},
    "High Cholesterol": {"Recommended": ["Apple", "Orange", "Pear"], "Avoid": ["Coconut"], "Reason": "Fiber lowers LDL."},
    "Skin Health": {"Recommended": ["Mango", "Kiwi", "Orange"], "Avoid": ["Sugary Syrups"], "Reason": "Antioxidants boost collagen."},
    "Constipation": {"Recommended": ["Papaya", "Apple", "Pear"], "Avoid": ["Unripe Bananas"], "Reason": "Natural laxative effects."}
}

HEALTH_GUIDE = [
    ["Good for", "Kids, fitness, immunity, digestion"],
    ["Moderation", "Diabetes, weight-loss diets"],
    ["Avoid / Limit", "Severe acidity, kidney patients"],
    ["Daily intake", "1 medium fruit per day"]
]

# --------------------------------------------------
# HELPERS
# --------------------------------------------------
def estimate_storage_days(score):
    if score >= 90: return "6–7 days"
    elif score >= 75: return "4–5 days"
    elif score >= 60: return "2–3 days"
    else: return "Consume immediately"

# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "captured_image" not in st.session_state:
    st.session_state.captured_image = None
if "camera_enabled" not in st.session_state:
    st.session_state.camera_enabled = False
if "current_page" not in st.session_state:
    st.session_state.current_page = "📷 Detection"
# --------------------------------------------------
# HERO TITLE
# --------------------------------------------------
st.markdown("""
<div class="hero-card">
<div class="hero-title">🥗📊 Smart Fruit Quality & Nutrition Analyzer</div>
<div class="hero-subtitle">
Smart Fruit Detection • Freshness Analysis • Nutrition Insights • Health Recommendations
</div>
</div>
""", unsafe_allow_html=True)
# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
st.sidebar.title("Navigation")
selected_page = st.sidebar.radio("Select Page", ["📷 Detection", "🥗 Nutrition", "🩺 Diet & Diseases", "📄 Report"])

if selected_page != st.session_state.current_page:
    st.session_state.camera_enabled = False
    st.session_state.current_page = selected_page
    st.rerun()

# --------------------------------------------------
# TAB 1 : DETECTION
# --------------------------------------------------
if selected_page == "📷 Detection":
    st.title("📷 Fruit Quality Detector")
    if st.session_state.captured_image is not None:
        st.image(st.session_state.captured_image, caption="Current Scanned Fruit", use_container_width=True)
        if st.session_state.result:
            res = st.session_state.result
            col1, col2, col3 = st.columns(3)
            col1.metric("Freshness", f"{res['freshness']}/100")
            col2.metric("Fruit", res['fruit'])
            col3.metric("Status", res['status'])
            # --------------------------------------------------
            # FRESHNESS GAUGE GRAPH
            # --------------------------------------------------

            freshness_score = res['freshness']

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=freshness_score,
                title={'text': "Fruit Freshness Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "green"},
                    'steps': [
                        {'range': [0, 40], 'color': "red"},
                        {'range': [40, 70], 'color': "orange"},
                        {'range': [70, 100], 'color': "green"}
                    ]
                }
            ))

            st.plotly_chart(fig, use_container_width=True)
            
            
            st.info(f"📅 **Estimated Storage Life:** {res['storage']}")
        if st.button("🔄 Scan New Fruit"):
            st.session_state.captured_image = None
            st.session_state.result = None
            st.session_state.camera_enabled = True
            st.rerun()
    elif not st.session_state.camera_enabled:
        if st.button("📸 Open Camera"):
            st.session_state.camera_enabled = True
            st.rerun()
    else:
        img_file = st.camera_input("Capture Fruit Image")
        if st.button("❌ Close Camera"):
            st.session_state.camera_enabled = False
            st.rerun()
        if img_file:
            image = Image.open(img_file).convert("RGB")
            img = np.array(image)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            results = model(img_bgr, verbose=False)
            detected_fruits = []
            for r in results:
                for box in r.boxes:
                    label = r.names[int(box.cls[0])].lower()
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    if label in REAL_FRUITS:
                        detected_fruits.append((label.capitalize(), conf, (x1, y1, x2, y2)))
            if detected_fruits:
                fruit, conf, (x1, y1, x2, y2) = max(detected_fruits, key=lambda x: x[1])
                freshness = int(80 + conf * 20)
                storage = estimate_storage_days(freshness)
                quality_status = "Good to eat ✅" if freshness >= 70 else "Not recommended ⚠️"
                status_color = (0, 255, 0) if freshness >= 70 else (0, 0, 255)
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), status_color, 4)
                cv2.putText(img_bgr, f"{fruit}: {freshness}%", (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
                st.session_state.captured_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                st.session_state.result = {"fruit": fruit, "freshness": freshness, "status": quality_status, "storage": storage, "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                st.session_state.camera_enabled = False
                st.rerun()
            else: st.warning("No fruit detected.")

# --------------------------------------------------
# TAB 2 : NUTRITION
# --------------------------------------------------
elif selected_page == "🥗 Nutrition":
    st.title("🥗 Nutritional Analysis")
    if st.session_state.result:
        fruit = st.session_state.result['fruit']
        st.subheader(f"Nutrition for {fruit}")
        if fruit in NUTRITION:
            df_nutri = pd.DataFrame(NUTRITION[fruit].items(), columns=["Nutrient", "Value"])
            st.plotly_chart(px.bar(df_nutri, x="Nutrient", y="Value", color="Nutrient", text_auto=True), use_container_width=True)
            st.table(df_nutri)
        st.subheader("🩺 Health Suggestions")
        st.table(pd.DataFrame(HEALTH_GUIDE, columns=["Category", "Guidance"]))
    else: st.info("Capture a fruit first!")

# --------------------------------------------------
# TAB 3 : DIET & DISEASES
# --------------------------------------------------
elif selected_page == "🩺 Diet & Diseases":
    st.title("🩺 Diet & Disease Recommendations")
    selected_disease = st.selectbox("Select a Health Condition:", list(DISEASE_DIET.keys()))
    if selected_disease:
        data = DISEASE_DIET[selected_disease]
        st.subheader(f"✅ Recommended Fruits for {selected_disease}")
        cols = st.columns(len(data["Recommended"]))
        for i, f in enumerate(data["Recommended"]):
            with cols[i]: st.success(f"**{f}**")
        st.subheader(f"❌ Fruits to Avoid / Limit")
        cols_avoid = st.columns(len(data["Avoid"]))
        for i, f in enumerate(data["Avoid"]):
            with cols_avoid[i]: st.error(f"**{f}**")
        st.info(f"💡 **Why?** {data['Reason']}")

# --------------------------------------------------
# TAB 4 : REPORT (UPDATED: NO CLINICAL TABLE & NO DISCLAIMER)
# --------------------------------------------------
elif selected_page == "📄 Report":
    st.title("📄 Analysis Report")
    res = st.session_state.result
    if res:
        st.success("✅ Report is ready for download")
        st.write(f"**Selected Fruit:** {res['fruit']}")
        st.write(f"**Scan Timestamp:** {res['date']}")
        
        if st.button("📩 Download PDF Report"):
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer)
            styles = getSampleStyleSheet()
            elements = []

            # 1. Report Header
            elements.append(Paragraph(f"Fruit Quality & Nutritional Intelligence Report", styles['Title']))
            elements.append(Spacer(1, 20))

            # 2. Identification Summary
            elements.append(Paragraph("1. Identification & Quality Summary", styles['Heading2']))
            summary_data = [
                ["Parameter", "Observation"],
                ["Fruit Identified", res['fruit']],
                ["Freshness Score", f"{res['freshness']}%"],
                ["Current Status", res['status']],
                ["Expected Shelf Life", res['storage']],
                ["Timestamp", res['date']]
            ]
            summary_table = Table(summary_data, colWidths=[180, 220])
            summary_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('PADDING', (0, 0), (-1, -1), 6)
            ]))
            elements.append(summary_table)
            elements.append(Spacer(1, 20))

            # 3. Detailed Nutrition
            if res['fruit'] in NUTRITION:
                elements.append(Paragraph("2. Nutritional Breakdown (per 100g)", styles['Heading2']))
                nutri_data = [["Nutrient Component", "Measured Value"]]
                for key, val in NUTRITION[res['fruit']].items():
                    nutri_data.append([key, str(val)])
                
                nutri_table = Table(nutri_data, colWidths=[180, 220])
                nutri_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkgreen),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('PADDING', (0, 0), (-1, -1), 6)
                ]))
                elements.append(nutri_table)
                elements.append(Spacer(1, 20))

            doc.build(elements)
            st.download_button(label="⬇ Save Final PDF Report", data=buffer.getvalue(), file_name=f"Fruit_Report_{res['fruit']}.pdf", mime="application/pdf")
    else:
        st.info("No scan data found. Please capture a fruit in the 'Detection' tab first.")