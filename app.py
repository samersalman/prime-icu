"""
PRIME-ICU Score
Presentation Risk Index for Monitoring and Escalation to ICU
"""

import math
import streamlit as st
import pandas as pd
from collections import OrderedDict

st.set_page_config(page_title="PRIME-ICU Score", layout="wide")
st.title("PRIME-ICU Score")

with st.expander("About the PRIME-ICU Score", expanded=False):
    st.markdown(
        "The **Presentation Risk Index for Monitoring and Escalation to ICU (PRIME-ICU)** "
        "is a bedside predictive tool for ICU admission in trauma patients.\n\n"
        "It produces a score from **1\u201310** using patient demographics, vital signs, "
        "transport details, and mechanism of injury. Higher scores indicate greater risk "
        "of ICU admission.\n\n"
        "**How to use:** Fill in the fields below, click **Calculate**, and review the "
        "score, risk level, and component breakdown."
    )

# --- Risk Levels ---
RISK_LEVELS = [
    {"max_score": 3, "label": "Low Risk", "color": "green", "icu_admission_pct": 5.7},
    {"max_score": 5, "label": "Moderate Risk", "color": "orange", "icu_admission_pct": 25.8},
    {"max_score": 6, "label": "High Risk", "color": "red", "icu_admission_pct": 59.5},
    {"max_score": 10, "label": "Highest Risk", "color": "red", "icu_admission_pct": 81.4},
]

# --- Variable Definitions ---
VARIABLES = [
    # Demographics
    {"name": "age", "label": "Age (years)", "type": "continuous",
     "min": 0, "max": 120, "step": 1, "default": 50, "group": "Demographics"},
    {"name": "sex", "label": "Sex", "type": "categorical",
     "options": ["Male", "Female"], "group": "Demographics"},
    {"name": "height_in", "label": "Height (inches)", "type": "continuous",
     "min": 36, "max": 96, "step": 1, "default": 68, "group": "Demographics"},
    {"name": "weight_lb", "label": "Weight (lbs)", "type": "continuous",
     "min": 50, "max": 600, "step": 1, "default": 170, "group": "Demographics"},
    # Vitals
    {"name": "gcs", "label": "Glasgow Coma Scale (3-15)", "type": "continuous",
     "min": 3, "max": 15, "step": 1, "default": 15, "group": "Vitals"},
    {"name": "sbp", "label": "Systolic Blood Pressure (mmHg)", "type": "continuous",
     "min": 40, "max": 260, "step": 1, "default": 120, "group": "Vitals"},
    {"name": "hr", "label": "Heart Rate (bpm)", "type": "continuous",
     "min": 20, "max": 220, "step": 1, "default": 75, "group": "Vitals"},
    {"name": "rr", "label": "Respiratory Rate (breaths/min)", "type": "continuous",
     "min": 4, "max": 50, "step": 1, "default": 16, "group": "Vitals"},
    {"name": "o2_sat", "label": "Oxygen Saturation (%)", "type": "continuous",
     "min": 50.0, "max": 100.0, "step": 1.0, "default": 98.0, "group": "Vitals"},
    {"name": "temp_f", "label": "Temperature (\u00b0F)", "type": "continuous",
     "min": 90.0, "max": 110.0, "step": 0.1, "default": 98.6, "group": "Vitals"},
    # Transport
    {"name": "transport_mode", "label": "Transport Mode", "type": "categorical",
     "options": ["Ambulance", "Auto/Cab", "Police", "Air Helicopter", "Walked", "Other"],
     "group": "Transport"},
    {"name": "transferred", "label": "Transferred from Another Facility", "type": "categorical",
     "options": {"No": 0, "Yes": 1}, "group": "Transport"},
    {"name": "departure_to_hospital_min", "label": "Departure-to-Hospital (minutes)", "type": "continuous",
     "min": 0, "max": 120, "step": 1, "default": 15, "group": "Transport"},
    {"name": "time_on_scene_min", "label": "Time on Scene (minutes)", "type": "continuous",
     "min": 0, "max": 120, "step": 1, "default": 15, "group": "Transport"},
    {"name": "total_time_min", "label": "Total Time Notify-to-Hospital (minutes)", "type": "continuous",
     "min": 0, "max": 300, "step": 1, "default": 15, "group": "Transport"},
    # Mechanism
    {"name": "mechanism", "label": "Mechanism of Injury", "type": "categorical",
     "options": ["Penetrating", "Blunt", "Not Available", "Other"],
     "group": "Mechanism"},
    {"name": "industrial", "label": "Industrial Accident", "type": "categorical",
     "options": {"No": 0, "Yes": 1}, "group": "Mechanism"},
]

# --- Prediction Engine ---
def compute_prediction(inputs: dict) -> dict:
    age = float(inputs.get("age", 50))
    sex = inputs.get("sex", "Male")
    height_in = float(inputs.get("height_in", 68))
    weight_lb = float(inputs.get("weight_lb", 170))
    bmi = (weight_lb / (height_in ** 2)) * 703
    gcs = float(inputs.get("gcs", 15))
    sbp = float(inputs.get("sbp", 120))
    hr = float(inputs.get("hr", 75))
    rr = float(inputs.get("rr", 16))
    o2_sat = float(inputs.get("o2_sat", 98))
    temp_f = float(inputs.get("temp_f", 98.6))
    transport_mode = inputs.get("transport_mode", "Other")
    transferred = int(inputs.get("transferred", 0))
    departure_to_hospital = float(inputs.get("departure_to_hospital_min", 15))
    time_on_scene = float(inputs.get("time_on_scene_min", 15))
    total_time = float(inputs.get("total_time_min", 15))
    mechanism = inputs.get("mechanism", "Other")
    industrial = int(inputs.get("industrial", 0))

    components = [
        # Age
        {"label": "Age 45-64", "condition": "45 \u2264 Age \u2264 64",
         "met": 45 <= age <= 64, "raw_points": 28},
        {"label": "Age \u2265 65", "condition": "Age \u2265 65",
         "met": age >= 65, "raw_points": 72},
        # Sex
        {"label": "Male", "condition": "Sex = Male",
         "met": sex == "Male", "raw_points": 24},
        # GCS
        {"label": "GCS Severe (\u2264 8)", "condition": "GCS \u2264 8",
         "met": gcs <= 8, "raw_points": 805},
        {"label": "GCS Moderate (9-12)", "condition": "9 \u2264 GCS \u2264 12",
         "met": 9 <= gcs <= 12, "raw_points": 347},
        # BMI
        {"label": "Class III Obesity (BMI \u2265 40)", "condition": "BMI \u2265 40",
         "met": bmi >= 40, "raw_points": -84},
        # SBP
        {"label": "Hypotensive (SBP < 90)", "condition": "SBP < 90",
         "met": sbp < 90, "raw_points": 80},
        {"label": "Elevated BP (SBP 120-129)", "condition": "120 \u2264 SBP \u2264 129",
         "met": 120 <= sbp <= 129, "raw_points": -34},
        {"label": "Stage 1 HTN (SBP 130-139)", "condition": "130 \u2264 SBP \u2264 139",
         "met": 130 <= sbp <= 139, "raw_points": -37},
        {"label": "Stage 2 HTN (SBP \u2265 140)", "condition": "SBP \u2265 140",
         "met": sbp >= 140, "raw_points": -39},
        # Heart Rate
        {"label": "Tachycardic (HR \u2265 100)", "condition": "HR \u2265 100",
         "met": hr >= 100, "raw_points": 38},
        # Respiratory Rate
        {"label": "Low RR (< 12)", "condition": "RR < 12",
         "met": rr < 12, "raw_points": -49},
        {"label": "High RR (> 20)", "condition": "RR > 20",
         "met": rr > 20, "raw_points": 93},
        # O2 Sat
        {"label": "Hypoxic (O\u2082 Sat \u2264 92%)", "condition": "O\u2082 Sat \u2264 92%",
         "met": o2_sat <= 92, "raw_points": 70},
        # Temperature
        {"label": "Hypothermia (< 95\u00b0F)", "condition": "Temp < 95\u00b0F",
         "met": temp_f < 95, "raw_points": 104},
        {"label": "Low Grade Fever (99.1-100.4\u00b0F)", "condition": "99.1 \u2264 Temp \u2264 100.4\u00b0F",
         "met": 99.1 <= temp_f <= 100.4, "raw_points": -19},
        {"label": "High Grade Fever (> 102.2\u00b0F)", "condition": "Temp > 102.2\u00b0F",
         "met": temp_f > 102.2, "raw_points": 40},
        # Transport Mode
        {"label": "Ambulance Transport", "condition": "Transport = Ambulance",
         "met": transport_mode == "Ambulance", "raw_points": 208},
        {"label": "Auto/Cab Transport", "condition": "Transport = Auto/Cab",
         "met": transport_mode == "Auto/Cab", "raw_points": -27},
        {"label": "Police Transport", "condition": "Transport = Police",
         "met": transport_mode == "Police", "raw_points": -39},
        {"label": "Air Helicopter Transport", "condition": "Transport = Air Helicopter",
         "met": transport_mode == "Air Helicopter", "raw_points": 154},
        {"label": "Walked In", "condition": "Transport = Walked",
         "met": transport_mode == "Walked", "raw_points": -47},
        # Transfer
        {"label": "Transferred", "condition": "Transferred = Yes",
         "met": transferred == 1, "raw_points": 81},
        # Industrial
        {"label": "Industrial Accident", "condition": "Industrial = Yes",
         "met": industrial == 1, "raw_points": -17},
        # Mechanism
        {"label": "Penetrating Mechanism", "condition": "Mechanism = Penetrating",
         "met": mechanism == "Penetrating", "raw_points": 33},
        {"label": "Blunt Mechanism", "condition": "Mechanism = Blunt",
         "met": mechanism == "Blunt", "raw_points": 65},
        {"label": "Mechanism Not Available", "condition": "Mechanism = Not Available",
         "met": mechanism == "Not Available", "raw_points": 49},
        # Departure to Hospital
        {"label": "Departure-to-Hospital \u2264 10 min", "condition": "DTH \u2264 10 min",
         "met": departure_to_hospital <= 10, "raw_points": 27},
        # Time on Scene
        {"label": "Time on Scene 20-30 min", "condition": "20 \u2264 TOS \u2264 30",
         "met": 20 <= time_on_scene <= 30, "raw_points": -25},
        # Total Time
        {"label": "Total Time 20-30 min", "condition": "20 \u2264 TOT \u2264 30",
         "met": 20 <= total_time <= 30, "raw_points": 24},
        {"label": "Total Time > 80 min", "condition": "TOT > 80 min",
         "met": total_time > 80, "raw_points": -30},
    ]

    for comp in components:
        comp["value"] = comp["raw_points"] if comp["met"] else 0
        comp["log_contribution"] = math.log(1 + (comp["value"] / 100))

    raw_value = sum(c["log_contribution"] for c in components) + 3
    score = max(1, min(10, round(raw_value)))

    risk_label = ""
    risk_color = "green"
    icu_admission_pct = 0.0
    for level in RISK_LEVELS:
        if score <= level["max_score"]:
            risk_label = level["label"]
            risk_color = level["color"]
            icu_admission_pct = level["icu_admission_pct"]
            break

    return {
        "score": score,
        "raw_value": round(raw_value, 4),
        "risk_label": risk_label,
        "risk_color": risk_color,
        "icu_admission_pct": icu_admission_pct,
        "components": components,
    }

# --- Build Input Form ---
groups = OrderedDict()
for var in VARIABLES:
    group = var.get("group", "General")
    groups.setdefault(group, []).append(var)

inputs = {}

with st.form("prediction_form"):
    for group_name, group_vars in groups.items():
        with st.expander(group_name, expanded=True):
            cols = st.columns(2)
            for i, var in enumerate(group_vars):
                col = cols[i % 2]
                with col:
                    if var["type"] == "continuous":
                        inputs[var["name"]] = st.number_input(
                            var["label"],
                            min_value=float(var["min"]),
                            max_value=float(var["max"]),
                            value=float(var["default"]),
                            step=float(var["step"]),
                            key=var["name"],
                        )
                    elif var["type"] == "categorical":
                        if isinstance(var["options"], dict):
                            options = list(var["options"].keys())
                            selected = st.selectbox(
                                var["label"], options=options, key=var["name"],
                            )
                            inputs[var["name"]] = var["options"][selected]
                        else:
                            selected = st.selectbox(
                                var["label"], options=var["options"], key=var["name"],
                            )
                            inputs[var["name"]] = selected

    submitted = st.form_submit_button(
        "Calculate", type="primary", use_container_width=True
    )

# --- Results ---
if submitted:
    result = compute_prediction(inputs)
    score = result["score"]

    st.divider()
    st.subheader("Result")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="PRIME-ICU Score (1\u201310)", value=f"{score}")
    with col2:
        st.markdown(f"### :{result['risk_color']}[{result['risk_label']}]")
    with col3:
        st.metric(label="ICU Admission Risk", value=f"{result['icu_admission_pct']}%")

    # Risk level reference table
    st.subheader("Risk Level Reference")
    ref_rows = [
        {"PRIME-ICU Score": "\u2264 3", "Risk Level": "Low Risk", "ICU Admission": "5.7%"},
        {"PRIME-ICU Score": "4\u20135", "Risk Level": "Moderate Risk", "ICU Admission": "25.8%"},
        {"PRIME-ICU Score": "6", "Risk Level": "High Risk", "ICU Admission": "59.5%"},
        {"PRIME-ICU Score": "\u2265 7", "Risk Level": "Highest Risk", "ICU Admission": "81.4%"},
    ]

    ref_df = pd.DataFrame(ref_rows)

    def highlight_current(row):
        if row["Risk Level"] == result["risk_label"]:
            return ["background-color: #2d4a3e; color: #ffffff"] * len(row)
        return [""] * len(row)

    st.dataframe(
        ref_df.style.apply(highlight_current, axis=1),
        use_container_width=True, hide_index=True,
    )

    # Component breakdown
    st.subheader("Component Breakdown")
    rows = []
    for c in result["components"]:
        rows.append({
            "Predictor": c["label"],
            "Condition": c["condition"],
            "Met?": "Yes" if c["met"] else "No",
            "Raw Points": c["raw_points"] if c["met"] else 0,
            "log(1 + x/100)": round(c["log_contribution"], 4),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Active components bar chart
    st.subheader("Active Components")
    active = [c for c in result["components"] if c["met"]]
    if active:
        chart_df = pd.DataFrame({
            "Component": [c["label"] for c in active],
            "log Contribution": [round(c["log_contribution"], 4) for c in active],
        })
        chart_df = chart_df.sort_values("log Contribution", key=abs, ascending=True)
        chart_df = chart_df.set_index("Component")
        st.bar_chart(chart_df, horizontal=True)
    else:
        st.info("No risk factors are present with the current inputs.")

st.divider()
st.caption("For research and educational purposes only. Not a substitute for clinical judgment.")
