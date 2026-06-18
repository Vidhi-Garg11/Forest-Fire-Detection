import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from streamlit_folium import st_folium

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Forest Fire Analytics Platform",
    layout="wide"
)

# -------------------------------
# LOAD MODEL & DATA
# -------------------------------
model = joblib.load("forest_fire_rf.pkl")
df = pd.read_csv("forest_fires_actual_cleaned.csv")

# -------------------------------
# TITLE
# -------------------------------
st.title("🔥 AI-Powered Forest Fire Analytics Platform")

st.markdown("""
This dashboard predicts the **burned area of a forest fire**
and provides **historical analytics, risk assessment,
environmental insights, and model interpretation**.

Dataset: Montesinho Natural Park, Portugal
""")

# -------------------------------
# SIDEBAR INPUTS
# -------------------------------
st.sidebar.header("🌲 Environmental Conditions")

x = st.sidebar.slider("X Coordinate", 1, 9, 5)
y = st.sidebar.slider("Y Coordinate", 2, 9, 5)
temp = st.sidebar.slider("Temperature (°C)", 0, 40, 20)
rh = st.sidebar.slider("Relative Humidity (%)", 10, 100, 40)
wind = st.sidebar.slider("Wind Speed (km/h)", 0, 20, 5)
rain = st.sidebar.slider("Rainfall (mm)", 0, 10, 0)

# -------------------------------
# PREDICTION
# -------------------------------
features = pd.DataFrame([{
    "X": x,
    "Y": y,
    "temp": temp,
    "RH": rh,
    "wind": wind,
    "rain": rain
}])

available_features = model.feature_names_in_

for col in available_features:
    if col not in features.columns:
        features[col] = 0

features = features[available_features]

pred_log = model.predict(features)[0]

prediction = (
    np.expm1(pred_log)
    if "area_log1p" in available_features
    else pred_log
)

# -------------------------------
# RISK LEVEL
# -------------------------------
if prediction > 50:
    risk_text = "High Risk"
    risk_color = "red"
elif prediction > 10:
    risk_text = "Moderate Risk"
    risk_color = "orange"
else:
    risk_text = "Low Risk"
    risk_color = "green"

# -------------------------------
# EXECUTIVE SUMMARY
# -------------------------------
st.header("📊 Executive Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "🔥 Predicted Burn Area",
    f"{prediction:.2f} ha"
)

col2.metric(
    "🌡 Temperature",
    f"{temp} °C"
)

col3.metric(
    "💧 Humidity",
    f"{rh}%"
)

col4.metric(
    "💨 Wind Speed",
    f"{wind} km/h"
)

# -------------------------------
# RISK ALERT
# -------------------------------
if risk_text == "High Risk":
    st.error("🚨 High Risk of Severe Forest Fire")
elif risk_text == "Moderate Risk":
    st.warning("⚠ Moderate Fire Risk")
else:
    st.success("✅ Low Fire Risk")

# -------------------------------
# RISK GAUGE
# -------------------------------
st.subheader("⚠ Fire Risk Meter")

risk_score = min(float(prediction), 100)

gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=risk_score,
    title={"text": "Risk Score"},
    gauge={
        "axis": {"range": [0, 100]},
        "steps": [
            {"range": [0, 20], "color": "lightgreen"},
            {"range": [20, 50], "color": "yellow"},
            {"range": [50, 80], "color": "orange"},
            {"range": [80, 100], "color": "red"}
        ]
    }
))

st.plotly_chart(
    gauge,
    use_container_width=True
)

# -------------------------------
# MAP SECTION
# -------------------------------
st.header("📍 Forest Fire Location Map")

m = folium.Map(
    location=[41.8, -6.7],
    zoom_start=10
)

# Historical fires
for _, row in df.iterrows():

    folium.CircleMarker(
        location=[
            41.8 + (row.y - 5) * 0.02,
            -6.7 + (row.x - 5) * 0.02
        ],
        radius=3,
        color="orange",
        fill=True,
        fill_opacity=0.6,
        popup=f"""
        Burn Area: {row.area:.2f} ha
        """
    ).add_to(m)

# Current prediction point
folium.CircleMarker(
    location=[
        41.8 + (y - 5) * 0.02,
        -6.7 + (x - 5) * 0.02
    ],
    radius=10,
    color=risk_color,
    fill=True,
    fill_opacity=0.8,
    popup=f"""
    Predicted Area:
    {prediction:.2f} ha
    """
).add_to(m)

st_folium(
    m,
    width=1200,
    height=500
)

# -------------------------------
# DATASET STATISTICS
# -------------------------------
st.header("📋 Dataset Statistics")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Records",
    len(df)
)

c2.metric(
    "Average Temperature",
    f"{df['temp'].mean():.2f} °C"
)

c3.metric(
    "Average Humidity",
    f"{df['rh'].mean():.2f}%"
)

c4.metric(
    "Average Burn Area",
    f"{df['area'].mean():.2f} ha"
)

# -------------------------------
# HISTORICAL ANALYSIS
# -------------------------------
st.header("📈 Historical Forest Fire Analysis")

fig1 = px.histogram(
    df,
    x="area",
    nbins=30,
    title="Distribution of Burned Area"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# -------------------------------
# TEMPERATURE ANALYSIS
# -------------------------------
fig2 = px.scatter(
    df,
    x="temp",
    y="area",
    title="Temperature vs Burn Area",
    trendline="ols"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# -------------------------------
# HUMIDITY ANALYSIS
# -------------------------------
fig3 = px.scatter(
    df,
    x="rh",
    y="area",
    title="Humidity vs Burn Area",
    trendline="ols"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# -------------------------------
# WIND ANALYSIS
# -------------------------------
fig4 = px.scatter(
    df,
    x="wind",
    y="area",
    title="Wind Speed vs Burn Area",
    trendline="ols"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# -------------------------------
# FEATURE IMPORTANCE
# -------------------------------
st.header("🎯 Feature Importance Analysis")

try:
    feature_names = list(model.feature_names_in_)
    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    fig5 = px.bar(
        importance_df,
        x="Feature",
        y="Importance",
        title="Feature Contribution to Prediction",
        text_auto=".3f"
    )

    st.plotly_chart(
        fig5,
        use_container_width=True
    )

except Exception as e:
    st.warning(f"Could not display feature importance: {e}")

# -------------------------------
# AI INSIGHTS
# -------------------------------
st.header("💡 AI Generated Insights")

insights = []

if temp > 30:
    insights.append(
        "High temperature may significantly increase fire intensity."
    )

if rh < 40:
    insights.append(
        "Low humidity favors rapid fire spread."
    )

if wind > 15:
    insights.append(
        "Strong wind conditions can accelerate fire growth."
    )

if rain > 0:
    insights.append(
        "Rainfall helps reduce wildfire severity."
    )

if len(insights) == 0:
    insights.append(
        "Current environmental conditions indicate relatively safe fire behavior."
    )

for item in insights:
    st.info(item)

# -------------------------------
# MODEL PERFORMANCE
# -------------------------------
st.header("📊 Model Performance")

try:
    image = Image.open(
        "plots/actual_vs_predicted.png"
    )

    st.image(
        image,
        caption="Actual vs Predicted Burn Area"
    )

except:
    st.warning(
        "actual_vs_predicted.png not found inside plots folder."
    )

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")

st.markdown("""
### Project Summary

This system combines:

- Machine Learning Based Burn Area Prediction
- Forest Fire Risk Assessment
- Historical Fire Analytics
- Interactive GIS Visualization
- Environmental Impact Analysis
- Feature Importance Interpretation

Built using Streamlit, Random Forest Regression, Folium and Plotly.
""")