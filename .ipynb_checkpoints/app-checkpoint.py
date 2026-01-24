import streamlit as st
import numpy as np
import pickle

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Breast Cancer Prediction", layout="wide")

st.title("🩺 Breast Cancer Prediction App")
st.write("Prédiction du cancer du sein à l'aide du Machine Learning (Logistic Regression)")

st.divider()

st.subheader("🔢 Entrez les caractéristiques médicales")

# Layout en colonnes (plus pro)
col1, col2, col3 = st.columns(3)

with col1:
    radius_mean = st.number_input("Radius Mean", 0.0, 50.0, 14.0)
    texture_mean = st.number_input("Texture Mean", 0.0, 50.0, 19.0)
    perimeter_mean = st.number_input("Perimeter Mean", 0.0, 200.0, 90.0)
    area_mean = st.number_input("Area Mean", 0.0, 3000.0, 600.0)
    smoothness_mean = st.number_input("Smoothness Mean", 0.0, 1.0, 0.1)
    compactness_mean = st.number_input("Compactness Mean", 0.0, 1.0, 0.15)
    concavity_mean = st.number_input("Concavity Mean", 0.0, 1.0, 0.2)
    concave_points_mean = st.number_input("Concave Points Mean", 0.0, 1.0, 0.1)
    symmetry_mean = st.number_input("Symmetry Mean", 0.0, 1.0, 0.18)
    fractal_dimension_mean = st.number_input("Fractal Dimension Mean", 0.0, 1.0, 0.06)

with col2:
    radius_se = st.number_input("Radius SE", 0.0, 5.0, 0.4)
    texture_se = st.number_input("Texture SE", 0.0, 5.0, 1.2)
    perimeter_se = st.number_input("Perimeter SE", 0.0, 10.0, 2.5)
    area_se = st.number_input("Area SE", 0.0, 500.0, 40.0)
    smoothness_se = st.number_input("Smoothness SE", 0.0, 1.0, 0.01)
    compactness_se = st.number_input("Compactness SE", 0.0, 1.0, 0.04)
    concavity_se = st.number_input("Concavity SE", 0.0, 1.0, 0.05)
    concave_points_se = st.number_input("Concave Points SE", 0.0, 1.0, 0.02)
    symmetry_se = st.number_input("Symmetry SE", 0.0, 1.0, 0.02)
    fractal_dimension_se = st.number_input("Fractal Dimension SE", 0.0, 1.0, 0.003)

with col3:
    radius_worst = st.number_input("Radius Worst", 0.0, 60.0, 16.0)
    texture_worst = st.number_input("Texture Worst", 0.0, 60.0, 25.0)
    perimeter_worst = st.number_input("Perimeter Worst", 0.0, 300.0, 105.0)
    area_worst = st.number_input("Area Worst", 0.0, 5000.0, 800.0)
    smoothness_worst = st.number_input("Smoothness Worst", 0.0, 1.0, 0.14)
    compactness_worst = st.number_input("Compactness Worst", 0.0, 1.0, 0.25)
    concavity_worst = st.number_input("Concavity Worst", 0.0, 1.0, 0.3)
    concave_points_worst = st.number_input("Concave Points Worst", 0.0, 1.0, 0.15)
    symmetry_worst = st.number_input("Symmetry Worst", 0.0, 1.0, 0.3)
    fractal_dimension_worst = st.number_input("Fractal Dimension Worst", 0.0, 1.0, 0.08)

# Regrouper les features DANS LE BON ORDRE
features = np.array([[ 
    radius_mean, texture_mean, perimeter_mean, area_mean,
    smoothness_mean, compactness_mean, concavity_mean,
    concave_points_mean, symmetry_mean, fractal_dimension_mean,
    radius_se, texture_se, perimeter_se, area_se,
    smoothness_se, compactness_se, concavity_se,
    concave_points_se, symmetry_se, fractal_dimension_se,
    radius_worst, texture_worst, perimeter_worst, area_worst,
    smoothness_worst, compactness_worst, concavity_worst,
    concave_points_worst, symmetry_worst, fractal_dimension_worst
]])

# Standardisation
features_scaled = scaler.transform(features)

st.divider()

if st.button("🔍 Lancer la prédiction"):
    prediction = model.predict(features_scaled)
    probability = model.predict_proba(features_scaled)

    if prediction[0] == 1:
        st.error(f"⚠️ **Tumeur Maligne**\n\nProbabilité : {probability[0][1]*100:.2f}%")
    else:
        st.success(f"✅ **Tumeur Bénigne**\n\nProbabilité : {probability[0][0]*100:.2f}%")
