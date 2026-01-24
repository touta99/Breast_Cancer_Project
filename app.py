import streamlit as st
import numpy as np
import pickle

# Charger le modèle et le scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Breast Cancer Prediction", layout="centered")

st.title("🩺 Breast Cancer Prediction App")
st.write("Cette application prédit si une tumeur est **bénigne** ou **maligne**.")

st.divider()

st.subheader("🧪 Entrez les caractéristiques")

features_names = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave points_worst", "symmetry_worst", "fractal_dimension_worst"
]

# Mise à l’échelle
features_scaled = scaler.transform(features)

if st.button("🔍 Prédire"):
    prediction = model.predict(features_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Tumeur **Maligne**")
    else:
        st.success("✅ Tumeur **Bénigne**")
