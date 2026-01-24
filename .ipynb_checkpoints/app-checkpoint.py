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

# Inputs utilisateur (exemple avec les features principales)
radius_mean = st.number_input("Radius Mean", 0.0, 50.0, 14.0)
texture_mean = st.number_input("Texture Mean", 0.0, 50.0, 19.0)
perimeter_mean = st.number_input("Perimeter Mean", 0.0, 200.0, 90.0)
area_mean = st.number_input("Area Mean", 0.0, 3000.0, 600.0)
smoothness_mean = st.number_input("Smoothness Mean", 0.0, 1.0, 0.1)

# Tu dois garder EXACTEMENT le même ordre que X à l'entraînement
features = np.array([[ 
    radius_mean,
    texture_mean,
    perimeter_mean,
    area_mean,
    smoothness_mean
]])

# Mise à l’échelle
features_scaled = scaler.transform(features)

if st.button("🔍 Prédire"):
    prediction = model.predict(features_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Tumeur **Maligne**")
    else:
        st.success("✅ Tumeur **Bénigne**")
