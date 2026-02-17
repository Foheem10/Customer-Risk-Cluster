import streamlit as st
import joblib
import pandas as pd

# Load models and features
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
kmeans = joblib.load("kmeans.pkl")
feature_columns = joblib.load("features.pkl")

st.title("Credit Card Risk Prediction App")

st.write("Enter Customer Details Below:")

user_input = {}

# Automatically create input fields for all features
for col in feature_columns:
    user_input[col] = st.number_input(f"{col}", value=0.0)

if st.button("Predict Risk"):

    # Convert to DataFrame
    input_df = pd.DataFrame([user_input])

    # Scale
    scaled = scaler.transform(input_df)

    # PCA
    pca_data = pca.transform(scaled)

    # Predict cluster
    cluster = kmeans.predict(pca_data)

    st.success(f"Customer belongs to Cluster: {cluster[0]}")
