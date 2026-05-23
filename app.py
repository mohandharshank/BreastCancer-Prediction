import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("breast_cancer_model.pkl")
scaler = joblib.load("scaler.pkl")

def main():
    st.title("Breast Cancer Prediction App")
    st.write("Enter tumor characteristics to predict malignancy.")

    feature_names = [
        "Radius Mean", "Texture Mean", "Perimeter Mean", "Area Mean", "Smoothness Mean"
    ]

    features = []
    for name in feature_names:
        value = st.number_input(f"{name}", min_value=0.0, format="%.4f")
        features.append(value)

    if st.button("Predict"):
        input_data = np.array(features).reshape(1, -1)
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)

        result = "Malignant" if prediction[0] == 1 else "Benign"
        st.write(f"Prediction: **{result}**")

if __name__ == "__main__":
    main()
