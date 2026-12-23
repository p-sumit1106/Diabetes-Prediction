
import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# Load trained model
# -------------------------------

model = joblib.load("diabetes_rf_model.pkl")
columns = joblib.load("diabetes_columns.pkl")


# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)


# -------------------------------
# Custom CSS
# -------------------------------
#f5f8fc
#174a7e
#64748b
#1769aa
st.markdown("""
<style>
.main {
    background-color: #FAF8F5; 
}

h1 {
    color: #18181B;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #57534E;
    font-size: 16px;
}

.stButton > button {
    width: 100%;
    background-color: #1E3A2F;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# -------------------------------
# Header
# -------------------------------

st.title("🩺 Diabetes Prediction System")

st.markdown(
    '<p class="subtitle">Machine Learning Based Diabetes Risk Prediction</p>',
    unsafe_allow_html=True
)

st.divider()

st.write(
    "Enter the following health details to get a prediction "
    "from our Random Forest machine learning model."
)


# -------------------------------
# Input Fields
# -------------------------------

st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        max_value=20,
        value=0,
        step=1
    )

    glucose = st.number_input(
        "Glucose Level",
        min_value=0,
        max_value=300,
        value=120
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0,
        max_value=200,
        value=70
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0,
        max_value=100,
        value=20
    )

with col2:
    insulin = st.number_input(
        "Insulin Level",
        min_value=0,
        max_value=900,
        value=80
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=100.0,
        value=25.0,
        step=0.1
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        value=0.5,
        step=0.01
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=30
    )


# -------------------------------
# Prediction Button
# -------------------------------

st.divider()

if st.button("Predict Diabetes"):

    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]],
        columns=[
            'Pregnancies',
            'Glucose',
            'BloodPressure',
            'SkinThickness',
            'Insulin',
            'BMI',
            'DiabetesPedigreeFunction',
            'Age'
        ]
    )

    # Ensure correct feature order
    input_data = input_data[columns]

    # Model prediction
    prediction = model.predict(input_data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:

        st.error("⚠️ Diabetes Risk Detected")

        st.write(
            "The model predicts that the provided "
            "data belongs to the diabetic class."
        )

    else:

        st.success("✅ No Diabetes Risk Detected")

        st.write(
            "The model predicts that the provided "
            "data belongs to the non-diabetic class."
        )

    # Prediction probability
    probabilities = model.predict_proba(input_data)[0]

    st.write("### Prediction Probability")

    st.write(
        f"Non-diabetic: {probabilities[0] * 100:.2f}%"
    )

    st.progress(float(probabilities[0]))

    st.write(
        f"Diabetic: {probabilities[1] * 100:.2f}%"
    )

    st.progress(float(probabilities[1]))

    st.caption(
        "Disclaimer: This application is developed for "
        "educational purposes. It is not a medical diagnosis."
    )
