import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load trained model
model = joblib.load("salary_model.pkl")

st.set_page_config(page_title="💼 Employee Salary Predictor")
st.title("💼 Employee Salary Prediction App")
st.write("Predict whether an employee earns >50K or <=50K based on key features.")

st.subheader("Enter Employee Details")

# ---- MAPPING DICTIONARIES ----
workclass_map = {
    "Private": 0,
    "Self-emp-not-inc": 1,
    "Self-emp-inc": 2,
    "Federal-gov": 3,
    "Local-gov": 4,
    "State-gov": 5,
    "Without-pay": 6,
    "Never-worked": 7
}

education_map = {
    "HS-grad": 0,
    "Some-college": 1,
    "Bachelors": 2,
    "Masters": 3,
    "Doctorate": 4,
    "Prof-school": 5,
    "Assoc-acdm": 6,
    "Assoc-voc": 7
}

marital_map = {
    "Never-married": 0,
    "Married-civ-spouse": 1,
    "Divorced": 2,
    "Separated": 3,
    "Widowed": 4,
    "Married-spouse-absent": 5,
    "Married-AF-spouse": 6
}

occupation_map = {
    "Tech-support": 0,
    "Craft-repair": 1,
    "Other-service": 2,
    "Sales": 3,
    "Exec-managerial": 4,
    "Prof-specialty": 5,
    "Handlers-cleaners": 6,
    "Machine-op-inspct": 7,
    "Adm-clerical": 8,
    "Farming-fishing": 9
}

relationship_map = {
    "Wife": 0,
    "Own-child": 1,
    "Husband": 2,
    "Not-in-family": 3,
    "Other-relative": 4,
    "Unmarried": 5
}

race_map = {
    "White": 0,
    "Black": 1,
    "Asian-Pac-Islander": 2,
    "Amer-Indian-Eskimo": 3,
    "Other": 4
}

country_map = {
    "United-States": 0,
    "India": 1,
    "Philippines": 2,
    "Mexico": 3,
    "Germany": 4,
    "Canada": 5,
    "England": 6,
    "China": 7
}

# ---- USER INPUTS ----
age = st.slider("Age", 18, 90, 30)
fnlwgt = st.number_input("Final Weight (fnlwgt)", 10000, 1000000, 200000)
workclass_label = st.selectbox("Workclass", list(workclass_map.keys()))
education_label = st.selectbox("Education", list(education_map.keys()))
educational_num = st.slider("Education Number", 1, 16, 10)
marital_label = st.selectbox("Marital Status", list(marital_map.keys()))
occupation_label = st.selectbox("Occupation", list(occupation_map.keys()))
relationship_label = st.selectbox("Relationship", list(relationship_map.keys()))
race_label = st.selectbox("Race", list(race_map.keys()))
gender = st.radio("Gender", ["Male", "Female"])
capital_gain = st.number_input("Capital Gain", 0, 100000, 0)
capital_loss = st.number_input("Capital Loss", 0, 100000, 0)
hours_per_week = st.slider("Hours per Week", 1, 100, 40)
country_label = st.selectbox("Native Country", list(country_map.keys()))

# ---- CONVERT TO ENCODED VALUES ----
workclass = workclass_map[workclass_label]
education = education_map[education_label]
marital_status = marital_map[marital_label]
occupation = occupation_map[occupation_label]
relationship = relationship_map[relationship_label]
race = race_map[race_label]
native_country = country_map[country_label]
gender = 1 if gender == "Male" else 0

# ---- PREPARE INPUT DATA ----
input_data = pd.DataFrame([[
    age, workclass, fnlwgt, education, educational_num, marital_status,
    occupation, relationship, race, gender, capital_gain, capital_loss,
    hours_per_week, native_country
]], columns=[
    'age', 'workclass', 'fnlwgt', 'education', 'educational-num',
    'marital-status', 'occupation', 'relationship', 'race', 'gender',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country'
])

# ---- PREDICT BUTTON ----
if st.button("Predict Salary Category"):
    prediction = model.predict(input_data)[0]
    output = ">50K" if prediction == 1 else "<=50K"
    st.success(f"💰 Predicted Salary: {output}")
