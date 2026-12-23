from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Income Classifier", layout="centered")


@st.cache_resource(show_spinner="Training the classifier from the bundled dataset…")
def train_classifier():
    # Generated pickles are excluded from Git. Recreate the model and encoders together.
    path = Path(__file__).resolve().parent / "data" / "adult_income.csv"
    data = pd.read_csv(path, skipinitialspace=True).dropna()
    labels = data.pop("Above/Below 50k").str.strip().map({"<=50K": 0, ">50K": 1})
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Unexpected income classes in the training data")
    data = data.drop(columns=["fnlgwt"])
    train, test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
    train, test = train.copy(), test.copy()
    encoders = {}
    for column in data.select_dtypes(exclude="number"):
        encoder = LabelEncoder().fit(train[column])
        train[column] = encoder.transform(train[column])
        codes = {name: idx for idx, name in enumerate(encoder.classes_)}
        test[column] = test[column].map(codes).fillna(-1).astype(int)
        encoders[column] = encoder
    model = GradientBoostingClassifier(random_state=42).fit(train, y_train)
    return model, encoders, model.score(test, y_test), len(test)


st.title("Income Classification Predictor")
st.caption("Educational demo using the historical Adult dataset. Use fictional examples only. The output is unsuitable for decisions about individuals.")
model, encoders, accuracy, test_size = train_classifier()

# Input fields
age = st.number_input("Age", min_value=17, max_value=100, value=30)
workclass = st.selectbox("Workclass", encoders['Workclass'].classes_)
education = st.selectbox("Education", encoders['Education'].classes_)
education_num = st.number_input("Education Num", min_value=1, max_value=16, value=9)
marital_status = st.selectbox("Marital Status", encoders['Marital Status'].classes_)
occupation = st.selectbox("Occupation", encoders['Occupation'].classes_)
relationship = st.selectbox("Relationship", encoders['Relationship'].classes_)
race = st.selectbox("Race", encoders['Race'].classes_)
sex = st.selectbox("Sex", encoders['Sex'].classes_)
capital_gain = st.number_input("Capital Gain", min_value=0, value=0)
capital_loss = st.number_input("Capital Loss", min_value=0, value=0)
hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=99, value=40)
native_country = st.selectbox("Native Country", encoders['Country'].classes_)

# Prepare input DataFrame
input_data = {
    'Age': age,
    'Workclass': workclass,
    'Education': education,
    'Education Num': education_num,
    'Marital Status': marital_status,
    'Occupation': occupation,
    'Relationship': relationship,
    'Race': race,
    'Sex': sex,
    'Capital Gain': capital_gain,
    'Capital Loss': capital_loss,
    'Hours/Week': hours_per_week,
    'Country': native_country
}
input_df = pd.DataFrame([input_data])

if st.button("Predict"):
    for column, encoder in encoders.items():
        input_df[column] = encoder.transform(input_df[column])
    prediction = model.predict(input_df.loc[:, model.feature_names_in_])[0]
    result = "Above 50K" if prediction == 1 else "50K or below"
    st.success(f"Predicted income class: **{result}**")

st.subheader("Model performance")
st.write(f"Gradient boosting accuracy on {test_size:,} held-out examples: **{accuracy:.2%}**")
